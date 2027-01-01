// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#include "ggml-xeiron.h"

#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

namespace {

struct trellis {
    int8_t raw[8192];
    float scale;
    float points[8192];
    std::atomic<bool> ready{false};
};

trellis tables[3];

template<int bits>
struct polar {
    float points[2 << (2*bits)];

    polar() {
        constexpr int nr = 1 << (bits - 1);
        constexpr int nt = 1 << (bits + 1);
        constexpr double pi = 3.14159265358979323846;
        for (int t = 0; t < nt; ++t) {
            const float theta = float(-pi + pi/nt) + float(t)*float(2*pi/nt);
            for (int r = 0; r < nr; ++r) {
                const double radius = (r + 0.5)/nr;
                points[2*(t*nr + r) + 0] = float(radius*std::cos(double(theta)));
                points[2*(t*nr + r) + 1] = float(radius*std::sin(double(theta)));
            }
        }
    }
};

float read_half(const uint8_t * p) {
    ggml_fp16_t value;
    memcpy(&value, p, sizeof(value));
    return ggml_fp16_to_fp32(value);
}

// Each group of four planes consumes exactly bits bytes. Retain the preceding bits across ring boundaries.
template<ggml_type type, int bits, bool dot>
float decode(const void * src, float * dst, int64_t n, const float * activation) {
    constexpr bool centered = type >= GGML_TYPE_XE_P4;
    constexpr int width = centered && type != GGML_TYPE_XE_T4C ? 2*bits : bits == 2 ? 8 : 12;
    constexpr int stride = 32*bits + (centered ? 8 : 6);
    const float * points = ggml_xeiron_points(type);
    GGML_ASSERT(points && n % 256 == 0);
    const uint8_t * block = static_cast<const uint8_t *>(src);
    float sum[8] = {};
    for (int64_t start = 0; start < n; start += 256, block += stride) {
        const auto * rings = block + 32*bits;
        const float center = centered ? read_half(rings + 4) : 0.0f;
        const float gravity = read_half(block + stride - 2);
        uint64_t history = 0;
        for (int ring = 0; ring < 8; ++ring) {
            const int scale = 1 + ((rings[ring/2] >> (4*(ring % 2))) & 15);
            const float factor = gravity * (scale/16.0f);
            for (int group = 0; group < 4; ++group) {
                const int g = 4*ring + group;
                for (int j = 0; j < bits; ++j) {
                    history = (history << 8) | block[g*bits + j];
                }
                for (int j = 0; j < 4; ++j) {
                    const unsigned code = unsigned(history >> ((3 - j)*2*bits)) & ((1u << width) - 1);
                    for (int axis = 0; axis < 2; ++axis) {
                        const int pos = 2*j + axis;
                        const int64_t idx = start + 8*g + pos;
                        const float value = center + factor*points[2*code + axis];
                        if (dot) {
                            sum[pos] += value*activation[idx];
                        } else {
                            dst[idx] = value;
                        }
                    }
                }
            }
        }
    }
    return ((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7]));
}

} // namespace

bool ggml_xeiron_register(ggml_type type, const int8_t * points, size_t bytes, float scale) {
    if (type < GGML_TYPE_XE_T2 || type > GGML_TYPE_XE_T4 || !points || bytes != (type == GGML_TYPE_XE_T2 ? 512u : 8192u) ||
            !(scale > 0) || !std::isfinite(scale)) {
        return false;
    }
    static std::mutex lock;
    std::lock_guard<std::mutex> guard(lock);
    auto & table = tables[type - GGML_TYPE_XE_T2];
    if (table.ready.load()) {
        return scale == table.scale && memcmp(table.raw, points, bytes) == 0;
    }
    memcpy(table.raw, points, bytes);
    table.scale = scale;
    for (size_t i = 0; i < bytes; ++i) {
        table.points[i] = points[i]*scale;
    }
    table.ready.store(true);
    return true;
}

const int8_t * ggml_xeiron_trellis(ggml_type type, float * scale) {
    if (type == GGML_TYPE_XE_T4C) {
        type = GGML_TYPE_XE_T4;
    }
    if (!scale || type < GGML_TYPE_XE_T2 || type > GGML_TYPE_XE_T4) {
        return nullptr;
    }
    const auto & table = tables[type - GGML_TYPE_XE_T2];
    if (!table.ready.load()) {
        return nullptr;
    }
    *scale = table.scale;
    return table.raw;
}

const float * ggml_xeiron_points(ggml_type type) {
    switch (type) {
        case GGML_TYPE_XE_T2:
        case GGML_TYPE_XE_T3:
        case GGML_TYPE_XE_T4: {
            auto & table = tables[type - GGML_TYPE_XE_T2];
            return table.ready.load() ? table.points : nullptr;
        }
        case GGML_TYPE_XE_T4C: return ggml_xeiron_points(GGML_TYPE_XE_T4);
        case GGML_TYPE_XE_P3: { static const polar<3> p; return p.points; }
        case GGML_TYPE_XE_P4: { static const polar<4> p; return p.points; }
        case GGML_TYPE_XE_P5: { static const polar<5> p; return p.points; }
        case GGML_TYPE_XE_P6: { static const polar<6> p; return p.points; }
        default: return nullptr;
    }
}

#define GGML_XEIRON_DEFINE(name, type, bits) \
    void ggml_xeiron_decode_##name(const void * src, float * dst, int64_t n) { \
        decode<type, bits, false>(src, dst, n, nullptr); \
    } \
    void ggml_xeiron_dot_##name(int n, float * s, size_t, const void * x, size_t, const void * y, size_t, int nrc) { \
        GGML_ASSERT(nrc == 1); \
        *s = decode<type, bits, true>(x, nullptr, n, static_cast<const float *>(y)); \
    }

GGML_XEIRON_DEFINE(t2, GGML_TYPE_XE_T2, 2)
GGML_XEIRON_DEFINE(t3, GGML_TYPE_XE_T3, 3)
GGML_XEIRON_DEFINE(t4, GGML_TYPE_XE_T4, 4)
GGML_XEIRON_DEFINE(p4, GGML_TYPE_XE_P4, 4)
GGML_XEIRON_DEFINE(p5, GGML_TYPE_XE_P5, 5)
GGML_XEIRON_DEFINE(p6, GGML_TYPE_XE_P6, 6)
GGML_XEIRON_DEFINE(p3, GGML_TYPE_XE_P3, 3)
GGML_XEIRON_DEFINE(t4c, GGML_TYPE_XE_T4C, 4)
