// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#include "xeiron.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "common-arch.cuh"
#include "convert.cuh"
#include "ggml-xeiron.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>

static bool xe_reference() {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_XEIRON_REF");
        return value && std::atoi(value) == 1;
    }();
    return enabled;
}

// Host offsets refer to interleaved blocks. Device offsets refer to the full storage, even for views.
struct xe_sections {
    uint8_t * codes;
    uint8_t * rings;
    half * centers;
    half * gravity;
    int64_t first;
};

static xe_sections xe_storage(const ggml_tensor * t) {
    const size_t stride = ggml_type_size(t->type);
    const size_t tail = t->type >= GGML_TYPE_XE_P4 ? 8 : 6;
    size_t off = 0;
    while (t->view_src) {
        off += t->view_offs;
        GGML_ASSERT(t->type == t->view_src->type && "XEIRON view changes type");
        t = t->view_src;
    }
    GGML_ASSERT(ggml_is_contiguous(t) && off % stride == 0 && "invalid XEIRON storage or view");
    auto * base = static_cast<uint8_t *>(t->data);
    GGML_ASSERT(uintptr_t(base) % 16 == 0 && "unaligned XEIRON storage");
    const size_t count = ggml_nbytes(t)/stride;
    auto * rings = base + count*(stride - tail);
    auto * scales = reinterpret_cast<half *>(rings + count*4);
    return { base, rings, tail == 8 ? scales : nullptr, scales + (tail == 8 ? count : 0), int64_t(off/stride) };
}

__global__ static void xe_repack(xe_sections w, uint8_t * buf, size_t offset, int size, int stride, int codes, bool upload, uint8_t value) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= size) {
        return;
    }
    const size_t b = w.first + (offset + i)/stride;
    const int j = (offset + i)%stride;
    uint8_t * p;
    if (j < codes) {
        p = w.codes + b*codes + j;
    } else if (j < codes + 4) {
        p = w.rings + 4*b + (j - codes);
    } else if (j < stride - 2) {
        p = reinterpret_cast<uint8_t *>(w.centers + b) + (j & 1);
    } else {
        p = reinterpret_cast<uint8_t *>(w.gravity + b) + (j & 1);
    }
    if (!buf) {
        *p = value;
    } else if (upload) {
        *p = buf[i];
    } else {
        buf[i] = *p;
    }
}

void ggml_cuda_xeiron_transfer(const ggml_tensor * t, const void * src, void * dst, size_t offset, size_t size,
        cudaStream_t stream, size_t rows, size_t pitch, size_t host_pitch, uint8_t value) {
    if (!size || !rows) {
        return;
    }
    const xe_sections w = xe_storage(t);
    const int stride = int(ggml_type_size(t->type));
    const int codes = stride - (w.centers ? 8 : 6);
    const size_t limit = std::min<size_t>(size, 8*1024*1024);
    uint8_t * scratch = nullptr;
    if (src || dst) {
        CUDA_CHECK(cudaMallocAsync(&scratch, limit, stream));
    }
    for (size_t r = 0; r < rows; ++r) {
        for (size_t pos = 0; pos < size; pos += limit) {
            const int len = int(std::min(limit, size - pos));
            if (src) {
                CUDA_CHECK(cudaMemcpyAsync(scratch, static_cast<const uint8_t *>(src) + r*host_pitch + pos, len, cudaMemcpyHostToDevice, stream));
            }
            xe_repack<<<(len + 255)/256, 256, 0, stream>>>(w, scratch, offset + r*pitch + pos, len, stride, codes, src != nullptr, value);
            CUDA_CHECK(cudaGetLastError());
            if (dst) {
                CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t *>(dst) + r*host_pitch + pos, scratch, len, cudaMemcpyDeviceToHost, stream));
            }
        }
    }
    if (scratch) {
        CUDA_CHECK(cudaFreeAsync(scratch, stream));
    }
}



bool ggml_cuda_xeiron_supports(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (w->view_src && (w->type != w->view_src->type || w->view_offs % ggml_type_size(w->type))) {
        return false;
    }
    if (!ggml_is_matrix(w) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
            w->ne[0] > INT_MAX || w->ne[1] > INT_MAX - 256 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (op->op == GGML_OP_GET_ROWS) {
        return x->type == GGML_TYPE_I32 && ggml_is_vector(x) && x->ne[0] <= INT_MAX;
    }
    return op->op == GGML_OP_MUL_MAT && x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[1] <= INT_MAX - 64 && ggml_nelements(x)/256 <= INT_MAX;
}

// Allocate the device lookup tables before stream capture. They live as long as the graph's backend.
void ggml_cuda_xeiron_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const auto * op = ggml_graph_node(graph, i);
        if ((op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_GET_ROWS) || !ggml_cuda_is_xeiron(op->src[0]->type)) {
            continue;
        }
        const ggml_type type = op->src[0]->type == GGML_TYPE_XE_T4C ? GGML_TYPE_XE_T4 : op->src[0]->type;
        auto & table = ctx.xeiron_tables[type - GGML_TYPE_XE_T2];
        if (!table) {
            const float * points = ggml_xeiron_points(type);
            GGML_ASSERT(points);
            const size_t entries = type == GGML_TYPE_XE_P3 ? 64 :
                                   type == GGML_TYPE_XE_T2 || type == GGML_TYPE_XE_P4 ? 256 :
                                   type == GGML_TYPE_XE_P5 ? 1024 : 4096;
            // The FP32 reference points are followed by packed int8 pairs and their scale.
            CUDA_CHECK(cudaMalloc(&table, entries*(sizeof(float2) + sizeof(uint16_t)) + sizeof(float)));
            float scale = 0;
            int8_t polar[8192];
            const int8_t * raw = ggml_xeiron_trellis(type, &scale);
            if (type >= GGML_TYPE_XE_P4) {
                for (size_t j = 0; j < 2*entries; ++j) {
                    scale = std::max(scale, std::abs(points[j]));
                }
                scale /= 127.0f;
                for (size_t j = 0; j < 2*entries; ++j) {
                    polar[j] = int8_t(std::nearbyint(points[j]/scale));
                }
                raw = polar;
            }
            GGML_ASSERT(raw && scale > 0);
            auto * packed = reinterpret_cast<uint16_t *>(table + entries);
            CUDA_CHECK(cudaMemcpy(packed, raw, entries*sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(packed + entries, &scale, sizeof(scale), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(table, points, entries*sizeof(float2), cudaMemcpyHostToDevice));
        }
    }
}

namespace {

constexpr int warps = 4;

template<int bits, bool centered, bool trellis = !centered>
struct xe_block {
    static constexpr int depth = bits;
    static constexpr bool has_center = centered;
    static constexpr bool has_trellis = trellis;
    static constexpr int entries = 1 << (!trellis ? 2*bits : bits == 2 ? 8 : 12);

    // The aligned indices are followed by ring bytes, including after the last block.
    static __device__ __forceinline__ void unpack(xe_sections w, int64_t idx, const float2 * table, float (&v)[8]) {
        const int lane = threadIdx.x;
        const uint8_t * p = w.codes + idx*32*bits + lane*bits;
        const unsigned shift = unsigned(uintptr_t(p) & 3);
        const uint32_t * words = reinterpret_cast<const uint32_t *>(uintptr_t(p) & ~uintptr_t(3));
        const uint32_t a = words[0];
        const uint32_t b = words[1];
        const uint32_t lo = __funnelshift_r(a, b, 8*shift);
        const uint32_t hi = b >> (8*shift);
        uint64_t codes = (uint64_t(__byte_perm(lo, 0, 0x0123)) << 32) | __byte_perm(hi, 0, 0x0123);
        codes >>= 8*(8 - bits);
        if constexpr (trellis) {
            // At most six bits precede the current lane. Lane zero starts a new block.
            const uint32_t prev = __shfl_up_sync(0xffffffff, uint32_t(codes), 1);
            if (lane) {
                codes |= uint64_t(prev & 255) << (8*bits);
            }
        }
        const auto * rings = w.rings + 4*idx;
        const int ring = lane/4;
        const int scale = 1 + ((rings[ring/2] >> (4*(ring % 2))) & 15);
        const float gravity = __half2float(w.gravity[idx]) * (scale/16.0f);
        const float center = centered ? __half2float(w.centers[idx]) : 0.0f;
        constexpr int mask = (1 << (!trellis ? 2*bits : bits == 2 ? 8 : 12)) - 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 point = table[(codes >> ((3 - j)*2*bits)) & mask];
            v[2*j + 0] = center + gravity*point.x;
            v[2*j + 1] = center + gravity*point.y;
        }
    }
};

template<class block, int cols>
__global__ void xe_matvec(xe_sections w, const float * x, float * dst, const float2 * table, int m, int n, int k) {
    const int row = blockIdx.x*warps + threadIdx.y;
    if (row >= m) {
        return;
    }
    const int col = blockIdx.y*cols;
    const int blocks = k/256;
    const int64_t base = w.first + int64_t(row)*blocks;
    float sum[cols] = {};
    for (int i = 0; i < blocks; ++i) {
        float v[8];
        block::unpack(w, base + i, table, v);
#pragma unroll
        for (int t = 0; t < cols; ++t) {
            if (col + t < n) {
                const float * src = x + int64_t(col + t)*k + i*256 + threadIdx.x*8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum[t] += v[j]*src[j];
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < cols; ++t) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sum[t] += __shfl_down_sync(0xffffffff, sum[t], d);
        }
        if (threadIdx.x == 0 && col + t < n) {
            dst[int64_t(col + t)*m + row] = sum[t];
        }
    }
}

template<class block, class T>
__global__ void xe_rows(xe_sections w, const int32_t * ids, T * dst, const float2 * table, int rows, int m, int blocks) {
    const int64_t idx = int64_t(blockIdx.x)*warps + threadIdx.y;
    if (idx >= int64_t(rows)*blocks) {
        return;
    }
    const int row = int(idx/blocks);
    const int src = ids ? ids[row] : row;
    float v[8] = {};
    if (src >= 0 && src < m) {
        block::unpack(w, w.first + int64_t(src)*blocks + idx % blocks, table, v);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[idx*256 + threadIdx.x*8 + j] = T(v[j]);
    }
}

template<class block>
__device__ __forceinline__ void xe_load_lut(uint16_t * lut, const uint16_t * table) {
    for (int i = threadIdx.x; i < block::entries/8; i += blockDim.x) {
        reinterpret_cast<uint4 *>(lut)[i] = reinterpret_cast<const uint4 *>(table)[i];
    }
    __syncthreads();
}

// One lane decodes a ring. History crosses lanes only within a 256-weight block.
template<class block>
__device__ __forceinline__ float xe_ring(xe_sections w, int64_t b, int sb, unsigned mask,
        const uint16_t * lut, float scale, int (&weights)[8]) {
    constexpr int bits = block::depth;
    constexpr int index_mask = block::entries - 1;
    const auto * p = reinterpret_cast<const uint32_t *>(w.codes) + (b*8 + sb)*bits;
    uint32_t be[bits + 1];
    if constexpr (bits == 4) {
        const uint4 v = *reinterpret_cast<const uint4 *>(p);
        be[1] = __byte_perm(v.x, 0, 0x0123);
        be[2] = __byte_perm(v.y, 0, 0x0123);
        be[3] = __byte_perm(v.z, 0, 0x0123);
        be[4] = __byte_perm(v.w, 0, 0x0123);
    } else {
#pragma unroll
        for (int i = 0; i < bits; ++i) {
            be[i + 1] = __byte_perm(p[i], 0, 0x0123);
        }
    }
    be[0] = 0;
    if constexpr (block::has_trellis) {
        const uint32_t prev = __shfl_up_sync(mask, be[bits], 1);
        be[0] = sb ? prev : 0;
    }
    const int ring = 1 + ((w.rings[b*4 + sb/2] >> (4*(sb & 1))) & 15);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int end = 32 + 4*bits*(q + 1);
        const int i = end/32;
        const int o = end%32;
        const uint32_t v = o ? __funnelshift_r(be[o ? i : 0], be[i - 1], 32 - o) : be[i - 1];
        weights[q] = int(uint32_t(lut[(v >> (2*bits)) & index_mask]) | (uint32_t(lut[v & index_mask]) << 16));
    }
    return __half2float(w.gravity[b])*(ring/16.0f)*scale;
}

template<bool block_sum = false>
__global__ static void xe_quant(const float * x, int8_t * xq, float * scales, float * sums, int cols, int nb) {
    const size_t i = size_t(blockIdx.x)*256 + threadIdx.x;
    const float v = x[i];
    float a = fabsf(v);
    float sum = v;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, d));
        if (sums) {
            sum += __shfl_xor_sync(0xffffffff, sum, d);
        }
    }
    const float scale = fmaxf(a, 1e-30f)/127.0f;
    const size_t dst = cols ? (blockIdx.x%nb*8 + threadIdx.x/32)*size_t(cols) + blockIdx.x/nb : i/32;
    if ((threadIdx.x & 31) == 0) {
        scales[dst] = scale;
        if (sums && !block_sum) {
            sums[dst] = sum;
        }
    }
    if constexpr (block_sum) {
        __shared__ float partial[8];
        if ((threadIdx.x & 31) == 0) {
            partial[threadIdx.x/32] = sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float total = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                total += partial[j];
            }
            sums[blockIdx.x] = total;
        }
    }
    xq[dst*32 + i%32] = int8_t(fminf(fmaxf(rintf(v/scale), -127.0f), 127.0f));
}

struct xe_single {
    __device__ int select(xe_sections &, float *&, int &) const {
        return blockIdx.x;
    }
};

// A group uses one grid with disjoint ranges of thread blocks for each output.
struct xe_group {
    xe_sections w[3];
    float * y[3];
    int m[3];
    int end[3];

    __device__ int select(xe_sections & sec, float *& out, int & rows) const {
        const int i = (blockIdx.x >= end[0]) + (blockIdx.x >= end[1]);
        sec = w[i];
        out = y[i];
        rows = m[i];
        return blockIdx.x - (i ? end[i - 1] : 0);
    }
};

template<class block, int cols, int rows = 1, class group_t = xe_single>
__global__ static void xe_gemv(xe_sections w, const int8_t * xq, const float * scales, const float * sums,
        const uint16_t * table, float * y, int m, int n, int nb, bool add_center, group_t group = {}) {
    const int bid = group.select(w, y, m);
    __shared__ __align__(16) uint16_t lut[block::entries];
    xe_load_lut<block>(lut, table);
    const float scale = *reinterpret_cast<const float *>(table + block::entries);
    const int lane = threadIdx.x & 31;
    const int sb = lane & 7;
    const int col = blockIdx.y*cols;
    const int step = gridDim.x*(blockDim.x/32)*rows;
    for (int row = (bid*(blockDim.x/32) + threadIdx.x/32)*rows; row < m; row += step) {
        float acc[rows][cols] = {};
#pragma unroll 2
        for (int base = 0; base < nb; base += 4) {
            const int j = base + lane/8;
            const unsigned mask = __ballot_sync(0xffffffff, j < nb);
            if (j < nb) {
                int weights[rows][8];
                float gs[rows];
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    const int64_t b = w.first + int64_t(row + r < m ? row + r : row)*nb + j;
                    gs[r] = xe_ring<block>(w, b, sb, mask, lut, scale, weights[r]);
                }
#pragma unroll
                for (int t = 0; t < cols; ++t) {
                    if (cols == 1 || col + t < n) {
                        const int64_t idx = (int64_t(col + t)*nb + j)*8 + sb;
                        const int4 * px = reinterpret_cast<const int4 *>(xq) + 2*idx;
                        const int4 a = px[0], b4 = px[1];
                        const int x[8] = { a.x, a.y, a.z, a.w, b4.x, b4.y, b4.z, b4.w };
#pragma unroll
                        for (int r = 0; r < rows; ++r) {
                            int d = 0;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                d = __dp4a(weights[r][i], x[i], d);
                            }
                            acc[r][t] = fmaf(float(d)*gs[r], scales[idx], acc[r][t]);
                            if constexpr (rows == 1 && block::has_center) {
                                acc[r][t] = fmaf(__half2float(w.centers[w.first + int64_t(row)*nb + j]), sums[idx], acc[r][t]);
                            }
                        }
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            if (row + r >= m) {
                break;
            }
            // Keep the separate center pass at run time to preserve load scheduling on Blackwell.
            if (rows > 1 && add_center) {
                for (int j = lane; j < nb*8; j += 32) {
                    const float c = __half2float(w.centers[w.first + int64_t(row + r)*nb + j/8]);
#pragma unroll
                    for (int t = 0; t < cols; ++t) {
                        if (col + t < n) {
                            acc[r][t] = fmaf(c, sums[int64_t(col + t)*nb*8 + j], acc[r][t]);
                        }
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < cols; ++t) {
#pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    acc[r][t] += __shfl_down_sync(0xffffffff, acc[r][t], d);
                }
                if (!lane && (cols == 1 || col + t < n)) {
                    y[int64_t(col + t)*m + row + r] = acc[r][t];
                }
            }
        }
    }
}

// Store rings in K-major order so each warp reads adjacent rows for m16n8k32.
template<class block>
__global__ static void xe_expand(xe_sections w, const uint16_t * table, int4 * out, float * scales, int m, int nr) {
    __shared__ __align__(16) uint16_t lut[block::entries];
    xe_load_lut<block>(lut, table);
    const float scale = *reinterpret_cast<const float *>(table + block::entries);
    for (int base = blockIdx.x*blockDim.x; base < m*nr; base += gridDim.x*blockDim.x) {
        const int i = base + threadIdx.x;
        const unsigned mask = __ballot_sync(0xffffffff, i < m*nr);
        if (i >= m*nr) {
            continue;
        }
        const int row = i/nr;
        const int ring = i%nr;
        const int dest = ring*m + row;
        int v[8];
        scales[dest] = xe_ring<block>(w, w.first + i/8, ring & 7, mask, lut, scale, v);
        out[2*dest + 0] = make_int4(v[0], v[1], v[2], v[3]);
        out[2*dest + 1] = make_int4(v[4], v[5], v[6], v[7]);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ static __forceinline__ void xe_mma(int (&d)[4], int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// One MMA spans exactly one scale interval. Apply the scales before adding the next dot product.
template<bool polar, int rm, int cn>
__global__ static void xe_gemm(const int * weights, const float * ws, const half * centers,
        const int * x, const float * xs, const float * sums, float * y, int m, int n, int nr, int ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int g = lane/4, c = lane%4;
    const int row = (blockIdx.x*2 + threadIdx.x/32%2)*16*rm;
    const int col = (blockIdx.y*2 + threadIdx.x/64)*8*cn;
    if (row >= m || col >= n) {
        return;
    }
    float acc[rm][cn][4] = {};
#pragma unroll 2
    for (int r = 0; r < nr; ++r) {
        int b[cn][2];
        float sx[cn][2];
        [[maybe_unused]] float sum[cn][2];
#pragma unroll
        for (int j = 0; j < cn; ++j) {
            const int t = col + j*8;
            const int64_t p = (int64_t(r)*n + min(t + g, n - 1))*8 + c;
            b[j][0] = x[p];
            b[j][1] = x[p + 4];
#pragma unroll
            for (int z = 0; z < 2; ++z) {
                const int64_t u = int64_t(r)*n + min(t + 2*c + z, n - 1);
                sx[j][z] = xs[u];
                if constexpr (polar) {
                    sum[j][z] = sums[u];
                }
            }
        }
#pragma unroll
        for (int i = 0; i < rm; ++i) {
            const int r0 = min(row + 16*i + g, m - 1);
            const int r1 = min(row + 16*i + g + 8, m - 1);
            const int * a0 = weights + (r*m + r0)*8 + c;
            const int * a1 = weights + (r*m + r1)*8 + c;
            const float sw[2] = { ws[r*m + r0], ws[r*m + r1] };
#pragma unroll
            for (int j = 0; j < cn; ++j) {
                int d[4];
                xe_mma(d, a0[0], a1[0], a0[4], a1[4], b[j][0], b[j][1]);
#pragma unroll
                for (int z = 0; z < 4; ++z) {
                    float v = fmaf(float(d[z])*sw[z/2], sx[j][z%2], acc[i][j][z]);
                    if constexpr (polar) {
                        v = fmaf(__half2float(centers[((z < 2 ? r0 : r1)*nr + r)/8]), sum[j][z%2], v);
                    }
                    acc[i][j][z] = v;
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < rm; ++i) {
#pragma unroll
        for (int j = 0; j < cn; ++j) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int a = row + 16*i + g + 8*(z/2);
                const int b = col + 8*j + 2*c + z%2;
                if (a < m && b < n) {
                    y[int64_t(b)*ld + a] = acc[i][j][z];
                }
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// GEMM for 5-16 tokens. Weights are staged in shared memory with cp.async and decoded per ring, so one m16n8k32 MMA covers one scale interval.
// The integer result starts at 0x4B400000 (12582912.0f), which turns the conversion to float into a subtraction folded in the FMA.
__device__ __forceinline__ void xe_tc_copy16(void* s, const void* g)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t) __cvta_generic_to_shared(s)), "l"(g) : "memory");
}
__device__ __forceinline__ void xe_tc_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void xe_tc_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

#define XE_TC_BIAS 0x4B400000
__device__ __forceinline__ void xe_tc_mma(float (&f)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
    int d0 = XE_TC_BIAS, d1 = XE_TC_BIAS, d2 = XE_TC_BIAS, d3 = XE_TC_BIAS;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    f[0] = __int_as_float(d0); f[1] = __int_as_float(d1); f[2] = __int_as_float(d2); f[3] = __int_as_float(d3);
}

#endif

template <int PASSES, bool polar>
__global__ static void xe_quant_tc(const float * x, int8_t * xq, float * xs, int k, int n)
{
    const int b = blockIdx.x, t = threadIdx.x, tok = blockIdx.y, nb = k >> 8, w = t >> 5;
    if (b >= nb) return;
    const size_t base = (size_t) tok * k + (size_t) b * 256;
    float v = (tok < n) ? x[base + t] : 0.0f;
    float a = fabsf(v), sum = v;
    for (int o = 16; o > 0; o >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        if constexpr (polar) {
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
    }
    const float scale_x = fmaxf(a, 1e-30f) / 127.0f;
    const float q = fminf(fmaxf(rintf(v / scale_x), -127.0f), 127.0f);
    const int kk = t & 63;
    xq[base + (t & ~63) + ((kk >> 2) & 3) * 16 + (kk >> 5) * 8 + ((kk >> 4) & 1) * 4 + (kk & 3)] = (int8_t) q;
    const int slot = ((tok & 7) >> 1) * 2 * PASSES + (tok >> 3) * 2 + (tok & 1);
    if ((t & 31) == 0) xs[((size_t) b * 8 + w) * 8 * PASSES + slot] = scale_x;
    if constexpr (polar) {
        // The center is shared by all eight rings. Sum the original input before quantization.
        __shared__ float partial[8];
        if ((t & 31) == 0) partial[w] = sum;
        __syncthreads();
        if (t < 8) {
            sum = partial[t];
            for (int d = 4; d > 0; d >>= 1) {
                sum += __shfl_xor_sync(0xff, sum, d);
            }
            if (t == 0) xs[(size_t(nb)*8 + b)*8*PASSES + slot] = sum;
        }
    }
}

template <class block, int PASSES, int WR, int WK, class group_t = xe_single>
__global__ static void xe_gemm_tc(xe_sections sec, const int8_t * xq, const float * xs, const uint16_t * table, float * y, int k, int m, int n, group_t group = {})
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bid = group.select(sec, y, m);
    constexpr int B = block::depth, L = !block::has_trellis ? 2 * B : B == 2 ? 8 : 12, K = 2 * B, BY = 32 * B, ROW = BY + 16, T8 = 8 * PASSES, NST = 2;
    constexpr uint32_t M = ((1u << L) - 1) << 1;
    static_assert(WK == 2 || WK == 4, "sums are split in quarters");
    static_assert(PASSES == 1 || PASSES == 2, "PASSES = 1 or 2");
    __shared__ __align__(16) uint8_t W[WR * WK][NST][16 * ROW];
    __shared__ __align__(16) uint32_t lut[(1 << L) / 2];
    __shared__ float part[WR][WK][16][T8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3, wr = warp % WR, kp = warp / WR, nblk = k >> 8;
    uint8_t* const stage = W[warp][0];
    for (int i = lane; i < NST * 16; i += 32) *reinterpret_cast<uint4*>(stage + i * ROW) = make_uint4(0u, 0u, 0u, 0u);
    xe_load_lut<block>(reinterpret_cast<uint16_t *>(lut), table);
    const float scale = *reinterpret_cast<const float *>(table + block::entries);
    const size_t first = size_t(sec.first);

    const int finA = 4 * B * (c + 1), eA = finA >> 3, eB = (finA + 16 * B) >> 3, tr = 8 * (eA + 1) - finA;
    constexpr int V = L + K, OVERLAP = B <= 3;
    const int w0 = L > K || B < 5 ? (c ? 0 : -1) : (finA - V) >> 5, wB = B <= 4 ? w0 + (OVERLAP ? 1 : 2) : (finA + 16 * B - V) >> 5;
    uint32_t selA = 0, selB = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { selA |= (uint32_t) max(0, min(eA - i - 4 * w0, 7)) << (4 * i); selB |= (uint32_t) max(0, min(eB - i - 4 * wB, 7)) << (4 * i); }
    const int s1 = tr + K - 1, s2 = tr - 1;
    uint32_t de[B], a[B];
    #pragma unroll
    for (int r = 0; r < B; ++r) { const int i = 32 * r + lane, f = i / (2 * B), s = i % (2 * B); de[r] = (uint32_t) (f * nblk * BY + s * 16); a[r] = (uint32_t) (f * ROW + 16 + s * 16); }
    const int j0 = kp * nblk / WK, j1 = (kp + 1) * nblk / WK, middle = WK == 2 ? (2 * kp + 1) * nblk / 4 : -1;

    struct Head { float g0, g1; uint32_t s0, s1; float c0, c1; float4 sum; };
    struct Input { uint4 x[PASSES]; float4 s[2]; };

    for (int u = bid; u * WR * 16 < m; u += gridDim.x) {
        const int row0 = (u * WR + wr) * 16;
        const bool active = row0 < m;
        float acc[PASSES][4], before[PASSES][4];
        #pragma unroll
        for (int p = 0; p < PASSES; ++p)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[p][i] = before[p][i] = 0.0f;
        if (active && j0 < j1) {
            const uint8_t* base = sec.codes + (first + (size_t) row0 * nblk) * BY;
            auto fetch = [&] (int st, int j) {
                if (j < j1) {
                    #pragma unroll
                    for (int r = 0; r < B; ++r) xe_tc_copy16(stage + st * (16 * ROW) + a[r], base + (de[r] + (uint32_t) (j * BY)));
                }
                xe_tc_commit();
            };
            const half* pg = sec.gravity + first + (size_t) (row0 + g) * nblk;
            const uint32_t* pn = reinterpret_cast<const uint32_t*>(sec.rings) + first + (size_t) (row0 + g) * nblk;
            auto head = [&] (Head& h, int j) {
                h.g0 = __half2float(pg[j]);
                h.g1 = __half2float(pg[8 * nblk + j]);
                h.s0 = __ldg(pn + j);
                h.s1 = __ldg(pn + 8 * nblk + j);
                if constexpr (block::has_center) {
                    const half * pc = sec.centers + first + size_t(row0 + g)*nblk + j;
                    h.c0 = __half2float(pc[0]) / scale;
                    h.c1 = __half2float(pc[8 * nblk]) / scale;
                    const float * sums = xs + (size_t(nblk)*8 + j)*T8 + c*2*PASSES;
                    if constexpr (PASSES == 2) {
                        h.sum = __ldg(reinterpret_cast<const float4 *>(sums));
                    } else {
                        const float2 pair = __ldg(reinterpret_cast<const float2 *>(sums));
                        h.sum = make_float4(pair.x, pair.y, 0.f, 0.f);
                    }
                }
            };
            const uint4* px = reinterpret_cast<const uint4*>(xq + (size_t) g * k + (size_t) j0 * 256) + c;
            const float* ps = xs + ((size_t) j0 * 8 * 4 + c) * (2 * PASSES);
            auto input = [&] (Input& e) {
                e.x[0] = __ldg(px);
                if constexpr (PASSES == 2) { e.x[1] = __ldg(px + k / 2); e.s[0] = __ldg(reinterpret_cast<const float4*>(ps)); e.s[1] = __ldg(reinterpret_cast<const float4*>(ps + 16)); }
                else { const float2 p = __ldg(reinterpret_cast<const float2*>(ps)), q = __ldg(reinterpret_cast<const float2*>(ps + 8)); e.s[0] = make_float4(p.x, p.y, 0.f, 0.f); e.s[1] = make_float4(q.x, q.y, 0.f, 0.f); }
                px += 4; ps += 16 * PASSES;
            };
            #pragma unroll
            for (int i = 0; i < NST - 1; ++i) fetch(i, j0 + i);
            Head h, h2; Input e, e2;
            head(h2, j0); input(e2);
            int st = 0;
            #pragma unroll 1
            for (int j = j0; j < j1; ++j) {
                if (WK == 2 && j == middle) {
                    #pragma unroll
                    for (int p = 0; p < PASSES; ++p)
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) { before[p][i] = acc[p][i]; acc[p][i] = 0.0f; }
                }
                int next = st + NST - 1; if (next >= NST) next -= NST;
                fetch(next, j + NST - 1);
                h = h2;
                if (j + 1 < j1) head(h2, j + 1);
                xe_tc_wait<NST - 1>();
                __syncwarp();
                const uint32_t* fw = reinterpret_cast<const uint32_t*>(stage + st * (16 * ROW) + g * ROW + 16) + w0;
                if constexpr (block::has_center) {
                    #pragma unroll
                    for (int q = 0; q < PASSES; ++q) {
                        const float x0 = q ? h.sum.z : h.sum.x, x1 = q ? h.sum.w : h.sum.y;
                        acc[q][0] = fmaf(h.c0, x0, acc[q][0]);
                        acc[q][1] = fmaf(h.c0, x1, acc[q][1]);
                        acc[q][2] = fmaf(h.c1, x0, acc[q][2]);
                        acc[q][3] = fmaf(h.c1, x1, acc[q][3]);
                    }
                }
                const float m0 = -0.9375f * h.g0, m1 = -0.9375f * h.g1;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    e = e2;
                    if (p < 3 || j + 1 < j1) input(e2);
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int sb = 2 * p + s;
                        uint32_t w[4];
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const uint32_t* q = fw + r * (2 * ROW) + sb * B;
                            const uint32_t* z = B <= 4 ? q + 2 : q + (wB - w0);
                            const uint32_t u0 = q[0], u1 = q[1], u2 = z[0], u3 = OVERLAP || (B >= 5 && c == 3) ? 0u : z[1];
                            const uint32_t vA = __byte_perm(u0, u1, selA), vB = OVERLAP ? __byte_perm(u1, u2, selB) : __byte_perm(u2, u3, selB);
                            const uint8_t* l = reinterpret_cast<const uint8_t*>(lut);
                            w[r] = __byte_perm(*reinterpret_cast<const uint16_t*>(l + ((vA >> s1) & M)), *reinterpret_cast<const uint16_t*>(l + ((vA >> s2) & M)), 0x5410);
                            w[2 + r] = __byte_perm(*reinterpret_cast<const uint16_t*>(l + ((vB >> s1) & M)), *reinterpret_cast<const uint16_t*>(l + ((vB >> s2) & M)), 0x5410);
                        }
                        const uint32_t n0 = 4 * sb <= 19 ? h.s0 << (19 - 4 * sb < 0 ? 0 : 19 - 4 * sb) : h.s0 >> (4 * sb - 19 < 0 ? 0 : 4 * sb - 19);
                        const uint32_t n1 = 4 * sb <= 19 ? h.s1 << (19 - 4 * sb < 0 ? 0 : 19 - 4 * sb) : h.s1 >> (4 * sb - 19 < 0 ? 0 : 4 * sb - 19);
                        const float g0 = fmaf(h.g0, __uint_as_float((n0 & 0x780000u) | 0x3F800000u), m0), g1 = fmaf(h.g1, __uint_as_float((n1 & 0x780000u) | 0x3F800000u), m1);
                        const float r0 = g0 * -12582912.0f, r1 = g1 * -12582912.0f;
                        #pragma unroll
                        for (int q = 0; q < PASSES; ++q) {
                            float f[4];
                            xe_tc_mma(f, w[0], w[1], w[2], w[3], s ? e.x[q].z : e.x[q].x, s ? e.x[q].w : e.x[q].y);
                            const float d0 = q ? e.s[s].z : e.s[s].x, d1 = q ? e.s[s].w : e.s[s].y;
                            acc[q][0] = fmaf(fmaf(f[0], g0, r0), d0, acc[q][0]); acc[q][1] = fmaf(fmaf(f[1], g0, r0), d1, acc[q][1]);
                            acc[q][2] = fmaf(fmaf(f[2], g1, r1), d0, acc[q][2]); acc[q][3] = fmaf(fmaf(f[3], g1, r1), d1, acc[q][3]);
                        }
                    }
                }
                __syncwarp();
                if (++st == NST) st = 0;
            }
            xe_tc_wait<0>();
        }
        {
            #pragma unroll
            for (int q = 0; q < PASSES; ++q)
                #pragma unroll
                for (int i = 0; i < 4; ++i) { if (WK == 2) acc[q][i] = before[q][i] + acc[q][i]; part[wr][kp][g + 8 * (i >> 1)][8 * q + 2 * c + (i & 1)] = acc[q][i]; }
            __syncthreads();
        }
        if (active && kp == 0) {
            #pragma unroll
            for (int q = 0; q < PASSES; ++q)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int f = g + 8 * (i >> 1), t = 8 * q + 2 * c + (i & 1);
                    float v = acc[q][i] + part[wr][1][f][t];
                    if (WK == 4) v += part[wr][2][f][t] + part[wr][3][f][t];
                    v *= scale;
                    if (t < n) y[(size_t) t * m + row0 + f] = v;
                }
        }
        __syncthreads();
    }
#else
    NO_DEVICE_CODE;
#endif
}

// GEMM for more than 16 tokens. Each block of 256 threads decodes its rings straight into shared memory, so packed weights are the only VRAM reads.
// Rows of 16 bytes keep the 32 lanes of a load on different shared-memory banks. Two buffers overlap the VRAM reads with the dot products.
template<class block, int M, int N>
__global__ static void xe_gemm_pp(xe_sections w, const int8_t * xq, const float * xs, const uint16_t * table, float * y, int k, int m, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(block::has_trellis, "trellis only");
    constexpr int B = block::depth;
    constexpr int R = M + N <= 128 ? 4 : 2; // rings per step
    constexpr int NW = M*R/256, NX = N*R/256;
    constexpr int cols = M*N/2048;          // tiles of 8 tokens per warp, for two tiles of 16 rows
    constexpr int groups = N/8/cols;
    static_assert(NW > 0 && NX > 0 && cols*groups*8 == N && 8/groups*32 == M, "unsupported tile");
    __shared__ __align__(16) uint16_t lut[block::entries];
    __shared__ __align__(16) uint4 W[2][R][2][M];
    __shared__ __align__(16) uint4 X[2][R][2][N];
    __shared__ float sw[2][M][R];
    __shared__ float sx[2][N][R];
    xe_load_lut<block>(lut, table);
    __syncthreads();

    const int tid = threadIdx.x, warp = tid/32, g = tid%32/4, c = tid%4;
    const int nb = k/256, steps = k/(32*R);
    const int row0 = warp/groups*32, tok0 = warp%groups*cols*8;
    const int first_row = blockIdx.x*M, first_tok = blockIdx.y*N;

    uint32_t code[NW][B + 1];
    float gs[NW];
    uint4 xv[NX][2];
    float xscale[NX];

    // VRAM to registers. Rows and tokens past the end read as zeros.
    auto fetch = [&](int step) {
        const int base = step%(8/R)*R;
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int i = tid + j*256, row = first_row + i/R, ring = base + i%R;
            gs[j] = 0;
#pragma unroll
            for (int q = 0; q <= B; ++q) {
                code[j][q] = 0;
            }
            if (row < m) {
                const int64_t b = w.first + int64_t(row)*nb + step/(8/R);
                const auto * p = reinterpret_cast<const uint32_t *>(w.codes) + (b*8 + ring)*B;
                code[j][0] = ring ? p[-1] : 0;
#pragma unroll
                for (int q = 0; q < B; ++q) {
                    code[j][q + 1] = p[q];
                }
                gs[j] = __half2float(w.gravity[b])*((1 + ((w.rings[b*4 + ring/2] >> (4*(ring & 1))) & 15))/16.0f);
            }
        }
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int i = tid + j*256, tok = first_tok + i/R, ring = step*R + i%R;
            xv[j][0] = xv[j][1] = make_uint4(0, 0, 0, 0);
            xscale[j] = 0;
            if (tok < n) {
                const auto * p = reinterpret_cast<const uint4 *>(xq + int64_t(tok)*k) + 2*ring;
                xv[j][0] = p[0];
                xv[j][1] = p[1];
                xscale[j] = xs[int64_t(tok)*(k/32) + ring];
            }
        }
    };
    // Registers to shared memory. The 12-bit history always fits in the previous word.
    auto store = [&](int buf) {
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int i = tid + j*256;
            uint32_t be[B + 1], v[8];
#pragma unroll
            for (int q = 0; q <= B; ++q) {
                be[q] = __byte_perm(code[j][q], 0, 0x0123);
            }
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int end = 32 + 4*B*(q + 1), a = end/32, o = end%32;
                const uint32_t bits = o ? __funnelshift_r(be[o ? a : 0], be[a - 1], 32 - o) : be[a - 1];
                v[q] = uint32_t(lut[(bits >> (2*B)) & (block::entries - 1)]) | (uint32_t(lut[bits & (block::entries - 1)]) << 16);
            }
            W[buf][i%R][0][i/R] = make_uint4(v[0], v[1], v[2], v[3]);
            W[buf][i%R][1][i/R] = make_uint4(v[4], v[5], v[6], v[7]);
            sw[buf][i/R][i%R] = gs[j];
        }
#pragma unroll
        for (int j = 0; j < NX; ++j) {
            const int i = tid + j*256;
            X[buf][i%R][0][i/R] = xv[j][0];
            X[buf][i%R][1][i/R] = xv[j][1];
            sx[buf][i/R][i%R] = xscale[j];
        }
    };

    float acc[2][cols][4] = {};
    fetch(0);
    store(0);
    __syncthreads();
    for (int step = 0; step < steps; ++step) {
        const int buf = step & 1;
        if (step + 1 < steps) {
            fetch(step + 1);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int a = row0 + 16*i + g;
                const uint32_t a0 = reinterpret_cast<const uint32_t *>(&W[buf][r][0][a])[c], a1 = reinterpret_cast<const uint32_t *>(&W[buf][r][0][a + 8])[c];
                const uint32_t a2 = reinterpret_cast<const uint32_t *>(&W[buf][r][1][a])[c], a3 = reinterpret_cast<const uint32_t *>(&W[buf][r][1][a + 8])[c];
                const float g0 = sw[buf][a][r], g1 = sw[buf][a + 8][r];
                const float r0 = g0*-12582912.0f, r1 = g1*-12582912.0f;
#pragma unroll
                for (int j = 0; j < cols; ++j) {
                    const int t = tok0 + 8*j;
                    const float s0 = sx[buf][t + 2*c][r], s1 = sx[buf][t + 2*c + 1][r];
                    float f[4];
                    xe_tc_mma(f, a0, a1, a2, a3, reinterpret_cast<const uint32_t *>(&X[buf][r][0][t + g])[c], reinterpret_cast<const uint32_t *>(&X[buf][r][1][t + g])[c]);
                    acc[i][j][0] = fmaf(fmaf(f[0], g0, r0), s0, acc[i][j][0]);
                    acc[i][j][1] = fmaf(fmaf(f[1], g0, r0), s1, acc[i][j][1]);
                    acc[i][j][2] = fmaf(fmaf(f[2], g1, r1), s0, acc[i][j][2]);
                    acc[i][j][3] = fmaf(fmaf(f[3], g1, r1), s1, acc[i][j][3]);
                }
            }
        }
        if (step + 1 < steps) {
            store(buf ^ 1);
            __syncthreads();
        }
    }
    const float scale = *reinterpret_cast<const float *>(table + block::entries);
    if constexpr (block::has_center) {
        const float * sums = xs + int64_t(n)*k/32;
        for (int b = 0; b < nb; ++b) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int a = first_row + row0 + 16*i + g;
                const auto * center = w.centers + w.first;
                const float c0 = a < m ? __half2float(center[int64_t(a)*nb + b])/scale : 0;
                const float c1 = a + 8 < m ? __half2float(center[int64_t(a + 8)*nb + b])/scale : 0;
#pragma unroll
                for (int j = 0; j < cols; ++j) {
                    const int t = first_tok + tok0 + 8*j + 2*c;
                    const float s0 = t < n ? sums[int64_t(t)*nb + b] : 0;
                    const float s1 = t + 1 < n ? sums[int64_t(t + 1)*nb + b] : 0;
                    acc[i][j][0] += c0*s0;
                    acc[i][j][1] += c0*s1;
                    acc[i][j][2] += c1*s0;
                    acc[i][j][3] += c1*s1;
                }
            }
        }
    }
    (void) 0; // Keep nvcc 12.6 from dropping the unroll pragma.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < cols; ++j) {
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const int a = first_row + row0 + 16*i + g + 8*(z/2), t = first_tok + tok0 + 8*j + 2*c + z%2;
                if (a < m && t < n) {
                    y[int64_t(t)*m + a] = acc[i][j][z]*scale;
                }
            }
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

// Grids measured on an RTX 5070 Ti: split the input when the matrix is wide, share the table across two row groups when it is not.
template<class block, int passes>
void launch_tc(ggml_backend_cuda_context & ctx, xe_sections w, const float * x, const uint16_t * table, float * y, int k, int m, int n) {
    const auto stream = ctx.stream();
    const int tokens = 8*passes;
    const int sm = ggml_cuda_info().devices[ctx.device].nsm;
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), size_t(tokens)*k);
    ggml_cuda_pool_alloc<float> xs(ctx.pool(), size_t(tokens)*(k/32 + (block::has_center ? k/256 : 0)));
    xe_quant_tc<passes, block::has_center><<<dim3(k/256, tokens), 256, 0, stream>>>(x, xq.get(), xs.get(), k, n);
    if (block::has_center ? m == 19968 && k == 6656 : passes == 2 ? m >= 6656 : m < 2*k) {
        xe_gemm_tc<block, passes, 1, 4><<<std::min(sm*6, m/16), 128, 0, stream>>>(w, xq.get(), xs.get(), table, y, k, m, n);
    } else {
        xe_gemm_tc<block, passes, 2, 2><<<std::min(sm*4, (m/16 + 1)/2), 128, 0, stream>>>(w, xq.get(), xs.get(), table, y, k, m, n);
    }
}

template<class block>
void launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * a = dst->src[0];
    const auto * b = dst->src[1];
    const ggml_type lut_type = a->type == GGML_TYPE_XE_T4C ? GGML_TYPE_XE_T4 : a->type;
    const auto * table = ctx.xeiron_tables[lut_type - GGML_TYPE_XE_T2];
    const xe_sections w = xe_storage(a);
    auto * y = static_cast<float *>(dst->data);
    const int m = int(a->ne[1]);
    const int k = int(a->ne[0]);
    const int n = int(dst->ne[1]);
    const dim3 threads(32, warps);
    const auto stream = ctx.stream();
    if (dst->op == GGML_OP_GET_ROWS) {
        const auto * ids = static_cast<const int32_t *>(b->data);
        xe_rows<block><<<unsigned((int64_t(n)*(k/256) + warps - 1)/warps), threads, 0, stream>>>(w, ids, y, table, n, m, k/256);
    } else if (!xe_reference() && (n <= 16 || ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc))) {
        const auto * packed = reinterpret_cast<const uint16_t *>(table + block::entries);
        if (n >= (block::has_center ? 5 : 6) && n <= 16 && m % 16 == 0 && ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)) {
            const auto * x = static_cast<const float *>(b->data);
            if (n <= 8) {
                launch_tc<block, 1>(ctx, w, x, packed, y, k, m, n);
            } else {
                launch_tc<block, 2>(ctx, w, x, packed, y, k, m, n);
            }
            return;
        }
        if constexpr (block::has_trellis) {
            if (n > 16) {
                ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), size_t(n)*k);
                ggml_cuda_pool_alloc<float> xs(ctx.pool(), size_t(n)*(k/32 + (block::has_center ? k/256 : 0)));
                float * sums = block::has_center ? xs.get() + size_t(n)*k/32 : nullptr;
                xe_quant<block::has_center><<<unsigned(size_t(n)*k/256), 256, 0, stream>>>(static_cast<const float *>(b->data), xq.get(), xs.get(), sums, 0, k/256);
                if (n <= 64) {
                    xe_gemm_pp<block, 64, 64><<<dim3((m + 63)/64, 1), 256, 0, stream>>>(w, xq.get(), xs.get(), packed, y, k, m, n);
                } else {
                    xe_gemm_pp<block, 128, 128><<<dim3((m + 127)/128, (n + 127)/128), 256, 0, stream>>>(w, xq.get(), xs.get(), packed, y, k, m, n);
                }
                return;
            }
        }
        const size_t count = size_t(n)*k;
        ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), count);
        ggml_cuda_pool_alloc<float> scales(ctx.pool(), count/32*(block::has_center ? 2 : 1));
        float * sums = block::has_center ? scales.get() + count/32 : nullptr;
        xe_quant<<<unsigned(count/256), 256, 0, stream>>>(static_cast<const float *>(b->data), xq.get(), scales.get(), sums, n > 16 ? n : 0, k/256);
        const int sm = ggml_cuda_info().devices[ctx.device].nsm;
        const int grid = std::min(sm*6, (m + 7)/8);
        if (n == 1) {
            xe_gemv<block, 1><<<grid, 256, 0, stream>>>(w, xq.get(), scales.get(), sums, packed, y, m, n, k/256, block::has_center);
        } else if (n > 16) {
            const int tile = std::min(m, std::max(1, (64*1024*1024)/k));
            ggml_cuda_pool_alloc<int4> weights(ctx.pool(), size_t(tile)*k/16);
            ggml_cuda_pool_alloc<float> ws(ctx.pool(), size_t(tile)*k/32);
            const int nr = k/32;
            for (int first = 0; first < m; ) {
                const int rows = std::min(tile, m - first);
                xe_sections base = w;
                base.first += int64_t(first)*(k/256);
                const int blocks = std::min(sm*6, (rows*nr + 255)/256);
                xe_expand<block><<<blocks, 256, 0, stream>>>(base, packed, weights.get(), ws.get(), rows, nr);
                const dim3 tiles((rows + 63)/64, (n + 63)/64);
                xe_gemm<block::has_center, 2, 4><<<tiles, 128, 0, stream>>>(
                    reinterpret_cast<const int *>(weights.get()), ws.get(), block::has_center ? w.centers + base.first : nullptr,
                    reinterpret_cast<const int *>(xq.get()), scales.get(), sums, y + first, rows, n, nr, m);
                first += rows;
            }
        } else if (n <= 3) {
            xe_gemv<block, 3><<<grid, 256, 0, stream>>>(w, xq.get(), scales.get(), sums, packed, y, m, n, k/256, block::has_center);
        } else {
            const dim3 tiles(std::min(sm*4, (m + 15)/16), (n + 7)/8);
            xe_gemv<block, 8, 4><<<tiles, 128, 0, stream>>>(w, xq.get(), scales.get(), sums, packed, y, m, n, k/256, block::has_center);
        }
    } else if (n <= 16) {
        const auto * x = static_cast<const float *>(b->data);
        const unsigned grid = (unsigned(m) + warps - 1)/warps;
        if (n == 1) {
            xe_matvec<block, 1><<<grid, threads, 0, stream>>>(w, x, y, table, m, n, k);
        } else {
            xe_matvec<block, 4><<<dim3(grid, (n + 3)/4), threads, 0, stream>>>(w, x, y, table, m, n, k);
        }
    } else {
        // Bound scratch even for the vocabulary projection. GEMM accumulates in FP32.
        const int tile = std::min(m, std::max(1, (16*1024*1024)/k));
        ggml_cuda_pool_alloc<half> x(ctx.pool(), size_t(n)*k);
        ggml_cuda_pool_alloc<half> rows(ctx.pool(), size_t(tile)*k);
        ggml_get_to_fp16_cuda(b->type)(b->data, x.get(), int64_t(n)*k, stream);
        const float alpha = 1.f, beta = 0.f;
        for (int first = 0; first < m; ) {
            const int count = std::min(tile, m - first);
            xe_sections base = w;
            base.first += int64_t(first)*(k/256);
            xe_rows<block><<<unsigned((int64_t(count)*(k/256) + warps - 1)/warps), threads, 0, stream>>>(
                base, nullptr, rows.get(), table, count, count, k/256);
            CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N, count, n, k,
                &alpha, rows.get(), CUDA_R_16F, k, x.get(), CUDA_R_16F, k, &beta, y + first, CUDA_R_32F, m,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            first += count;
        }
    }
}

template<class block>
static void xe_group_launch(ggml_backend_cuda_context & ctx, ggml_tensor ** nodes, int count) {
    const auto * a = nodes[0]->src[0];
    const auto * b = nodes[0]->src[1];
    const auto * table = reinterpret_cast<const uint16_t *>(ctx.xeiron_tables[a->type - GGML_TYPE_XE_T2] + block::entries);
    const auto * x = static_cast<const float *>(b->data);
    const int k = a->ne[0], n = b->ne[1], tokens = n == 1 ? 1 : n <= 8 ? 8 : 16;
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), size_t(tokens)*k);
    ggml_cuda_pool_alloc<float> xs(ctx.pool(), size_t(tokens)*k/32);
    xe_group group = {};
    int grid = 0;
    for (int i = 0; i < count; ++i) {
        group.w[i] = xe_storage(nodes[i]->src[0]);
        group.y[i] = static_cast<float *>(nodes[i]->data);
        group.m[i] = nodes[i]->ne[0];
        grid += group.m[i]/(n == 1 ? 8 : 16);
        group.end[i] = grid;
    }
    if (n == 1) {
        xe_quant<<<k/256, 256, 0, stream>>>(x, xq.get(), xs.get(), nullptr, 0, k/256);
        xe_gemv<block, 1, 1><<<grid, 256, 0, stream>>>({}, xq.get(), xs.get(), nullptr, table, nullptr, 0, n, k/256, false, group);
    } else if (n <= 8) {
        xe_quant_tc<1, false><<<dim3(k/256, tokens), 256, 0, stream>>>(x, xq.get(), xs.get(), k, n);
        xe_gemm_tc<block, 1, 1, 4><<<grid, 128, 0, stream>>>({}, xq.get(), xs.get(), table, nullptr, k, 0, n, group);
    } else {
        xe_quant_tc<2, false><<<dim3(k/256, tokens), 256, 0, stream>>>(x, xq.get(), xs.get(), k, n);
        xe_gemm_tc<block, 2, 1, 4><<<grid, 128, 0, stream>>>({}, xq.get(), xs.get(), table, nullptr, k, 0, n, group);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

int ggml_cuda_xeiron_group(ggml_backend_cuda_context & ctx, ggml_tensor ** nodes, int count) {
    const int n = nodes[0]->ne[1];
    const auto type = nodes[0]->src[0]->type;
    if (count < 2 || (type != GGML_TYPE_XE_T3 && type != GGML_TYPE_XE_T4) || xe_reference() ||
            (n != 1 && (n < 6 || n > 16 || !ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)))) {
        return 0;
    }
    int num = 0;
    for (; num < std::min(count, 3); ++num) {
        const auto * op = nodes[num];
        if (op->op != GGML_OP_MUL_MAT || op->src[1] != nodes[0]->src[1] || op->src[0]->type != type ||
                op->ne[0] % 16 || !(op->flags & GGML_TENSOR_FLAG_COMPUTE) || !ggml_cuda_xeiron_supports(op) ||
                op->src[0]->op != GGML_OP_NONE || op->src[2] || op->src[3] || op->view_src) {
            break;
        }
    }
    if (num < 2) {
        return 0;
    }
    if (type == GGML_TYPE_XE_T4) {
        xe_group_launch<xe_block<4, false>>(ctx, nodes, num);
    } else {
        xe_group_launch<xe_block<3, false>>(ctx, nodes, num);
    }
    return num - 1;
}

void ggml_cuda_xeiron(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_XE_T2: launch<xe_block<2, false>>(ctx, dst); break;
        case GGML_TYPE_XE_T3: launch<xe_block<3, false>>(ctx, dst); break;
        case GGML_TYPE_XE_T4: launch<xe_block<4, false>>(ctx, dst); break;
        case GGML_TYPE_XE_T4C: launch<xe_block<4, true, true>>(ctx, dst); break;
        case GGML_TYPE_XE_P3: launch<xe_block<3, true>>(ctx, dst); break;
        case GGML_TYPE_XE_P4: launch<xe_block<4, true>>(ctx, dst); break;
        case GGML_TYPE_XE_P5: launch<xe_block<5, true>>(ctx, dst); break;
        case GGML_TYPE_XE_P6: launch<xe_block<6, true>>(ctx, dst); break;
        default: GGML_ABORT("unsupported XEIRON type");
    }
}
#endif
