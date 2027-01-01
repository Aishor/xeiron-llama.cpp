// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Tables are immutable for the life of the process. A conflicting table is an error.
GGML_API bool ggml_xeiron_register(enum ggml_type type, const int8_t * points, size_t bytes, float scale);
GGML_API const int8_t * ggml_xeiron_trellis(enum ggml_type type, float * scale);
GGML_API const float * ggml_xeiron_points(enum ggml_type type);

#define GGML_XEIRON_DECLARE(name) \
    GGML_API void ggml_xeiron_decode_##name(const void * GGML_RESTRICT src, float * GGML_RESTRICT dst, int64_t n); \
    GGML_API void ggml_xeiron_dot_##name(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT x, size_t bx, const void * GGML_RESTRICT y, size_t by, int nrc)

GGML_XEIRON_DECLARE(t2);
GGML_XEIRON_DECLARE(t3);
GGML_XEIRON_DECLARE(t4);
GGML_XEIRON_DECLARE(p4);
GGML_XEIRON_DECLARE(p5);
GGML_XEIRON_DECLARE(p6);
GGML_XEIRON_DECLARE(p3);
GGML_XEIRON_DECLARE(t4c);

#undef GGML_XEIRON_DECLARE

#ifdef __cplusplus
}
#endif
