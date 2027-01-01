// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#pragma once

#include "common-context.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
inline bool ggml_cuda_is_xeiron(ggml_type type) {
    return type >= GGML_TYPE_XE_T2 && type <= GGML_TYPE_XE_T4C;
}

void ggml_cuda_xeiron_transfer(const ggml_tensor * t, const void * src, void * dst, size_t offset, size_t size,
        cudaStream_t stream, size_t rows = 1, size_t pitch = 0, size_t host_pitch = 0, uint8_t value = 0);

inline bool ggml_cuda_xeiron_needs_copy(const ggml_tensor * src, const ggml_tensor * dst) {
    return (ggml_cuda_is_xeiron(src->type) || ggml_cuda_is_xeiron(dst->type)) &&
           (src->view_src || dst->view_src || src->type != dst->type || ggml_nbytes(src) != ggml_nbytes(dst));
}

bool ggml_cuda_xeiron_supports(const ggml_tensor * op);
void ggml_cuda_xeiron_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * graph);
int ggml_cuda_xeiron_group(ggml_backend_cuda_context & ctx, ggml_tensor ** nodes, int count);
void ggml_cuda_xeiron(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif
