// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#include "mtmd-swap.h"

#include <stdexcept>

mtmd_weight_swap::~mtmd_weight_swap() {
    release();
}

void mtmd_weight_swap::init(ggml_context * ctx, ggml_backend_buffer_type_t buft, ggml_backend_buffer_t lend) {
    if (acquired) {
        release();
    }
    this->ctx = ctx;
    this->buft = buft;
    this->lend = lend;
    entries.clear();
    host_storage.clear();
    backup.clear();
    owned_buf.reset();
    scratch_ctx.reset();
    scratch_tensor = nullptr;
    acquired = false;
    used_lent = false;
    saved = false;
    first_offset = 0;
    backup_size = 0;
    if (ctx == nullptr) {
        return;
    }
    size_t alignment = buft != nullptr ? ggml_backend_buft_get_alignment(buft) : 1;
    size_t host_offset = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        size_t nbytes = ggml_nbytes(t);
        host_offset = GGML_PAD(host_offset, 64);
        entry e;
        e.tensor = t;
        e.host_offset = host_offset;
        e.nbytes = nbytes;
        size_t alloc_size = buft != nullptr ? ggml_backend_buft_get_alloc_size(buft, t) : nbytes;
        e.slot_size = GGML_PAD(alloc_size, alignment);
        entries.push_back(e);
        host_offset += nbytes;
    }
    host_storage.resize(host_offset);
}

uint8_t * mtmd_weight_swap::host(const ggml_tensor * t) {
    for (const auto & e : entries) {
        if (e.tensor == t) {
            return host_storage.data() + e.host_offset;
        }
    }
    GGML_ABORT("tensor not found");
}

bool mtmd_weight_swap::active() const {
    return acquired;
}

bool mtmd_weight_swap::lent() const {
    return used_lent;
}

void mtmd_weight_swap::reset_all_tensors() {
    for (auto & e : entries) {
        e.tensor->data = nullptr;
        e.tensor->buffer = nullptr;
        e.tensor->extra = nullptr;
    }
}

void mtmd_weight_swap::make_scratch() {
    ggml_init_params params;
    params.mem_size = 4096;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    scratch_ctx = ggml_context_ptr(ggml_init(params));
    scratch_tensor = ggml_new_tensor_1d(scratch_ctx.get(), GGML_TYPE_I8, static_cast<int64_t>(backup_size));
    void * addr = static_cast<char *>(ggml_backend_buffer_get_base(lend)) + first_offset;
    if (ggml_backend_tensor_alloc(lend, scratch_tensor, addr) != GGML_STATUS_SUCCESS) {
        scratch_tensor = nullptr;
        scratch_ctx.reset();
        throw std::runtime_error("mtmd_weight_swap: failed to allocate scratch tensor");
    }
}

void mtmd_weight_swap::save_backup() {
    if (saved) {
        return;
    }
    backup.resize(backup_size);
    if (scratch_tensor == nullptr) {
        make_scratch();
    }
    ggml_backend_tensor_get(scratch_tensor, backup.data(), 0, backup_size);
    saved = true;
}

void mtmd_weight_swap::restore_backup() {
    if (!saved) {
        return;
    }
    ggml_backend_tensor_set(scratch_tensor, backup.data(), 0, backup_size);
}

void mtmd_weight_swap::acquire() {
    if (acquired) {
        return;
    }
    if (ctx == nullptr || buft == nullptr) {
        throw std::runtime_error("mtmd_weight_swap: not initialized");
    }

    // Try the lent buffer first.
    bool use_lent = false;
    if (lend != nullptr && ggml_backend_buffer_get_type(lend) == buft && !ggml_backend_buffer_is_host(lend)) {
        size_t alignment = ggml_backend_buft_get_alignment(buft);
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(lend));
        first_offset = static_cast<size_t>(GGML_PAD(base_addr, alignment) - base_addr);
        size_t total_slots = 0;
        for (const auto & e : entries) {
            total_slots += e.slot_size;
        }
        size_t buffer_size = ggml_backend_buffer_get_size(lend);
        if (first_offset <= buffer_size && total_slots <= buffer_size - first_offset) {
            use_lent = true;
            backup_size = total_slots;
        }
    }

    if (use_lent) {
        size_t offset = first_offset;
        for (auto & e : entries) {
            e.device_offset = offset;
            offset += e.slot_size;
        }
        if (!saved) {
            save_backup();
        }
        void * base = ggml_backend_buffer_get_base(lend);
        for (auto & e : entries) {
            void * addr = static_cast<char *>(base) + e.device_offset;
            if (ggml_backend_tensor_alloc(lend, e.tensor, addr) != GGML_STATUS_SUCCESS) {
                reset_all_tensors();
                restore_backup();
                throw std::runtime_error("mtmd_weight_swap: failed to allocate tensor in lent buffer");
            }
        }
        for (const auto & e : entries) {
            ggml_backend_tensor_set(e.tensor, host_storage.data() + e.host_offset, 0, e.nbytes);
        }
        acquired = true;
        used_lent = true;
        return;
    }

    // Fall back to a dedicated buffer.
    owned_buf = ggml_backend_buffer_ptr(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    if (!owned_buf) {
        reset_all_tensors();
        throw std::runtime_error("mtmd_weight_swap: failed to allocate buffer");
    }
    ggml_backend_buffer_set_usage(owned_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & e : entries) {
        ggml_backend_tensor_set(e.tensor, host_storage.data() + e.host_offset, 0, e.nbytes);
    }
    acquired = true;
    used_lent = false;
}

void mtmd_weight_swap::release() {
    if (!acquired) {
        return;
    }
    if (used_lent) {
        if (saved) {
            restore_backup();
        }
        reset_all_tensors();
    } else {
        reset_all_tensors();
        owned_buf.reset();
    }
    acquired = false;
}
