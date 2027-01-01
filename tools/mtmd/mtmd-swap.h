// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include <cstdint>
#include <vector>

// Keeps the weights of a projector in host memory and places them on the device only while it runs.
struct mtmd_weight_swap {
    mtmd_weight_swap() = default;
    mtmd_weight_swap(const mtmd_weight_swap &) = delete;
    mtmd_weight_swap & operator=(const mtmd_weight_swap &) = delete;
    ~mtmd_weight_swap();

    // ctx: tensors without a buffer (data == nullptr, buffer == nullptr). lend: optional, contents are restored by release()
    void init(ggml_context * ctx, ggml_backend_buffer_type_t buft, ggml_backend_buffer_t lend);
    uint8_t * host(const ggml_tensor * t);  // staging memory for the bytes of t, in the layout expected by ggml_backend_tensor_set
    void acquire();                         // throws std::runtime_error, leaves everything as before on failure
    void release();                         // no-op if not acquired; must not allocate device memory
    bool active() const;
    bool lent() const;                      // true if the last acquire() used the lent buffer

private:
    struct entry {
        ggml_tensor * tensor = nullptr;
        size_t host_offset = 0;
        size_t slot_size = 0;
        size_t nbytes = 0;
        size_t device_offset = 0;
    };

    std::vector<entry> entries;
    std::vector<uint8_t> host_storage;
    std::vector<uint8_t> backup;
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_backend_buffer_t lend = nullptr;
    ggml_backend_buffer_ptr owned_buf;
    ggml_context_ptr scratch_ctx;
    ggml_tensor * scratch_tensor = nullptr;
    bool acquired = false;
    bool used_lent = false;
    bool saved = false;
    size_t first_offset = 0;
    size_t backup_size = 0;

    void reset_all_tensors();
    void make_scratch();
    void save_backup();
    void restore_backup();
};
