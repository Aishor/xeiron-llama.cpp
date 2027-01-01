// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#pragma once

#include "llama.h"
#include "ggml-cpp.h"

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_xeiron_weight {
    size_t offset = 0;
    int head_dim = 0;
    float bias = 0;
    int bits = 0;
    bool center = false;
};

struct llama_xeiron {
    std::shared_ptr<FILE> file;
    gguf_context_ptr meta;
    ggml_context_ptr ctx;
    std::map<std::string, llama_xeiron_weight> weights;
    struct table {
        std::vector<int8_t> data;
        float scale;
    };
    std::map<ggml_type, table> tables;
};

// Return null for other formats. A recognized but invalid container is an error.
LLAMA_API std::unique_ptr<llama_xeiron> llama_xeiron_open(const char * path, FILE * file = nullptr);
LLAMA_API void llama_xeiron_rows(const llama_xeiron & xe, const ggml_tensor * tensor, size_t first, size_t count, void * dst);
// Largest device buffer owned by the model, null if there is none.
LLAMA_API ggml_backend_buffer_t llama_xeiron_weights_buffer(const llama_model * model);
void llama_xeiron_load(const llama_xeiron & xe, ggml_tensor * tensor, bool check);
