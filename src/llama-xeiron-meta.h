// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#pragma once

#include <nlohmann/json_fwd.hpp>

struct gguf_context;

void llama_xeiron_metadata(gguf_context * ctx, const nlohmann::json & toc);
void llama_xeiron_draft_metadata(gguf_context * ctx, const nlohmann::json & toc);
void llama_xeiron_vision_metadata(gguf_context * ctx, const nlohmann::json & toc);
