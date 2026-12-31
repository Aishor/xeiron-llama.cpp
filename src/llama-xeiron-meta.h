#pragma once

#include <nlohmann/json_fwd.hpp>

struct gguf_context;

void llama_xeiron_metadata(gguf_context * ctx, const nlohmann::json & toc);
void llama_xeiron_draft_metadata(gguf_context * ctx, const nlohmann::json & toc);
void llama_xeiron_vision_metadata(gguf_context * ctx, const nlohmann::json & toc);
