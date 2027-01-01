// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#include "llama-xeiron-meta.h"

#include "llama-hparams.h"
#include "llama.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using json = nlohmann::json;

const std::string & text(const json & value) {
    const auto & s = value.get_ref<const std::string &>();
    if (s.empty() || s.find('\0') != std::string::npos) {
        throw std::runtime_error("XEIRON: empty string or embedded NUL in metadata");
    }
    return s;
}

uint32_t bounded(const json & value, const char * name, uint32_t max_value, uint32_t min_value = 1) {
    if (!value.is_number_unsigned() || value < min_value || value > max_value) {
        throw std::runtime_error(std::string("XEIRON: invalid ") + name);
    }
    return value.get<uint32_t>();
}

float positive(const json & config, const char * name) {
    const auto & value = config.at(name);
    if (!value.is_number() || !std::isfinite(value.get<float>()) || value.get<float>() <= 0.0f) {
        throw std::runtime_error(std::string("XEIRON: invalid ") + name);
    }
    return value.get<float>();
}

void set_vocab(gguf_context * ctx, const json & files, const json & config) {
    const auto tokenizer = json::parse(text(files.at("tokenizer.json")));
    const auto settings  = json::parse(text(files.at("tokenizer_config.json")));
    const auto & model   = tokenizer.at("model");
    const auto & pre     = tokenizer.at("pre_tokenizer");
    const auto & steps   = pre.at("pretokenizers");

    // inkling2 uses the GPT-4o split pattern with ignore_merges.
    static const char * pattern = R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    if (model.at("type") != "BPE" || model.at("ignore_merges") != true ||
        !tokenizer.value("normalizer", json()).is_null() ||
        pre.at("type") != "Sequence" || !steps.is_array() || steps.size() != 2 ||
        steps.at(0).at("type") != "Split" || steps.at(0).at("pattern").at("Regex") != pattern ||
        steps.at(0).at("behavior") != "Isolated" || steps.at(0).value("invert", false) ||
        steps.at(1).at("type") != "ByteLevel" || steps.at(1).at("add_prefix_space") != false ||
        steps.at(1).at("use_regex") != false) {
        throw std::runtime_error("XEIRON: unsupported Muse pre-tokenizer");
    }

    const uint32_t n_vocab = bounded(config.at("vocab_size"), "vocab_size", 1 << 20);
    const auto & vocab = model.at("vocab");
    const auto & added = tokenizer.at("added_tokens");
    if (!vocab.is_object() || !added.is_array() || vocab.size() + added.size() != n_vocab) {
        throw std::runtime_error("XEIRON: inconsistent Muse vocabulary size");
    }
    std::vector<const char *> tokens(n_vocab, nullptr);
    std::vector<int32_t> types(n_vocab, LLAMA_TOKEN_TYPE_NORMAL);
    std::unordered_map<std::string, uint32_t> specials;
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        const uint32_t id = bounded(it.value(), "vocabulary id", n_vocab - 1, 0);
        if (tokens[id] || it.key().empty() || it.key().find('\0') != std::string::npos) {
            throw std::runtime_error("XEIRON: invalid or duplicate vocabulary entry");
        }
        tokens[id] = it.key().c_str();
    }
    for (const auto & token : added) {
        const uint32_t id = bounded(token.at("id"), "added token id", n_vocab - 1, 0);
        const auto & content = text(token.at("content"));
        if (token.at("special") != true || tokens[id] || vocab.contains(content) || !specials.emplace(content, id).second) {
            throw std::runtime_error("XEIRON: invalid or duplicate Muse special token");
        }
        tokens[id] = content.c_str();
        types[id] = LLAMA_TOKEN_TYPE_CONTROL;
    }

    const auto & pairs = model.at("merges");
    if (!pairs.is_array() || pairs.empty() || pairs.size() > (1u << 22)) {
        throw std::runtime_error("XEIRON: invalid BPE merges");
    }
    std::vector<std::string> merges;
    std::vector<const char *> merge_ptrs;
    merges.reserve(pairs.size());
    merge_ptrs.reserve(pairs.size());
    for (const auto & pair : pairs) {
        if (!pair.is_array() || pair.size() != 2) {
            throw std::runtime_error("XEIRON: expected a pair of BPE tokens");
        }
        const auto & a = text(pair.at(0));
        const auto & b = text(pair.at(1));
        if (a.find(' ') != std::string::npos || b.find(' ') != std::string::npos) {
            throw std::runtime_error("XEIRON: expected byte-level BPE merges");
        }
        merges.push_back(a + " " + b);
        merge_ptrs.push_back(merges.back().c_str());
    }
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "inkling2");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merge_ptrs.data(), merge_ptrs.size());

    const auto & bos = text(settings.at("bos_token"));
    if (tokenizer.contains("post_processor")) {
        const auto & post = tokenizer.at("post_processor");
        const auto & single = post.at("single");
        if (post.at("type") != "TemplateProcessing" || single.size() != 2 ||
            single.at(0).at("SpecialToken").at("id") != bos || single.at(1).at("Sequence").at("id") != "A") {
            throw std::runtime_error("XEIRON: unsupported Muse post-processor");
        }
    }
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id",     specials.at(bos));
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id",     specials.at(text(settings.at("eos_token"))));
    gguf_set_val_u32(ctx, "tokenizer.ggml.padding_token_id", specials.at(text(settings.at("pad_token"))));
    gguf_set_val_u32(ctx, "tokenizer.ggml.eot_token_id",     specials.at("<|eot|>"));
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", true);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_sep_token", false);
    if (files.contains("chat_template.jinja")) {
        gguf_set_val_str(ctx, "tokenizer.chat_template", text(files.at("chat_template.jinja")).c_str());
    }
}

} // namespace

void llama_xeiron_metadata(gguf_context * ctx, const nlohmann::json & toc) {
    const auto & files = toc.at("arch").at("custom").at("config_files");
    const auto root = json::parse(text(files.at("config.json")));
    const auto & config = root.at("text_config");
    if (root.at("model_type") != "muse_glimmer" || config.value("attention_bias", false) ||
        config.value("hidden_activation", "silu") != "silu" || config.value("tie_word_embeddings", false) ||
        config.at("rope_parameters").value("rope_type", "default") != "default") {
        throw std::runtime_error("XEIRON: expected a Muse Glimmer text model");
    }
    gguf_set_val_str(ctx, "general.architecture", "muse-glimmer");
    gguf_set_val_str(ctx, "general.type", "model");
    if (toc.contains("modelo")) {
        const auto & model = toc.at("modelo");
        if (model.contains("nombre")) {
            gguf_set_val_str(ctx, "general.name", text(model.at("nombre")).c_str());
        }
        if (model.contains("fuente") && model.at("fuente").contains("licencia")) {
            gguf_set_val_str(ctx, "general.license", text(model.at("fuente").at("licencia")).c_str());
        }
    }
    if (files.contains("generation_config.json")) {
        const auto generation = json::parse(text(files.at("generation_config.json")));
        if (generation.contains("top_k")) {
            gguf_set_val_i32(ctx, "general.sampling.top_k", (int32_t) bounded(generation.at("top_k"), "top_k", 1 << 20, 0));
        }
        if (generation.contains("top_p")) {
            gguf_set_val_f32(ctx, "general.sampling.top_p", positive(generation, "top_p"));
        }
        if (generation.contains("temperature")) {
            gguf_set_val_f32(ctx, "general.sampling.temp", positive(generation, "temperature"));
        }
    }

    const uint32_t n_layer   = bounded(config.at("num_hidden_layers"), "num_hidden_layers", LLAMA_MAX_LAYERS);
    const uint32_t n_ctx     = bounded(config.at("max_position_embeddings"), "max_position_embeddings", 1 << 24);
    const uint32_t n_head    = bounded(config.at("num_attention_heads"), "num_attention_heads", 512);
    const uint32_t n_head_kv = bounded(config.at("num_key_value_heads"), "num_key_value_heads", n_head);
    const uint32_t head_dim  = bounded(config.at("head_dim"), "head_dim", 512);
    const auto & layers = config.at("layer_types");
    if (head_dim % 2 || n_head % n_head_kv || !layers.is_array() || layers.size() != n_layer) {
        throw std::runtime_error("XEIRON: inconsistent Muse attention configuration");
    }
    std::vector<int8_t> swa;
    for (const auto & layer : layers) {
        if (layer != "sliding_attention" && layer != "full_attention") {
            throw std::runtime_error("XEIRON: unknown Muse attention layer type");
        }
        swa.push_back(layer == "sliding_attention");
    }
    gguf_set_val_u32(ctx, "muse-glimmer.block_count", n_layer);
    gguf_set_val_u32(ctx, "muse-glimmer.context_length", n_ctx);
    gguf_set_val_u32(ctx, "muse-glimmer.embedding_length", bounded(config.at("hidden_size"), "hidden_size", 1 << 16));
    gguf_set_val_u32(ctx, "muse-glimmer.feed_forward_length", bounded(config.at("intermediate_size"), "intermediate_size", 1 << 18));
    gguf_set_val_u32(ctx, "muse-glimmer.attention.head_count", n_head);
    gguf_set_val_u32(ctx, "muse-glimmer.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(ctx, "muse-glimmer.attention.key_length", head_dim);
    gguf_set_val_u32(ctx, "muse-glimmer.attention.value_length", head_dim);
    gguf_set_val_u32(ctx, "muse-glimmer.attention.sliding_window", bounded(config.at("sliding_window"), "sliding_window", n_ctx));
    gguf_set_arr_data(ctx, "muse-glimmer.attention.sliding_window_pattern", GGUF_TYPE_BOOL, swa.data(), swa.size());
    gguf_set_val_f32(ctx, "muse-glimmer.rope.freq_base", positive(config.at("rope_parameters"), "rope_theta"));
    gguf_set_val_f32(ctx, "muse-glimmer.attention.layer_norm_rms_epsilon", positive(config, "rms_norm_eps"));
    gguf_set_val_f32(ctx, "muse-glimmer.final_logit_softcapping", positive(config, "final_logit_softcapping"));
    gguf_set_val_f32(ctx, "muse-glimmer.logit_scale", positive(config, "output_multiplier"));
    set_vocab(ctx, files, config);
}

void llama_xeiron_draft_metadata(gguf_context * ctx, const nlohmann::json & toc) {
    if (!toc.contains("cuantizacion") || !toc.at("cuantizacion").contains("dflash_integrada") ||
        !toc.at("cuantizacion").at("dflash_integrada").contains("config")) {
        throw std::runtime_error("XEIRON: missing dflash_integrada configuration");
    }
    const auto & files = toc.at("arch").at("custom").at("config_files");
    const auto root = json::parse(text(files.at("config.json")));
    const auto & text_config = root.at("text_config");
    const auto & config = toc.at("cuantizacion").at("dflash_integrada").at("config");
    if (!config.contains("architectures") || !config.at("architectures").is_array() ||
        config.at("architectures").size() != 1 || config.at("architectures").at(0) != "DFlash2DraftModel") {
        throw std::runtime_error("XEIRON: expected a DFlash2DraftModel draft model");
    }
    if (config.at("hidden_size") != text_config.at("hidden_size") ||
        config.at("vocab_size") != text_config.at("vocab_size")) {
        throw std::runtime_error("XEIRON: draft hidden_size or vocab_size does not match the main model");
    }
    if (!config.contains("dflash_config")) {
        throw std::runtime_error("XEIRON: missing dflash_config in draft configuration");
    }
    const auto & dflash_config = config.at("dflash_config");

    const uint32_t n_layer   = bounded(config.at("num_hidden_layers"), "num_hidden_layers", LLAMA_MAX_LAYERS);
    const uint32_t n_ctx     = bounded(config.at("max_position_embeddings"), "max_position_embeddings", 1 << 24);
    const uint32_t n_head    = bounded(config.at("num_attention_heads"), "num_attention_heads", 512);
    const uint32_t n_head_kv = bounded(config.at("num_key_value_heads"), "num_key_value_heads", n_head);
    const uint32_t head_dim  = bounded(config.at("head_dim"), "head_dim", 512);
    const uint32_t embd      = bounded(config.at("hidden_size"), "hidden_size", 1 << 16);
    const uint32_t ff        = bounded(config.at("intermediate_size"), "intermediate_size", 1 << 18);
    const uint32_t vocab     = bounded(config.at("vocab_size"), "vocab_size", 1 << 20);
    if (head_dim % 2 || n_head % n_head_kv) {
        throw std::runtime_error("XEIRON: inconsistent draft attention configuration");
    }
    if (!config.at("is_causal").is_boolean()) {
        throw std::runtime_error("XEIRON: invalid is_causal");
    }
    bool use_sliding_window = false;
    if (config.contains("use_sliding_window")) {
        if (!config.at("use_sliding_window").is_boolean()) {
            throw std::runtime_error("XEIRON: invalid use_sliding_window");
        }
        use_sliding_window = config.at("use_sliding_window").get<bool>();
    }

    gguf_set_val_str(ctx, "general.architecture", "dflash");
    gguf_set_val_u32(ctx, "dflash.block_count", n_layer);
    gguf_set_val_u32(ctx, "dflash.context_length", n_ctx);
    gguf_set_val_u32(ctx, "dflash.embedding_length", embd);
    gguf_set_val_u32(ctx, "dflash.feed_forward_length", ff);
    gguf_set_val_u32(ctx, "dflash.attention.head_count", n_head);
    gguf_set_val_u32(ctx, "dflash.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(ctx, "dflash.attention.key_length", head_dim);
    gguf_set_val_u32(ctx, "dflash.attention.value_length", head_dim);
    gguf_set_val_f32(ctx, "dflash.attention.layer_norm_rms_epsilon", positive(config, "rms_norm_eps"));
    gguf_set_val_f32(ctx, "dflash.rope.freq_base", positive(config.at("rope_parameters"), "rope_theta"));
    gguf_set_val_bool(ctx, "dflash.attention.causal", config.at("is_causal").get<bool>());
    if (use_sliding_window) {
        gguf_set_val_u32(ctx, "dflash.attention.sliding_window", bounded(config.at("sliding_window"), "sliding_window", n_ctx));
        const auto & layers = config.at("layer_types");
        if (!layers.is_array() || layers.size() != n_layer) {
            throw std::runtime_error("XEIRON: inconsistent draft layer_types");
        }
        std::vector<int8_t> pattern;
        pattern.reserve(layers.size());
        for (const auto & layer : layers) {
            if (layer != "sliding_attention" && layer != "full_attention") {
                throw std::runtime_error("XEIRON: unknown draft attention layer type");
            }
            pattern.push_back(layer == "sliding_attention");
        }
        gguf_set_arr_data(ctx, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, pattern.data(), pattern.size());
    }
    gguf_set_val_u32(ctx, "dflash.block_size", bounded(dflash_config.at("block_size"), "block_size", 1 << 16));
    gguf_set_val_u32(ctx, "dflash.conv_kernel_size", bounded(dflash_config.at("conv_kernel_size"), "conv_kernel_size", 1 << 16));
    gguf_set_val_u32(ctx, "dflash.conv_group_size", bounded(dflash_config.at("conv_group_size"), "conv_group_size", 1 << 16));
    gguf_set_val_u32(ctx, "dflash.selector_rank", bounded(dflash_config.at("selector_rank"), "selector_rank", 1 << 16));
    gguf_set_val_u32(ctx, "dflash.selector_top_k", bounded(dflash_config.at("selector_top_k"), "selector_top_k", 1 << 16));
    const auto & target_ids = dflash_config.at("target_layer_ids");
    if (!target_ids.is_array() || target_ids.empty()) {
        throw std::runtime_error("XEIRON: invalid target_layer_ids");
    }
    std::vector<int32_t> target_layers;
    target_layers.reserve(target_ids.size());
    for (const auto & id : target_ids) {
        target_layers.push_back(int32_t(bounded(id, "target_layer_id", 1 << 20, 0) + 1));
    }
    gguf_set_arr_data(ctx, "dflash.target_layers", GGUF_TYPE_INT32, target_layers.data(), target_layers.size());
    gguf_set_val_u32(ctx, "tokenizer.ggml.mask_token_id", bounded(dflash_config.at("mask_token_id"), "mask_token_id", vocab - 1, 0));
    set_vocab(ctx, files, text_config);
}

void llama_xeiron_vision_metadata(gguf_context * ctx, const json & toc) {
    const auto & files = toc.at("arch").at("custom").at("config_files");
    const auto root = json::parse(text(files.at("config.json")));
    if (!root.contains("vision_config") || !root.at("vision_config").is_object()) {
        throw std::runtime_error("XEIRON: missing vision_config");
    }
    const auto & v = root.at("vision_config");
    const auto processor = json::parse(text(files.at("processor_config.json")));
    const auto & image = processor.at("image_processor");
    const auto embd = bounded(v.at("hidden_size"), "hidden_size", 8192);
    const auto ff = bounded(v.at("intermediate_size"), "intermediate_size", 65536);
    const auto layers = bounded(v.at("num_hidden_layers"), "num_hidden_layers", 256);
    const auto heads = bounded(v.at("num_attention_heads"), "num_attention_heads", 256);
    const auto out = bounded(root.at("text_config").at("hidden_size"), "text hidden_size", 65536);
    if (v.at("model_type") != "muse_glimmer_vision" || v.at("use_ij_pos_encoding") != true ||
            v.at("hidden_act") != "gelu" || v.at("patch_temporal") != 2 || v.at("video_compression_ratio") != 4 ||
            v.at("patch_size") != 14 || v.at("merge_size") != 2 || v.at("pos_emb_height") != 32 ||
            v.at("pos_emb_width") != 32 || v.at("rope_parameters").at("rope_theta") != 10000 ||
            embd % 256 || ff % 256 || embd % (4*heads) || image.at("patch_size") != 14 ||
            image.at("merge_size") != 2 || image.at("temporal_patch_size") != 2) {
        throw std::runtime_error("XEIRON: unsupported Muse 1.5 vision configuration");
    }
    const auto & pattern = v.at("layer_types");
    if (!pattern.is_array() || pattern.size() != layers) {
        throw std::runtime_error("XEIRON: invalid vision layer_types");
    }
    for (uint32_t i = 0; i < layers; ++i) {
        const bool global = (i + 1) % 4 == 0 || i + 1 == layers;
        if (pattern.at(i) != (global ? "full_attention" : "window_attention")) {
            throw std::runtime_error("XEIRON: unsupported vision attention pattern");
        }
    }

    gguf_set_val_str(ctx, "general.architecture", "clip");
    gguf_set_val_str(ctx, "general.type", "mmproj");
    gguf_set_val_str(ctx, "general.name", "Muse Glimmer 1.5 vision");
    gguf_set_val_bool(ctx, "clip.has_vision_encoder", true);
    gguf_set_val_str(ctx, "clip.vision.projector_type", "muse-glimmer-1.5");
    gguf_set_val_u32(ctx, "clip.vision.projection_dim", out);
    gguf_set_val_u32(ctx, "clip.vision.image_size", 32*14*2);
    gguf_set_val_u32(ctx, "clip.vision.patch_size", 14);
    gguf_set_val_u32(ctx, "clip.vision.spatial_merge_size", 2);
    gguf_set_val_u32(ctx, "clip.vision.embedding_length", embd);
    gguf_set_val_u32(ctx, "clip.vision.feed_forward_length", ff);
    gguf_set_val_u32(ctx, "clip.vision.block_count", layers);
    gguf_set_val_u32(ctx, "clip.vision.attention.head_count", heads);
    gguf_set_val_f32(ctx, "clip.vision.attention.layer_norm_epsilon", positive(v, "layer_norm_eps"));
    for (const char * key : {"image_mean", "image_std"}) {
        const auto & data = image.at(key);
        if (!data.is_array() || data.size() != 3) {
            throw std::runtime_error("XEIRON: invalid image normalization");
        }
        float values[3];
        for (size_t i = 0; i < 3; ++i) {
            values[i] = data.at(i).get<float>();
            if (!std::isfinite(values[i]) || (std::string(key) == "image_std" && values[i] <= 0)) {
                throw std::runtime_error("XEIRON: invalid image normalization");
            }
        }
        gguf_set_arr_data(ctx, (std::string("clip.vision.") + key).c_str(), GGUF_TYPE_FLOAT32, values, 3);
    }
}
