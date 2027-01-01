// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#include "llama-xeiron.h"
#include "llama-xeiron-container.h"
#include "llama-xeiron-meta.h"
#include "llama-impl.h"
#include "gguf.h"
#include "ggml-xeiron.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>

using json = nlohmann::json;

static std::vector<int8_t> decode_points(const std::string & encoded, size_t bytes) {
    const std::string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (encoded.size() != (bytes + 2)/3*4) {
        throw std::runtime_error("XEIRON: invalid trellis table length");
    }
    std::vector<int8_t> points;
    unsigned acc = 0;
    int bits = 0;
    for (size_t i = 0; i < encoded.size(); ++i) {
        if (i >= (bytes*8 + 5)/6 && encoded[i] == '=') {
            continue;
        }
        const size_t code = alphabet.find(encoded[i]);
        if (code == std::string::npos) {
            throw std::runtime_error("XEIRON: invalid base64 in trellis table");
        }
        acc = (acc << 6) | unsigned(code);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            points.push_back(int8_t(acc >> bits));
        }
    }
    if (points.size() != bytes || (acc & ((1u << bits) - 1))) {
        throw std::runtime_error("XEIRON: invalid trellis table padding");
    }
    return points;
}

struct xeiron_format {
    ggml_type type;
    int bits;
    bool center;
};

static void write_hadamard_metadata(gguf_context * meta, const std::vector<std::string> & rotated, const std::vector<std::string> & inverse) {
    if (rotated.empty() && inverse.empty()) {
        return;
    }
    gguf_set_val_u32(meta, "prism.hadamard.version", 1);
    gguf_set_val_u32(meta, "prism.hadamard.block_size", 64);
    gguf_set_val_str(meta, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
    gguf_set_val_str(meta, "prism.hadamard.axis", "input-last-dimension");
    gguf_set_val_str(meta, "prism.hadamard.sign_mode", "identity");
    if (!rotated.empty()) {
        std::vector<const char *> names;
        names.reserve(rotated.size());
        for (const auto & name : rotated) {
            names.push_back(name.c_str());
        }
        gguf_set_arr_str(meta, "prism.hadamard.weight_names", names.data(), names.size());
    }
    if (!inverse.empty()) {
        std::vector<const char *> names;
        names.reserve(inverse.size());
        for (const auto & name : inverse) {
            names.push_back(name.c_str());
        }
        gguf_set_arr_str(meta, "prism.hadamard.inverse_weight_names", names.data(), names.size());
    }
}

static void add_quantized_tensor(llama_xeiron & xe, const json & toc, const json & entries, size_t base,
        const std::string & src, const std::string & dst, int cols, int rows, int head_dim, bool permute,
        bool inverse_hadamard, bool require_hadamard,
        std::vector<std::string> & rotated, std::vector<std::string> & inverse_rotated) {
    // The draft codebooks have no .weight suffix.
    const auto & e = entries.at(entries.contains(src) ? src : src + ".weight");
    const auto & shape = e.at("shape");
    const std::string name = dst + ".weight";
    const std::string error = "XEIRON: invalid shape or sections for " + src;
    llama_xeiron_weight w{};
    w.offset = base + e.at("offset").get<size_t>();

    static const std::map<std::string, xeiron_format> formats = {
        { "clifford_polar_w2a_enr8_sc_sub8",  { GGML_TYPE_XE_T2, 2, false } },
        { "clifford_polar_w3a_enr12_sc_sub8", { GGML_TYPE_XE_T3, 3, false } },
        { "clifford_polar_w4_enr12_sc_sub8",  { GGML_TYPE_XE_T4, 4, false } },
        { "clifford_polar_w4_enr12_sub8",     { GGML_TYPE_XE_T4C, 4, true } },
        { "clifford_polar_w4_sub8",           { GGML_TYPE_XE_P4, 4, true } },
        { "clifford_polar_w5a_sub8",          { GGML_TYPE_XE_P5, 5, true } },
        { "clifford_polar_w6_sub8",           { GGML_TYPE_XE_P6, 6, true } },
        { "clifford_polar_w3a_sub8",          { GGML_TYPE_XE_P3, 3, true } },
    };
    auto it = formats.find(e.at("quant_fmt").get<std::string>());
    if (it == formats.end()) {
        throw std::runtime_error("XEIRON: unsupported weight format for " + src);
    }
    const auto type = it->second.type;
    w.bits = it->second.bits;
    w.center = it->second.center;
    w.head_dim = permute ? head_dim : 0;
    const size_t blocks = size_t(cols/256)*rows;
    if (!rows || cols % 256 || shape != json::array({rows, cols}) || e.at("bits") != w.bits ||
            e.at("block_size") != 256 || e.at("pad_len") != 0 || e.at("is_passthrough") != false ||
            e.at("len_packed") != blocks*32*w.bits || e.at("len_radii") != blocks*4 ||
            e.at("len_centers") != (w.center ? blocks*2 : 0) || e.at("len_gravity") != blocks*2 ||
            e.contains("disposicion") || (e.contains("act_scale_offset") && !e.at("act_scale_offset").is_null()) ||
            e.at("act_scale_len") != 0 || e.at("length") != blocks*ggml_type_size(type)) {
        throw std::runtime_error(error);
    }
    const auto lut = type == GGML_TYPE_XE_T4C ? GGML_TYPE_XE_T4 : type;
    if (lut <= GGML_TYPE_XE_T4 && !xe.tables.count(lut)) {
        const auto & table = toc.at("enrejado").at(std::to_string(w.bits));
        const int l = w.bits == 2 ? 8 : 12;
        const float scale = table.at("escala");
        if (!table.at("escala").is_number() || table.at("L") != l || !(scale > 0) || !std::isfinite(scale)) {
            throw std::runtime_error("XEIRON: invalid trellis parameters for " + src);
        }
        xe.tables[lut] = {decode_points(table.at("puntos_int8_base64"), size_t(2) << l), scale};
    }
    if (require_hadamard) {
        if (e.at("hadamard_group") != 64) {
            throw std::runtime_error("XEIRON: unsupported Hadamard group for " + src);
        }
        if (inverse_hadamard) {
            inverse_rotated.push_back(name);
        } else {
            rotated.push_back(name);
        }
    } else if (e.at("hadamard_group") == 64 && dst.compare(0, 4, "blk.") == 0) {
        rotated.push_back(name);
    } else if (e.at("hadamard_group") != 0) {
        throw std::runtime_error("XEIRON: unsupported Hadamard group for " + src);
    }
    auto * t = ggml_new_tensor_2d(xe.ctx.get(), type, cols, rows);
    ggml_set_name(t, name.c_str());
    gguf_add_tensor(xe.meta.get(), t);
    xe.weights.emplace(name, w);
}

static void read_tensors(llama_xeiron & xe, const json & toc, size_t base) {
    const auto config = json::parse(toc.at("arch").at("custom").at("config_files").at("config.json").get_ref<const std::string &>());
    const auto & h = config.at("text_config");
    const int layers = h.at("num_hidden_layers");
    const int embd   = h.at("hidden_size");
    const int ff     = h.at("intermediate_size");
    const int hd     = h.at("head_dim");
    const int q_size = hd*h.at("num_attention_heads").get<int>();
    const int k_size = hd*h.at("num_key_value_heads").get<int>();
    const int vocab  = h.at("vocab_size");
    const float q_scale = h.at("qk_scale_factor");
    if (!h.at("qk_scale_factor").is_number() || !std::isfinite(q_scale) || q_scale <= 0) {
        throw std::runtime_error("XEIRON: invalid qk_scale_factor");
    }
    const auto & entries = toc.at("entries");
    xe.ctx.reset(ggml_init({size_t(3 + 14*layers)*ggml_tensor_overhead(), nullptr, true}));
    if (!xe.ctx) {
        throw std::runtime_error("XEIRON: failed to allocate tensor metadata");
    }
    std::vector<std::string> rotated;
    std::vector<std::string> inverse_rotated;
    auto add = [&](const std::string & name, ggml_type type, int cols, int rows, llama_xeiron_weight w) {
        auto * t = ggml_new_tensor_2d(xe.ctx.get(), type, cols, rows);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(xe.meta.get(), t);
        xe.weights.emplace(name, w);
    };
    auto read = [&](const std::string & src, const std::string & dst, int cols, int rows, bool permute = false) {
        const auto & e = entries.at(src + ".weight");
        const auto & shape = e.at("shape");
        const std::string name = dst + ".weight";
        const std::string error = "XEIRON: invalid shape or sections for " + src;
        llama_xeiron_weight w{};
        w.offset = base + e.at("offset").get<size_t>();
        if (e.at("quant_fmt") == "passthrough") {
            if (rows != 0 || shape != json::array({cols}) || e.at("length") != 2*cols || e.at("dtype") != "bfloat16" || e.at("is_passthrough") != true) {
                throw std::runtime_error(error);
            }
            w.bias = dst == "output_norm" ? 0.f : 1.f;
            add(name, GGML_TYPE_F32, cols, 1, w);
            return;
        }
        add_quantized_tensor(xe, toc, entries, base, src, dst, cols, rows, hd, permute, false, false, rotated, inverse_rotated);
    };

    read("lm_head", "output", embd, vocab);
    read("model.language_model.embed_tokens", "token_embd", embd, vocab);
    read("model.language_model.norm", "output_norm", embd, 0);
    for (int i = 0; i < layers; ++i) {
        const std::string src = "model.language_model.layers." + std::to_string(i) + ".";
        const std::string dst = "blk." + std::to_string(i) + ".";
        read(src + "input_layernorm",             dst + "attn_norm",           embd, 0);
        read(src + "post_attention_layernorm",    dst + "post_attention_norm", embd, 0);
        read(src + "pre_feedforward_layernorm",   dst + "ffn_norm",            embd, 0);
        read(src + "post_feedforward_layernorm",  dst + "post_ffw_norm",       embd, 0);
        read(src + "self_attn.q_proj",            dst + "attn_q",              embd, q_size, true);
        read(src + "self_attn.k_proj",            dst + "attn_k",              embd, k_size, true);
        read(src + "self_attn.v_proj",            dst + "attn_v",              embd, k_size);
        read(src + "self_attn.o_proj",            dst + "attn_output",         q_size, embd);
        read(src + "self_attn.gate_proj",         dst + "attn_gate",           embd, q_size);
        read(src + "mlp.down_proj",              dst + "ffn_down",            ff, embd);
        read(src + "mlp.up_proj",                dst + "ffn_up",              embd, ff);
        read(src + "mlp.gate_proj",              dst + "ffn_gate",            embd, ff);
        add(dst + "attn_q_norm.weight", GGML_TYPE_F32, hd, 1, {0, 0, q_scale});
        add(dst + "attn_k_norm.weight", GGML_TYPE_F32, hd, 1, {0, 0, 1.f});
    }
    size_t visual = 0, draft = 0;
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        visual += it.key().compare(0, 7, "visual.") == 0;
        draft  += it.key().compare(0, 7, "dflash.") == 0;
    }
    if (entries.size() != size_t(3 + 12*layers) + visual + draft) {
        throw std::runtime_error("XEIRON: unexpected text tensors");
    }
    LLAMA_LOG_INFO("XEIRON: skipping %zu visual.* and %zu dflash.* tensors (text only)\n", visual, draft);
    write_hadamard_metadata(xe.meta.get(), rotated, inverse_rotated);
}

static void read_draft(llama_xeiron & xe, const json & toc, size_t base) {
    if (!toc.contains("cuantizacion") || !toc.at("cuantizacion").contains("dflash_integrada") ||
        !toc.at("cuantizacion").at("dflash_integrada").contains("config")) {
        throw std::runtime_error("XEIRON: missing dflash_integrada configuration");
    }
    const auto & config = toc.at("cuantizacion").at("dflash_integrada").at("config");
    if (!config.contains("dflash_config")) {
        throw std::runtime_error("XEIRON: missing dflash_config in draft configuration");
    }
    const auto & dflash_config = config.at("dflash_config");
    const int layers = config.at("num_hidden_layers").get<int>();
    const int embd   = config.at("hidden_size").get<int>();
    const int ff     = config.at("intermediate_size").get<int>();
    const int hd     = config.at("head_dim").get<int>();
    const int q_size = hd*config.at("num_attention_heads").get<int>();
    const int k_size = hd*config.at("num_key_value_heads").get<int>();
    const int vocab  = config.at("vocab_size").get<int>();
    const int kernel = dflash_config.at("conv_kernel_size").get<int>();
    const int group  = dflash_config.at("conv_group_size").get<int>();
    const int rank   = dflash_config.at("selector_rank").get<int>();
    const auto & target_ids = dflash_config.at("target_layer_ids");
    if (!target_ids.is_array() || target_ids.empty() || !layers || !embd || !ff || !hd || !q_size || !k_size ||
            !vocab || !kernel || !group || !rank || embd % group) {
        throw std::runtime_error("XEIRON: invalid draft configuration");
    }
    const int n_target = int(target_ids.size());
    const int conv_rows = 2*kernel*embd/group;
    const auto & entries = toc.at("entries");
    xe.ctx.reset(ggml_init({size_t(6 + 15*layers)*ggml_tensor_overhead(), nullptr, true}));
    if (!xe.ctx) {
        throw std::runtime_error("XEIRON: failed to allocate tensor metadata");
    }
    std::vector<std::string> rotated;
    std::vector<std::string> inverse_rotated;
    std::unordered_set<std::string> seen;
    auto add = [&](const std::string & name, ggml_type type, int cols, int rows, llama_xeiron_weight w) {
        auto * t = ggml_new_tensor_2d(xe.ctx.get(), type, cols, rows);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(xe.meta.get(), t);
        xe.weights.emplace(name, w);
    };
    auto read_norm = [&](const std::string & src, const std::string & dst, int cols) {
        const std::string key = src + ".weight";
        seen.insert(key);
        const auto & e = entries.at(key);
        const std::string error = "XEIRON: invalid shape or sections for " + src;
        if (e.at("quant_fmt") != "passthrough" || e.at("shape") != json::array({cols}) ||
                e.at("length") != 2*cols || e.at("dtype") != "bfloat16" || e.at("is_passthrough") != true) {
            throw std::runtime_error(error);
        }
        llama_xeiron_weight w{};
        w.offset = base + e.at("offset").get<size_t>();
        w.bias = 0.f;
        add(dst + ".weight", GGML_TYPE_F32, cols, 1, w);
    };
    auto read_quantized = [&](const std::string & src, const std::string & dst, int cols, int rows, bool inverse = false) {
        seen.insert(entries.contains(src) ? src : src + ".weight");
        add_quantized_tensor(xe, toc, entries, base, src, dst, cols, rows, 0, false, inverse, true, rotated, inverse_rotated);
    };
    auto read_base_kernel = [&](const std::string & src, const std::string & dst) {
        seen.insert(src);
        const auto & e = entries.at(src);
        const std::string error = "XEIRON: invalid shape or sections for " + src;
        if (e.at("quant_fmt") != "passthrough" || e.at("shape") != json::array({2, kernel, embd}) ||
                e.at("length") != size_t(2)*2*size_t(kernel)*size_t(embd) || e.at("dtype") != "bfloat16" ||
                e.at("is_passthrough") != true) {
            throw std::runtime_error(error);
        }
        llama_xeiron_weight w{};
        w.offset = base + e.at("offset").get<size_t>();
        w.bias = 0.f;
        auto * t = ggml_new_tensor_3d(xe.ctx.get(), GGML_TYPE_F32, embd, kernel, 2);
        ggml_set_name(t, dst.c_str());
        gguf_add_tensor(xe.meta.get(), t);
        xe.weights.emplace(dst, w);
    };

    read_quantized("dflash.fc", "fc", n_target*embd, embd);
    read_norm("dflash.hidden_norm", "enc.output_norm", embd);
    read_norm("dflash.norm", "output_norm", embd);
    read_quantized("dflash.candidate_selector.predecessor_codebook", "selector_predecessor", rank, vocab, true);
    read_quantized("dflash.candidate_selector.successor_codebook", "selector_successor", rank, vocab, true);
    read_quantized("dflash.candidate_selector.hidden_projection", "selector_hidden", embd, rank);
    for (int i = 0; i < layers; ++i) {
        const std::string src = "dflash.layers." + std::to_string(i) + ".";
        const std::string dst = "blk." + std::to_string(i) + ".";
        read_norm(src + "input_layernorm", dst + "attn_norm", embd);
        read_norm(src + "post_attention_layernorm", dst + "ffn_norm", embd);
        read_quantized(src + "self_attn.q_proj", dst + "attn_q", embd, q_size);
        read_quantized(src + "self_attn.k_proj", dst + "attn_k", embd, k_size);
        read_quantized(src + "self_attn.v_proj", dst + "attn_v", embd, k_size);
        read_quantized(src + "self_attn.o_proj", dst + "attn_output", q_size, embd);
        read_norm(src + "self_attn.q_norm", dst + "attn_q_norm", hd);
        read_norm(src + "self_attn.k_norm", dst + "attn_k_norm", hd);
        read_quantized(src + "mlp.gate_proj", dst + "ffn_gate", embd, ff);
        read_quantized(src + "mlp.up_proj", dst + "ffn_up", embd, ff);
        read_quantized(src + "mlp.down_proj", dst + "ffn_down", ff, embd);
        read_base_kernel(src + "attention_conv.base_kernel", dst + "attn_conv_base");
        read_quantized(src + "attention_conv.kernel_projection", dst + "attn_conv_proj", embd, conv_rows);
        read_base_kernel(src + "mlp_conv.base_kernel", dst + "ffn_conv_base");
        read_quantized(src + "mlp_conv.kernel_projection", dst + "ffn_conv_proj", embd, conv_rows);
    }
    size_t draft_count = 0;
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it.key().compare(0, 7, "dflash.") == 0) {
            ++draft_count;
            if (!seen.count(it.key())) {
                throw std::runtime_error("XEIRON: unread dflash tensor " + it.key());
            }
        }
    }
    if (seen.size() != draft_count) {
        throw std::runtime_error("XEIRON: unexpected dflash tensors");
    }
    write_hadamard_metadata(xe.meta.get(), rotated, inverse_rotated);
}

static void read_vision(llama_xeiron & xe, const json & toc, size_t base) {
    const auto & entries = toc.at("entries");
    auto param = [&](const char * key) {
        return int(gguf_get_val_u32(xe.meta.get(), gguf_find_key(xe.meta.get(), key)));
    };
    const int layers = param("clip.vision.block_count");
    const int embd = param("clip.vision.embedding_length");
    const int ff = param("clip.vision.feed_forward_length");
    const int hd = embd/param("clip.vision.attention.head_count");
    const int out = param("clip.vision.projection_dim");
    const int adapter = 4096;
    xe.ctx.reset(ggml_init({size_t(10 + 16*layers)*ggml_tensor_overhead(), nullptr, true}));
    if (!xe.ctx) {
        throw std::runtime_error("XEIRON: failed to allocate vision tensor metadata");
    }
    std::unordered_set<std::string> seen;
    auto entry = [&](const std::string & name) -> const json & {
        if (!entries.contains(name)) {
            throw std::runtime_error("XEIRON: missing vision tensor " + name);
        }
        seen.insert(name);
        return entries.at(name);
    };
    auto plain = [&](const std::string & src, const std::string & dst, int cols, int rows = 1, bool permute = false) {
        const auto & e = entry(src);
        const auto shape = rows == 1 ? json::array({cols}) : json::array({rows, cols});
        if (e.at("shape") != shape || e.at("quant_fmt") != "passthrough" || e.at("is_passthrough") != true ||
                e.at("dtype") != "bfloat16" || e.at("length") != size_t(rows)*cols*2) {
            throw std::runtime_error("XEIRON: invalid BF16 shape or format for " + src);
        }
        const bool patch = dst == "v.patch_embd.weight";
        for (int slab = 0; slab < (patch ? 2 : 1); ++slab) {
            const std::string name = dst + (slab ? ".1" : "");
            auto * t = patch ? ggml_new_tensor_4d(xe.ctx.get(), GGML_TYPE_F16, 14, 14, 3, rows)
                             : ggml_new_tensor_2d(xe.ctx.get(), GGML_TYPE_F32, cols, rows);
            ggml_set_name(t, name.c_str());
            gguf_add_tensor(xe.meta.get(), t);
            llama_xeiron_weight w{};
            w.offset = base + e.at("offset").get<size_t>() + slab*size_t(cols);
            w.head_dim = permute ? hd : 0;
            xe.weights.emplace(name, w);
        }
    };
    std::vector<std::string> rotated, inverse;
    auto matrix = [&](const std::string & src, const std::string & dst, int cols, int rows, bool permute = false) {
        const std::string name = src + ".weight";
        if (entry(name).at("quant_fmt") != "clifford_polar_w4_enr12_sub8") {
            throw std::runtime_error("XEIRON: unsupported vision format for " + name);
        }
        add_quantized_tensor(xe, toc, entries, base, name, dst, cols, rows, hd, permute, false, true, rotated, inverse);
    };
    auto norm = [&](const std::string & src, const std::string & dst) {
        plain(src + ".weight", dst + ".weight", embd);
        plain(src + ".bias", dst + ".bias", embd);
    };
    plain("visual.patch_embedder.patch_embedding.weight", "v.patch_embd.weight", 2*3*14*14, embd);
    plain("visual.patch_embedder.position_embedding_table.weight", "v.position_embd.weight", embd, 32*32);
    norm("visual.ln_pre", "v.pre_ln");
    norm("visual.ln_post", "v.post_ln");
    for (int i = 0; i < layers; ++i) {
        const std::string src = "visual.layers." + std::to_string(i) + ".";
        const std::string dst = "v.blk." + std::to_string(i) + ".";
        auto linear = [&](const char * from, const char * to, int cols, int rows, bool permute = false) {
            matrix(src + from, dst + to, cols, rows, permute);
            plain(src + from + ".bias", dst + to + ".bias", rows, 1, permute);
        };
        norm(src + "norm1", dst + "ln1");
        norm(src + "norm2", dst + "ln2");
        linear("attn.q_proj", "attn_q", embd, embd, true);
        linear("attn.k_proj", "attn_k", embd, embd, true);
        linear("attn.v_proj", "attn_v", embd, embd);
        linear("attn.proj", "attn_out", embd, embd);
        linear("mlp.fc1", "ffn_up", embd, ff);
        linear("mlp.fc2", "ffn_down", ff, embd);
    }
    matrix("visual.adapter.fc1", "mm.0", 4*embd, adapter);
    matrix("visual.adapter.fc2", "mm.1", adapter, adapter);
    matrix("visual.head.projection", "mm.2", adapter, out);
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it.key().compare(0, 7, "visual.") == 0 && !seen.count(it.key())) {
            throw std::runtime_error("XEIRON: unread vision tensor " + it.key());
        }
    }
}

std::unique_ptr<llama_xeiron> llama_xeiron_open(const char * path, FILE * file) {
    auto xe = std::make_unique<llama_xeiron>();
    bool draft = false;
    bool vision = false;
    std::string open_path;
    if (path && *path) {
        open_path = path;
        if (open_path.size() >= 7 && open_path.compare(open_path.size() - 7, 7, "#dflash") == 0) {
            draft = true;
            open_path.resize(open_path.size() - 7);
        } else if (open_path.size() >= 7 && open_path.compare(open_path.size() - 7, 7, "#vision") == 0) {
            vision = true;
            open_path.resize(open_path.size() - 7);
        }
    }
    if (file) {
        xe->file.reset(file, [](FILE *) {});
    } else if (path && *path) {
        file = ggml_fopen(open_path.c_str(), "rb");
        if (file) {
            xe->file.reset(file, fclose);
        }
    }
    if (!file || ftell(file) != 0) {
        return nullptr;
    }
    char magic[8];
    const size_t n = fread(magic, 1, sizeof(magic), file);
    rewind(file);
    if (n != 8 || memcmp(magic, "XEIRON\0\0", 8) != 0) {
        return nullptr;
    }
    uint64_t base = 0;
    const auto toc = llama_xeiron_read(file, &base);
    xe->meta.reset(gguf_init_empty());
    if (vision) {
        llama_xeiron_vision_metadata(xe->meta.get(), toc);
        read_vision(*xe, toc, base);
    } else if (draft) {
        llama_xeiron_draft_metadata(xe->meta.get(), toc);
        read_draft(*xe, toc, base);
    } else {
        llama_xeiron_metadata(xe->meta.get(), toc);
        read_tensors(*xe, toc, base);
    }
    return xe;
}

static void read_section(FILE * file, size_t offset, void * data, size_t bytes) {
#ifdef _WIN32
    const int rc = _fseeki64(file, offset, SEEK_SET);
#else
    const int rc = fseeko(file, offset, SEEK_SET);
#endif
    if (rc != 0 || fread(data, 1, bytes, file) != bytes) {
        throw std::runtime_error("XEIRON: cannot read tensor data");
    }
}

void llama_xeiron_rows(const llama_xeiron & xe, const ggml_tensor * t, size_t first, size_t count, void * dst) {
    const auto & w = xe.weights.at(t->name);
    const size_t rows = ggml_nrows(t);
    if (!count || first >= rows || count > rows - first) {
        throw std::runtime_error("XEIRON: invalid row range");
    }
    if (t->type == GGML_TYPE_F16) {
        // Each output channel stores two consecutive [3, 14, 14] temporal slices.
        const size_t width = t->ne[0], slab = t->ne[1]*t->ne[2];
        auto * out = static_cast<ggml_fp16_t *>(dst);
        std::vector<ggml_bf16_t> buf(width*slab);
        for (size_t r = first; r < first + count; ) {
            const size_t take = std::min(first + count - r, slab - r%slab);
            const size_t off = (r/slab*2*slab + r%slab)*width;
            read_section(xe.file.get(), w.offset + off*2, buf.data(), take*width*2);
            for (size_t i = 0; i < take*width; ++i) {
                *out++ = ggml_fp32_to_fp16(ggml_bf16_to_fp32(buf[i]));
            }
            r += take;
        }
        return;
    }
    if (t->type == GGML_TYPE_F32) {
        float * out = static_cast<float *>(dst);
        if (!w.offset) {
            std::fill_n(out, count*size_t(t->ne[0]), w.bias);
        } else {
            std::vector<ggml_bf16_t> norm(t->ne[0]);
            for (size_t r = 0; r < count; ++r) {
                const size_t row = first + r;
                read_section(xe.file.get(), w.offset + row*size_t(t->ne[0])*sizeof(ggml_bf16_t), norm.data(), norm.size()*sizeof(norm[0]));
                for (size_t i = 0; i < norm.size(); ++i) {
                    const size_t hd = w.head_dim;
                    const size_t j = hd ? i/hd*hd + (i % hd)/2 + (i % 2)*(hd/2) : i;
                    out[r*size_t(t->ne[0]) + i] = ggml_bf16_to_fp32(norm[j]) + w.bias;
                }
            }
        }
        return;
    }
    const auto lut = t->type == GGML_TYPE_XE_T4C ? GGML_TYPE_XE_T4 : t->type;
    if (lut <= GGML_TYPE_XE_T4) {
        const auto & table = xe.tables.at(lut);
        if (!ggml_xeiron_register(lut, table.data.data(), table.data.size(), table.scale)) {
            throw std::runtime_error("XEIRON: conflicting trellis table for " + std::string(ggml_type_name(t->type)));
        }
    }

    // Read whole heads so the two halves of Q/K can be interleaved without random I/O.
    const size_t hd = w.head_dim ? w.head_dim : 1;
    const size_t lo = first/hd*hd;
    const size_t hi = (first + count + hd - 1)/hd*hd;
    const size_t nb = t->ne[0]/256;
    const size_t stride = ggml_type_size(t->type);
    const size_t packed = 32*w.bits;
    const size_t n = (hi - lo)*nb;
    std::vector<uint8_t> buf(n*stride);
    size_t off = w.offset;
    auto section = [&](size_t bytes, size_t start) {
        read_section(xe.file.get(), off + lo*nb*bytes, buf.data() + n*start, n*bytes);
        off += rows*nb*bytes;
    };
    section(packed, 0);
    section(4, packed);
    if (w.center) {
        section(2, packed + 4);
    }
    section(2, stride - 2);

    uint8_t * out = static_cast<uint8_t *>(dst);
    for (size_t r = first; r < first + count; ++r) {
        const size_t row = w.head_dim ? r/hd*hd + (r % hd)/2 + (r % 2)*(hd/2) : r;
        for (size_t b = 0; b < nb; ++b, out += stride) {
            const size_t i = (row - lo)*nb + b;
            memcpy(out, buf.data() + i*packed, packed);
            memcpy(out + packed, buf.data() + n*packed + 4*i, 4);
            if (w.center) {
                memcpy(out + packed + 4, buf.data() + n*(packed + 4) + 2*i, 2);
            }
            memcpy(out + stride - 2, buf.data() + n*(stride - 2) + 2*i, 2);
        }
    }
}

void llama_xeiron_load(const llama_xeiron & xe, ggml_tensor * t, bool check) {
    const size_t rows = ggml_nrows(t);
    const size_t chunk = std::min(rows, std::max<size_t>(1, (8*1024*1024)/t->nb[1]));
    const bool host = ggml_backend_buffer_is_host(t->buffer);
    std::vector<uint8_t> scratch(host ? 0 : chunk*t->nb[1]);
    for (size_t first = 0; first < rows; first += chunk) {
        const size_t count = std::min(chunk, rows - first);
        const size_t offset = first*t->nb[1];
        const size_t bytes = count*t->nb[1];
        void * dst = host ? static_cast<uint8_t *>(t->data) + offset : scratch.data();
        llama_xeiron_rows(xe, t, first, count, dst);
        if (check && !ggml_validate_row_data(t->type, dst, bytes)) {
            throw std::runtime_error("XEIRON: invalid data in " + std::string(t->name));
        }
        if (!host) {
            ggml_backend_tensor_set(t, dst, offset, bytes);
        }
    }
}
