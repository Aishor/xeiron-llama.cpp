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
        llama_xeiron_weight w;
        w.offset = base + e.at("offset").get<size_t>();
        if (e.at("quant_fmt") == "passthrough") {
            if (rows != 0 || shape != json::array({cols}) || e.at("length") != 2*cols || e.at("dtype") != "bfloat16" || e.at("is_passthrough") != true) {
                throw std::runtime_error(error);
            }
            w.bias = dst == "output_norm" ? 0.f : 1.f;
            add(name, GGML_TYPE_F32, cols, 1, w);
            return;
        }

        static const std::map<std::string, std::pair<ggml_type, int>> formats = {
            { "clifford_polar_w2a_enr8_sc_sub8",  { GGML_TYPE_XE_T2, 2 } },
            { "clifford_polar_w3a_enr12_sc_sub8", { GGML_TYPE_XE_T3, 3 } },
            { "clifford_polar_w4_enr12_sc_sub8",  { GGML_TYPE_XE_T4, 4 } },
            { "clifford_polar_w4_sub8",           { GGML_TYPE_XE_P4, 4 } },
            { "clifford_polar_w5a_sub8",          { GGML_TYPE_XE_P5, 5 } },
            { "clifford_polar_w6_sub8",           { GGML_TYPE_XE_P6, 6 } },
        };
        auto it = formats.find(e.at("quant_fmt").get<std::string>());
        if (it == formats.end()) {
            throw std::runtime_error("XEIRON: unsupported weight format for " + src);
        }
        const auto type = it->second.first;
        w.bits = it->second.second;
        w.center = type >= GGML_TYPE_XE_P4;
        w.head_dim = permute ? hd : 0;
        const size_t blocks = size_t(cols/256)*rows;
        if (!rows || cols % 256 || shape != json::array({rows, cols}) || e.at("bits") != w.bits ||
                e.at("block_size") != 256 || e.at("pad_len") != 0 || e.at("is_passthrough") != false ||
                e.at("len_packed") != blocks*32*w.bits || e.at("len_radii") != blocks*4 ||
                e.at("len_centers") != (w.center ? blocks*2 : 0) || e.at("len_gravity") != blocks*2 ||
                e.contains("disposicion") || (e.contains("act_scale_offset") && !e.at("act_scale_offset").is_null()) ||
                e.at("act_scale_len") != 0 || e.at("length") != blocks*ggml_type_size(type)) {
            throw std::runtime_error(error);
        }
        if (!w.center && !xe.tables.count(type)) {
            const auto & table = toc.at("enrejado").at(std::to_string(w.bits));
            const int l = w.bits == 2 ? 8 : 12;
            const float scale = table.at("escala");
            if (!table.at("escala").is_number() || table.at("L") != l || !(scale > 0) || !std::isfinite(scale)) {
                throw std::runtime_error("XEIRON: invalid trellis parameters for " + src);
            }
            xe.tables[type] = {decode_points(table.at("puntos_int8_base64"), size_t(2) << l), scale};
        }
        if (e.at("hadamard_group") == 64 && dst.compare(0, 4, "blk.") == 0) {
            rotated.push_back(name);
        } else if (e.at("hadamard_group") != 0) {
            throw std::runtime_error("XEIRON: unsupported Hadamard group for " + src);
        }
        add(name, type, cols, rows, w);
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
    if (!rotated.empty()) {
        auto * meta = xe.meta.get();
        std::vector<const char *> names;
        for (auto & name : rotated) {
            names.push_back(name.c_str());
        }
        gguf_set_val_u32(meta, "prism.hadamard.version", 1);
        gguf_set_val_u32(meta, "prism.hadamard.block_size", 64);
        gguf_set_val_str(meta, "prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        gguf_set_val_str(meta, "prism.hadamard.axis", "input-last-dimension");
        gguf_set_val_str(meta, "prism.hadamard.sign_mode", "identity");
        gguf_set_arr_str(meta, "prism.hadamard.weight_names", names.data(), names.size());
    }
}

std::unique_ptr<llama_xeiron> llama_xeiron_open(const char * path, FILE * file) {
    auto xe = std::make_unique<llama_xeiron>();
    if (file) {
        xe->file.reset(file, [](FILE *) {});
    } else if (path && *path) {
        file = ggml_fopen(path, "rb");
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
    llama_xeiron_metadata(xe->meta.get(), toc);
    read_tensors(*xe, toc, base);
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
    const size_t rows = t->ne[1];
    if (!count || first >= rows || count > rows - first) {
        throw std::runtime_error("XEIRON: invalid row range");
    }
    if (t->type == GGML_TYPE_F32) {
        float * out = static_cast<float *>(dst);
        if (!w.offset) {
            std::fill_n(out, t->ne[0], w.bias);
        } else {
            std::vector<ggml_bf16_t> norm(t->ne[0]);
            read_section(xe.file.get(), w.offset, norm.data(), norm.size()*sizeof(norm[0]));
            for (size_t i = 0; i < norm.size(); ++i) {
                out[i] = ggml_bf16_to_fp32(norm[i]) + w.bias;
            }
        }
        return;
    }
    if (!w.center) {
        const auto & table = xe.tables.at(t->type);
        if (!ggml_xeiron_register(t->type, table.data.data(), table.data.size(), table.scale)) {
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
    const size_t rows = t->ne[1];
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
