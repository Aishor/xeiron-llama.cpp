// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#include "../src/llama-xeiron.h"
#include "ggml-xeiron.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#    include <fcntl.h>
#    include <io.h>
#endif

static void dump(const llama_xeiron & xe, const char * name, const char * starts, size_t count, const char * path) {
    auto * t = ggml_get_tensor(xe.ctx.get(), name);
    if (!t || !count || count > size_t(ggml_nrows(t))) {
        throw std::runtime_error("invalid tensor or row count");
    }
    std::unique_ptr<FILE, decltype(&fclose)> output(strcmp(path, "-") ? ggml_fopen(path, "wb") : stdout, fclose);
    if (!output) {
        throw std::runtime_error("cannot open output");
    }
#ifdef _WIN32
    _setmode(_fileno(output.get()), _O_BINARY);
#endif
    std::string start;
    std::istringstream input(starts);
    const size_t chunk = std::min<size_t>(count, 512);
    std::vector<uint8_t> data(chunk*t->nb[1]);
    std::vector<float> values(chunk*t->ne[0]);
    while (std::getline(input, start, ',')) {
        const size_t first = std::stoull(start);
        for (size_t i = 0; i < count; i += chunk) {
            const size_t rows = std::min(chunk, count - i);
            const size_t n = rows*t->ne[0];
            llama_xeiron_rows(xe, t, first + i, rows, data.data());
            if (!ggml_validate_row_data(t->type, data.data(), rows*t->nb[1])) {
                throw std::runtime_error("invalid decoded blocks");
            }
            if (t->type == GGML_TYPE_F32) {
                memcpy(values.data(), data.data(), n*sizeof(float));
            } else if (t->type == GGML_TYPE_F16) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(data.data()), values.data(), n);
            } else {
                ggml_get_type_traits(t->type)->to_float(data.data(), values.data(), n);
            }
            if (fwrite(values.data(), sizeof(float), n, output.get()) != n) {
                throw std::runtime_error("cannot write rows");
            }
        }
    }
}

static void test_blocks() {
    for (int id = GGML_TYPE_XE_T2; id <= GGML_TYPE_XE_T4C; ++id) {
        const auto type = ggml_type(id);
        const size_t stride = ggml_type_size(type);
        const bool trellis = type <= GGML_TYPE_XE_T4;
        if (trellis) {
            std::vector<int8_t> table(type == GGML_TYPE_XE_T2 ? 512 : 8192);
            for (size_t j = 0; j < table.size(); ++j) {
                table[j] = int8_t(j*79 + 23);
            }
            const auto reg = [&](float scale) { return ggml_xeiron_register(type, table.data(), table.size(), scale); };
            if (!reg(0.007f) || !reg(0.007f) || reg(0.008f)) {
                throw std::runtime_error("table scale conflict check failed");
            }
            table[0] ^= 1;
            if (reg(0.007f)) {
                throw std::runtime_error("table conflict check failed");
            }
        }
        constexpr int n = 3*256;
        std::vector<uint8_t> blocks(3*stride);
        for (size_t j = 0; j < blocks.size(); ++j) {
            blocks[j] = uint8_t(137*j + 19);
        }
        for (int b = 1; b <= 3; ++b) {
            const auto gravity = ggml_fp32_to_fp16(0.03125f*b);
            const auto center = ggml_fp32_to_fp16(0.003f*b);
            memcpy(blocks.data() + b*stride - 2, &gravity, 2);
            if (!trellis) {
                memcpy(blocks.data() + b*stride - 4, &center, 2);
            }
        }
        float values[n], input[n], dot;
        ggml_get_type_traits(type)->to_float(blocks.data(), values, n);
        double expected = 0;
        for (int i = 0; i < n; ++i) {
            input[i] = std::sin(i*0.17f);
            expected += double(values[i])*input[i];
        }
        ggml_get_type_traits_cpu(type)->vec_dot(n, &dot, 0, blocks.data(), 0, input, 0, 1);
        if (!std::isfinite(dot) || std::abs(dot - expected) > 1e-5 || !ggml_validate_row_data(type, blocks.data(), blocks.size())) {
            throw std::runtime_error("invalid CPU dot product or block");
        }
        blocks.back() = 0x7c;
        if (ggml_validate_row_data(type, blocks.data(), blocks.size())) {
            throw std::runtime_error("infinite gravity was accepted");
        }
        printf("%s dot=%.9g ref=%.9g PASS\n", ggml_type_name(type), dot, expected);
    }
}


static int run(const char * path, const std::string & prompt, int steps) {
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.check_tensors = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(path, mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("model load failed");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int size = llama_vocab_n_tokens(vocab);
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_ubatch = cp.n_batch = 128;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.no_perf = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        throw std::runtime_error("context allocation failed");
    }
    std::vector<llama_token> ids(128);
    int n = llama_tokenize(vocab, prompt.c_str(), int32_t(prompt.size()), ids.data(), int32_t(ids.size()), true, true);
    if (n <= 0 || steps <= 0 || steps > 128 || size < 5) {
        throw std::runtime_error("invalid prompt, step count or vocabulary");
    }
    printf("prompt=%s ids=", prompt.c_str());
    for (int i = 0; i < n; ++i) {
        printf(" %d", ids[i]);
    }
    printf("\n");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    llama_pos pos = 0;
    std::string output;
    std::vector<llama_token> order(size);
    for (int step = 0; step < steps; ++step) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < n; ++i, ++pos) {
            const int idx = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            llama_batch_ext_set_pos(batch.get(), idx, &pos);
        }
        llama_batch_ext_set_output_logits(batch.get(), n - 1, true);
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("decode failed");
        }
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        for (int i = 0; i < size; ++i) {
            if (!logits || !std::isfinite(logits[i])) {
                throw std::runtime_error("missing or non-finite logits");
            }
            order[i] = i;
        }
        std::partial_sort(order.begin(), order.begin() + 5, order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        if (logits[order[0]] == logits[order[4]]) {
            throw std::runtime_error("degenerate top logits");
        }
        printf("step=%d top5=", step);
        for (int j = 0; j < 5; ++j) {
            printf(" %d(%.5f)", order[j], logits[order[j]]);
        }
        ids[0] = order[0];
        n = 1;
        char buf[512];
        const int len = llama_token_to_piece(vocab, ids[0], buf, sizeof(buf), 0, true);
        if (len < 0) {
            throw std::runtime_error("token piece too long");
        }
        output.append(buf, len);
        printf(" text=%s\n", output.c_str());
        fflush(stdout);
        if (llama_vocab_is_eog(vocab, ids[0])) {
            break;
        }
    }
    llama_perf_context_print(ctx.get());
    return 0;
}

int main(int argc, char ** argv) {
    try {
        if (argc == 1) {
            test_blocks();
            return 0;
        }
        if (argc < 3) {
            return 2;
        }
        if (!strcmp(argv[1], "run")) {
            return run(argv[2], argc > 3 ? argv[3] : "ab", argc > 4 ? std::stoi(argv[4]) : 2);
        }
        auto xe = llama_xeiron_open(argv[2]);
        if (!xe) {
            throw std::runtime_error("missing file or invalid XEIRON magic");
        }
        if (argc == 4 && !strcmp(argv[1], "meta")) {
            return gguf_write_to_file(xe->meta.get(), argv[3], true) ? 0 : 1;
        }
        if (argc == 7 && !strcmp(argv[1], "dump")) {
            dump(*xe, argv[3], argv[4], std::stoull(argv[5]), argv[6]);
            return 0;
        }
        return 2;
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
