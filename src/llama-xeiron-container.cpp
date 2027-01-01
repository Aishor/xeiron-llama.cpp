// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#include "llama-xeiron-container.h"

#include <hash/hash.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#    define xeiron_fseek _fseeki64
#    define xeiron_ftell _ftelli64
#else
#    define xeiron_fseek fseeko
#    define xeiron_ftell ftello
#endif

namespace {

using json = nlohmann::json;

constexpr uint64_t alignment = 4096;
constexpr uint64_t max_toc_size = 128 * 1024 * 1024;

uint64_t read_le(const uint8_t * bytes, size_t count) {
    uint64_t result = 0;
    for (size_t i = 0; i < count; ++i) {
        result |= uint64_t(bytes[i]) << (8*i);
    }
    return result;
}

uint64_t unsigned_field(const json & object, const char * key) {
    const auto & value = object.at(key);
    if (!value.is_number_unsigned()) {
        throw std::runtime_error(std::string("XEIRON: expected an unsigned integer for ") + key);
    }
    return value.get<uint64_t>();
}

json parse_toc(const std::string & raw) {
    if (raw.find('\0') != std::string::npos) {
        throw std::runtime_error("XEIRON: unexpected NUL byte in TOC");
    }

    // The JSON parser keeps only the last value for duplicate keys. Count keys before insertion.
    std::vector<size_t> key_counts;
    size_t events = 0;
    return json::parse(raw, [&](int depth, json::parse_event_t event, json & value) {
        if (depth > 64 || ++events > 1000000) {
            throw std::runtime_error("XEIRON: TOC exceeds JSON complexity limit");
        }
        if (event == json::parse_event_t::object_start) {
            key_counts.push_back(0);
        } else if (event == json::parse_event_t::key) {
            ++key_counts.back();
        } else if (event == json::parse_event_t::object_end) {
            if (value.size() != key_counts.back()) {
                throw std::runtime_error("XEIRON: duplicate key in TOC");
            }
            key_counts.pop_back();
        }
        return true;
    });
}

void check_toc(const json & toc, const std::string & version, uint64_t payload_size) {
    const auto & format = toc.at("formato");
    if (format.at("nombre") != "XEIRON" || format.at("version") != version) {
        throw std::runtime_error("XEIRON: TOC format does not match the header");
    }
    const auto & features = format.at("required_features");
    if (!features.is_array()) {
        throw std::runtime_error("XEIRON: expected an array of required_features");
    }
    for (const auto & item : features) {
        const auto & feature = item.get_ref<const std::string &>();
        if (feature != "anillos" && feature != "asimetrico" && feature != "clifford_polar" &&
            feature != "enrejado" && feature != "hadamard" && feature != "sin_centro") {
            throw std::runtime_error("XEIRON: unsupported required feature: " + feature.substr(0, 128));
        }
    }

    const auto & integrity = toc.at("integridad");
    if (unsigned_field(integrity, "payload_bytes") != payload_size) {
        throw std::runtime_error("XEIRON: payload size does not match the file size");
    }
    const auto & hash = integrity.at("payload_sha256").get_ref<const std::string &>();
    if (integrity.at("algoritmo") != "sha256" || hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos) {
        throw std::runtime_error("XEIRON: invalid payload digest metadata");
    }

    const auto & entries = toc.at("entries");
    if (!entries.is_object() || entries.empty()) {
        throw std::runtime_error("XEIRON: expected a nonempty tensor directory");
    }
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(entries.size());
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it.key().empty() || it.key().find('\0') != std::string::npos) {
            throw std::runtime_error("XEIRON: invalid tensor name");
        }
        const uint64_t offset = unsigned_field(*it, "offset");
        const uint64_t length = unsigned_field(*it, "length");
        if (offset % alignment != 0 || !length || offset > payload_size || length > payload_size - offset) {
            throw std::runtime_error("XEIRON: misaligned or out-of-range tensor: " + it.key().substr(0, 128));
        }
        ranges.emplace_back(offset, offset + length);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].first < ranges[i - 1].second) {
            throw std::runtime_error("XEIRON: overlapping tensor ranges");
        }
    }
}

} // namespace

nlohmann::json llama_xeiron_read(FILE * file, uint64_t * data_offset) {
    if (!file || xeiron_fseek(file, 0, SEEK_END) != 0) {
        throw std::runtime_error("XEIRON: cannot seek to end of file");
    }
    const auto end = xeiron_ftell(file);
    if (end < 0 || xeiron_fseek(file, 0, SEEK_SET) != 0) {
        throw std::runtime_error("XEIRON: cannot determine file size");
    }
    const uint64_t file_size = uint64_t(end);
    uint8_t header[256];
    if (fread(header, 1, sizeof(header), file) != sizeof(header)) {
        throw std::runtime_error("XEIRON: truncated header");
    }
    if (std::memcmp(header, "XEIRON\0\0", 8) != 0) {
        throw std::runtime_error("XEIRON: invalid magic");
    }
    const auto major = read_le(header + 8, 2);
    const auto minor = read_le(header + 10, 2);
    const auto patch = read_le(header + 12, 2);
    const std::string version = std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
    if (major != 1) {
        throw std::runtime_error("XEIRON: unsupported format version " + version);
    }
    if (header[14] || header[15] || std::any_of(header + 192, header + 256, [](uint8_t v) { return v != 0; })) {
        throw std::runtime_error("XEIRON: nonzero reserved header bytes");
    }

    const uint64_t toc_size = read_le(header + 16, 8);
    const uint64_t payload = read_le(header + 24, 8);
    if (!toc_size || toc_size > max_toc_size || toc_size > file_size - sizeof(header)) {
        throw std::runtime_error("XEIRON: invalid or truncated TOC (limit 128 MiB)");
    }
    if (payload % alignment != 0 || payload < sizeof(header) + toc_size || payload > file_size) {
        throw std::runtime_error("XEIRON: invalid payload offset");
    }

    std::string raw(size_t(toc_size), '\0');
    if (fread(raw.data(), 1, raw.size(), file) != raw.size()) {
        throw std::runtime_error("XEIRON: cannot read TOC");
    }
    const auto digest = hash_sha256_hex(raw.data(), raw.size());
    if (std::memcmp(digest.data(), header + 32, digest.size()) != 0) {
        throw std::runtime_error("XEIRON: TOC SHA-256 mismatch");
    }
    json toc;
    try {
        toc = parse_toc(raw);
        check_toc(toc, version, file_size - payload);
    } catch (const json::exception & e) {
        throw std::runtime_error("XEIRON: invalid TOC: " + std::string(e.what()).substr(0, 256));
    }
    if (xeiron_fseek(file, int64_t(payload), SEEK_SET) != 0) {
        throw std::runtime_error("XEIRON: cannot seek to payload");
    }
    if (data_offset) {
        *data_offset = payload;
    }
    return toc;
}
