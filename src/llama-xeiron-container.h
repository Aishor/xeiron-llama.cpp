// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Axel Rocholl Gullón
//
// Part of XEIRON. Free software under GNU GPL v3, with no warranty (see LICENSE-XEIRON).
// Commercial license: xeiron.forge@gmail.com

#pragma once

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <cstdio>

// Entry offsets are relative to the payload. Leave the file at the start of the payload.
nlohmann::json llama_xeiron_read(FILE * file, uint64_t * data_offset = nullptr);
