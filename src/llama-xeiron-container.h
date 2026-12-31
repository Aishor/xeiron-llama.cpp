#pragma once

#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <cstdio>

// Entry offsets are relative to the payload. Leave the file at the start of the payload.
nlohmann::json llama_xeiron_read(FILE * file, uint64_t * data_offset = nullptr);
