#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::qfn_lora {

struct QuantLoraStats {
    double requested_sq = 0;
    double applied_sq = 0;
    double residual_sq = 0;
};

// Native gguf block formats supported by the in-memory merge.
bool quant_lora_supported(uint32_t type);

// Merge one contiguous native row. cols must be a multiple of the type's ggml
// block size and delta must contain cols finite, already-scaled update values.
// Rows can be merged independently on different worker threads. If stats is
// supplied, it must be private to this worker and accumulates squared L2 norms.
// Each candidate is compared against the original bytes using reconstruction
// error; blocks with a zero update are left byte-for-byte intact.
void merge_quant_lora_row(uint32_t type, void* row, size_t cols, const float* delta,
                          QuantLoraStats* stats = nullptr);

} // namespace basalt::qfn_lora
