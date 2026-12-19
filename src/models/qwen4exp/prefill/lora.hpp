#pragma once

#include "basalt/models/qwen4exp/lora.hpp"

namespace basalt::prefill::detail {

// Rank-8 FP32 A and B products, added to an existing row-major projection.
// Routed rows select their actual model experts (not the MMQ group slots).
// `tokens`, when supplied, gathers the original token rows for gate/up.
// `scratch` holds eight floats per output row and can be reused on the stream.
void lora_add(const qfn_lora::Pair& p, const float* x, float* y, int64_t rows,
              float* scratch, void* stream, const int32_t* experts = nullptr,
              const int32_t* tokens = nullptr);
void lora_group_ids(const int32_t* ids, const int32_t* slot, int32_t* grouped,
                    int64_t rows, void* stream);

// Keep the full-precision activation for the next projection's LoRA branch,
// while producing the FP16 image for the existing base-weight GEMM.
void lora_gate_attn(float* attn, const float* q_full, uint16_t* out16, int64_t T,
                    int64_t width, void* stream);
void lora_swiglu_pair(float* gate, const float* up, uint16_t* out16, int64_t values,
                      void* stream);

}  // namespace basalt::prefill::detail
