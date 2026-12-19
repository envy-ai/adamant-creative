#pragma once
#include <cstdint>

namespace basalt::kernels {

void router_select(const float* logits, const float* bias, int rows, int experts, int k, float scale,
                   int32_t* ids, float* weights, void* stream);

// Sigmoid scores, biased top-k selection, unbiased normalized weights. BF16 gate, FP32 activations.
void router_bf16(const float* x, const uint16_t* gate, const float* bias, int rows, int experts, int width,
                 int k, float scale, float* logits, int32_t* ids, float* weights, void* stream);

} // namespace basalt::kernels
