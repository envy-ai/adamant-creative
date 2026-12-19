#pragma once
#include <cstdint>

namespace basalt::kernels {

// Each pair is one routed expert and one token. Blobs contain MXFP4 up then down rows.
// The products use Q8_1 activations and the intermediate is the model's capped squared ReLU.
void mxfp4_experts(const uint8_t* const* blobs, const void* input, int pairs, int top_k, int width, int hidden,
                   float clamp, float* intermediate, void* quantized, float* out, void* stream);

} // namespace basalt::kernels
