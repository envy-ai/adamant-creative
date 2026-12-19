#pragma once
#include <cstdint>
#include <array>

namespace basalt::kernels {

// Each pair is one routed expert and one token. Blobs contain MXFP4 up then down rows.
// The products use Q8_1 activations and the intermediate is the model's capped squared ReLU.
void mxfp4_experts(const uint8_t* const* blobs, const void* input, int pairs, int top_k, int width, int hidden,
                   float clamp, float* intermediate, void* quantized, float* out, void* stream);

// A warp reuses a weight row for up to four routed pairs. A negative index leaves that output unused.
struct Mxfp4Group {
    const uint8_t* blob;
    int32_t pair[4];
};

// Validated expert ids in [0,512). At most one group per pair, retaining the original output indices.
inline int group_mxfp4(const int32_t* ids, const uint8_t* const* blobs, int pairs, Mxfp4Group* groups) {
    std::array<int, 512> next{};
    int count = 0;
    for (int i = 0; i < pairs; ++i) {
        int& at = next[ids[i]];
        if (at % 4 == 0) {
            at = count * 4;
            groups[count++] = {blobs[i], {-1, -1, -1, -1}};
        }
        groups[at / 4].pair[at % 4] = i;
        ++at;
    }
    return count;
}

void mxfp4_prompt(const Mxfp4Group* groups, int count, const void* input, int pairs, int top_k, int width, int hidden,
                  float clamp, float* intermediate, void* quantized, float* out, void* stream);

} // namespace basalt::kernels
