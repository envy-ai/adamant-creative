#include "basalt/kernels/mxfp4_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace basalt::kernels {
namespace {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};

__device__ __constant__ int8_t kValues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ float dot_row(const uint8_t* row, const Q81Block* x, int blocks) {
    const int lane = threadIdx.x & 31;
    float sum = 0.f;
    for (int b = lane; b < blocks; b += 32) {
        const uint8_t* w = row + (size_t) b * 17;
        int dot = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint8_t codes = w[i + 1];
            dot += kValues[codes & 15] * x[b].qs[i];
            dot += kValues[codes >> 4] * x[b].qs[i + 16];
        }
        const unsigned e = w[0];
        const float scale = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        sum = fmaf(scale * __half2float(__low2half(x[b].ds)), (float) dot, sum);
    }
    for (int step = 16; step > 0; step >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, step);
    return sum;
}

__global__ void expert_product(const uint8_t* const* blobs, const Q81Block* x, int width, int hidden, int top_k,
                               float clamp, bool down, float* y) {
    const int pair = blockIdx.y;
    const int in = down ? hidden : width;
    const int out = down ? width : hidden;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= out) return;
    const size_t stride = (size_t) (in / 32) * 17;
    const uint8_t* w = blobs[pair] + (down ? (size_t) hidden * (width / 32) * 17 : 0);
    const Q81Block* act = x + (size_t) (down ? pair : pair / top_k) * (in / 32);
    float value = dot_row(w + row * stride, act, in / 32);
    if (!down) {
        value = fmaxf(value, 0.f);
        if (clamp > 0.f) value = clamp * tanhf(value / clamp);
        value *= value;
    }
    if ((threadIdx.x & 31) == 0) y[(size_t) pair * out + row] = value;
}

// Four signed E2M1 nibbles as twice their values in signed bytes. Each selector's high bit is the sign.
__device__ __forceinline__ int unpack_four(unsigned codes) {
    const unsigned sel = codes & 0x7777u;
    const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    return (int) __byte_perm(pos, neg, 0x3210u | ((codes >> 1) & 0x4444u));
}

// A block has one scale followed by sixteen bytes. Aligned reads stay inside the whole, word-aligned matrix.
__device__ __forceinline__ void unpack_block(const uint8_t* codes, int (&w)[8]) {
    const unsigned offset = (uintptr_t) codes & 3;
    const auto* words = reinterpret_cast<const unsigned*>(codes - offset);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned v = offset ? __funnelshift_r(words[i], words[i + 1], offset * 8) : words[i];
        // Deinterleave the low and high nibbles once for all activation rows.
        const int a = unpack_four(v), b = unpack_four(v >> 16);
        w[i] = (int) __byte_perm(a, b, 0x6420);
        w[i + 4] = (int) __byte_perm(a, b, 0x7531);
    }
}

template <bool Down>
__global__ void grouped_product(const Mxfp4Group* groups, const Q81Block* x, int width, int hidden, int top_k,
                                float clamp, float* y) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int in = Down ? hidden : width, out = Down ? width : hidden;
    if (row >= out) return;
    const int lane = threadIdx.x & 31;
    const Mxfp4Group g = groups[blockIdx.y];
    const int blocks = in / 32;
    const uint8_t* w = g.blob + (Down ? (size_t) hidden * (width / 32) * 17 : 0) + (size_t) row * blocks * 17;
    float sums[4] = {};
    for (int b = lane; b < blocks; b += 32) {
        const uint8_t* block = w + b * 17;
        const unsigned e = block[0];
        const float scale = __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23);
        int weights[8];
        unpack_block(block + 1, weights);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pair = g.pair[j];
            if (pair < 0) continue;
            const Q81Block& act = x[(size_t) (Down ? pair : pair / top_k) * blocks + b];
            const auto* q = reinterpret_cast<const int*>(act.qs);
            int dot = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = __dp4a(weights[i], q[i], dot);
            sums[j] = fmaf(scale * __half2float(__low2half(act.ds)), (float) dot, sums[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (g.pair[j] < 0) continue;
        float v = sums[j];
        for (int step = 16; step > 0; step >>= 1) v += __shfl_xor_sync(0xffffffffu, v, step);
        if (!Down) {
            v = fmaxf(v, 0.f);
            if (clamp > 0.f) v = clamp * tanhf(v / clamp);
            v *= v;
        }
        if (lane == 0) y[(size_t) g.pair[j] * out + row] = v;
    }
}

} // namespace

void mxfp4_prompt(const Mxfp4Group* groups, int count, const void* input, int pairs, int top_k, int width, int hidden,
                  float clamp, float* intermediate, void* quantized, float* out, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    grouped_product<false><<<dim3(hidden / 4, count), 128, 0, s>>>(groups, static_cast<const Q81Block*>(input),
                                                                   width, hidden, top_k, clamp, intermediate);
    quantize_q8_1_rows(intermediate, pairs, hidden, quantized, stream);
    grouped_product<true><<<dim3(width / 4, count), 128, 0, s>>>(groups, static_cast<const Q81Block*>(quantized),
                                                                 width, hidden, top_k, clamp, out);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("MXFP4 grouped prompt product failed");
}

void mxfp4_experts(const uint8_t* const* blobs, const void* input, int pairs, int top_k, int width, int hidden,
                   float clamp, float* intermediate, void* quantized, float* out, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    expert_product<<<dim3((hidden + 3) / 4, pairs), 128, 0, s>>>(blobs, static_cast<const Q81Block*>(input), width,
                                                                hidden, top_k, clamp, false, intermediate);
    quantize_q8_1_rows(intermediate, pairs, hidden, quantized, stream);
    expert_product<<<dim3((width + 3) / 4, pairs), 128, 0, s>>>(blobs, static_cast<const Q81Block*>(quantized), width,
                                                               hidden, top_k, clamp, true, out);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("MXFP4 expert product failed");
}

} // namespace basalt::kernels
