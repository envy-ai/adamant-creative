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

} // namespace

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
