// src/models/deepseek41/prefill_ffn.cu - the clamped SwiGLU between the routed experts' two MMQ products.
#include "models/deepseek41/prefill_ffn.hpp"

#include <cuda_runtime.h>

namespace basalt::models::deepseek41 {
namespace {

__global__ void k_wsum_tokens(const float* rows, const int32_t* map, const float* w, int n_rows, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t t = blockIdx.y;
    const int32_t* mt = map + t * n_rows;
    const float* wt = w + t * n_rows;
    float s = 0.f;
    for (int k = 0; k < n_rows; ++k) s += wt[k] * rows[(size_t) mt[k] * n + i];
    out[t * n + i] = s;
}

}  // namespace

void weighted_sum_tokens(const float* rows, const int32_t* map, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream) {
    if (n_tokens <= 0) return;
    k_wsum_tokens<<<dim3((n + 255) / 256, n_tokens), 256, 0, (cudaStream_t) stream>>>(rows, map, w, n_rows, n, out);
}

}  // namespace basalt::models::deepseek41
