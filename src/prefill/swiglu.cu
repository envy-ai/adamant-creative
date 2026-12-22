#include "basalt/prefill/swiglu.hpp"
#include <cuda_runtime.h>

namespace basalt::prefill {
namespace {
// h[r][k] = silu(min(gate, limit)) * clamp(up, -limit, limit); gate = gu[r][k], up = gu[r][n_ff + k]
__global__ void k_swiglu_split(const float* gu, float* h, int64_t n, int n_ff, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / n_ff;
    const int k = (int) (i - r * n_ff);
    const float g = fminf(gu[r * 2 * n_ff + k], limit);
    const float u = fminf(fmaxf(gu[r * 2 * n_ff + n_ff + k], -limit), limit);
    h[i] = g / (1.f + __expf(-g)) * u;
}
}  // namespace

void swiglu_split_clamped(const float* gu, float* h, int64_t rows, int n_ff, float limit, void* stream) {
    const int64_t n = rows * n_ff;
    if (n <= 0) return;
    k_swiglu_split<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(gu, h, n, n_ff, limit);
}

}  // namespace basalt::prefill
