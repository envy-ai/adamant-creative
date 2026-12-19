#include "basalt/models/qwen4exp/lora.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::qfn_lora {
namespace {
// A routed entry is in grouped order until the down projection scatters it.
__global__ void project(Pair p, const float* x, const int32_t* ids, const int32_t* dst, const int32_t* tok,
                        const int32_t* start, const int32_t* groups) {
    const int t = blockIdx.y, r = blockIdx.x;
    if (start && (t < start[0] || t >= start[*groups])) return;
    const int expert = ids ? ids[dst[t]] : 0;
    x += (tok ? tok[t] : t) * p.in;
    const float* a = p.a + (expert * 8 + r) * p.in;
    float v = 0;
    for (int i = threadIdx.x; i < p.in; i += 128) v = fmaf(x[i], a[i], v);
    for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffff, v, d);
    __shared__ float partial[4];
    if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = v;
    __syncthreads();
    if (!threadIdx.x) p.tmp[8*t + r] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
}

__global__ void accumulate(Pair p, float* y, const int32_t* ids, const int32_t* dst, float* up,
                           const int32_t* start, const int32_t* groups) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (start && (t < start[0] || t >= start[*groups])) return;
    if (i >= p.out) return;
    const int expert = ids ? ids[dst[t]] : 0;
    const float* b = p.b + (expert * p.out + i) * 8;
    float v = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) v = fmaf(p.tmp[t*8+r], b[r], v);
    const int width = up ? p.out / 2 : p.out;
    float* base = up && i >= width ? up : y;
    base[(ids && !up ? dst[t] : t) * width + (i % width)] += p.scale * v;
}

__global__ void update(Pair p, __nv_bfloat16* w) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, i = blockIdx.y;
    if (j >= p.in) return;
    float v = 0;
    #pragma unroll
    for (int r = 0; r < 8; ++r) v = fmaf(p.a[r*p.in+j], p.b[i*8+r], v);
    const int k = i*p.in+j;
    w[k] = __float2bfloat16_rn(__bfloat162float(w[k]) + p.scale * v);
}
}  // namespace

void Pair::add(const float* x, float* y, int n, void* stream, const int32_t* ids,
               const int32_t* dst, const int32_t* tok, float* up,
               const int32_t* grp_start, const int32_t* n_groups) const {
    if (n <= 0) return;
    auto s = static_cast<cudaStream_t>(stream);
    project<<<dim3(8, n), 128, 0, s>>>(*this, x, ids, dst, tok, grp_start, n_groups);
    accumulate<<<dim3((out+127)/128, n), 128, 0, s>>>(*this, y, ids, dst, up, grp_start, n_groups);
}

void Pair::merge(void* bf16) const {
    update<<<dim3((in+127)/128, out), 128>>>(*this, static_cast<__nv_bfloat16*>(bf16));
}
}  // namespace basalt::qfn_lora
