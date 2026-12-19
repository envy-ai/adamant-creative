// Router: adapted from the gating and top-k selection of build_moe_ffn in llama.cpp (src/llama-graph.cpp): sqrt-softplus or
// sigmoid scores, a bias for the choice, the unbiased scores of the chosen normalised.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <algorithm>

namespace basalt::kernels {
namespace {
constexpr int kMaxExpert = 512;
// Shared memory of one token's selection.
struct SelectScratch {
    float wmax[kMaxExpert / 32];   // each warp's largest biased score
    float lb[kMaxExpert];          // the candidates' biased scores and experts, in no particular order
    int le[kMaxExpert];
    float thr;
    int n;
    float sel[16];
};

// Stage: one token, one thread per expert. An expert's rank counts the experts ahead of it (higher biased score, or
// equal and a lower index); ranks below k are the selection, in rank order. The k-th largest warp maximum bounds the
// k-th score from below (k distinct experts reach it), so only experts at or above it can rank below k, and they are
// ranked among themselves.
__device__ void router_select_token(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                    int k, float scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                                    SelectScratch& sh) {
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5, nw = n_expert >> 5;
    float s = 1.f / (1.f + expf(-logits[e]));
    float b = bias ? s + bias[e] : s;
    if (isnan(b)) { b = -INFINITY; s = 0.f; }
    float m = b;
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sh.wmax[warp] = m;
    if (e == 0) sh.n = 0;
    __syncthreads();
    if (warp == 0) {
        if (nw < k) {
            if (lane == 0) sh.thr = -INFINITY;
        } else if (lane < nw) {
            const float v = sh.wmax[lane];
            int r = 0;
            for (int j = 0; j < nw; ++j) r += (sh.wmax[j] > v) | ((sh.wmax[j] == v) & (j < lane));
            if (r == k - 1) sh.thr = v;
        }
    }
    __syncthreads();
    const bool cand = nw < k || b >= sh.thr;
    if (nw < k) {
        sh.lb[e] = b;
        sh.le[e] = e;
        if (e == 0) sh.n = n_expert;
    } else if (cand) {
        const int i = atomicAdd(&sh.n, 1);
        sh.lb[i] = b;
        sh.le[i] = e;
    }
    __syncthreads();
    if (cand) {
        int rank = 0;
        for (int j = 0; j < sh.n; ++j) rank += (sh.lb[j] > b) | ((sh.lb[j] == b) & (sh.le[j] < e));
        if (rank < k) {
            sh.sel[rank] = s;
            ids[rank] = e;
        }
    }
    __syncthreads();
    if (e == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += sh.sel[r];
        if (isfinite(sum)) {
            const float denom = sum + 1e-20f;
            for (int r = 0; r < k; ++r) weights[r] = sh.sel[r] / denom * scale;
        } else {
            int n_inf = 0;
            for (int r = 0; r < k; ++r) n_inf += isinf(sh.sel[r]);
            if (n_inf > 0) {
                const float w_inf = scale / (float) n_inf;
                for (int r = 0; r < k; ++r) weights[r] = isinf(sh.sel[r]) ? w_inf : 0.f;
            } else {
                double dsum = 0.0;
                for (int r = 0; r < k; ++r) dsum += (double) sh.sel[r];
                const double denom = dsum + 1e-20;
                for (int r = 0; r < k; ++r) weights[r] = (float) ((double) sh.sel[r] / denom) * scale;
            }
        }
    }
}

__global__ void router_select_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int n_expert,
                                     int k, float scale, int32_t* __restrict__ ids, float* __restrict__ weights) {
    __shared__ SelectScratch sh;
    const int t = blockIdx.x;
    router_select_token(logits + (size_t) t * n_expert, bias, n_expert, k, scale, ids + (size_t) t * k,
                                weights + (size_t) t * k, sh);
}


} // namespace

void router_select(const float* logits, const float* bias, int rows, int experts, int k, float scale,
                   int32_t* ids, float* weights, void* stream) {
    if (experts <= 0 || experts % 32 || experts > kMaxExpert || k < 1 || k > 16 || k > experts)
        throw std::invalid_argument("router: unsupported geometry");
    router_select_kernel<<<rows, experts, 0, static_cast<cudaStream_t>(stream)>>>(logits, bias, experts, k, scale, ids, weights);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("router selection failed");
}

void router_bf16(const float* x, const uint16_t* gate, const float* bias, int rows, int experts, int width,
                 int k, float scale, float* logits, int32_t* ids, float* weights, void* stream) {
    if (experts <= 0 || experts % 32 || experts > kMaxExpert || k < 1 || k > 16 || k > experts)
        throw std::invalid_argument("router: unsupported geometry");
    for (int row = 0; row < rows; row += 8) {
        bf16_gemv_fp32_mmvf_multi(x + (size_t) row * width, width, gate,
                                 logits + (size_t) row * experts, experts, width, experts,
                                 std::min(8, rows - row), stream);
    }
    router_select(logits, bias, rows, experts, k, scale, ids, weights, stream);
}

} // namespace basalt::kernels
