// Hyper-connections: adapted from build_hc_mixes, build_hc_sinkhorn, build_hc_pre and build_hc_post in the llama.cpp
// support for a model with hyper-connections (src/models/ of llama.cpp).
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
#include "basalt/kernels/mhc.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void hc_pre_col(const float* __restrict__ x, const float* __restrict__ pre, int n_embd,
                                           int i, float* __restrict__ out) {
    const float4* xv = reinterpret_cast<const float4*>(x);
    const int n4 = n_embd >> 2;
    float4 acc = xv[i];
    acc.x *= pre[0]; acc.y *= pre[0]; acc.z *= pre[0]; acc.w *= pre[0];
#pragma unroll
    for (int s = 1; s < kHcMult; ++s) {
        const float4 v = xv[(size_t) s * n4 + i];
        acc.x = fmaf(v.x, pre[s], acc.x); acc.y = fmaf(v.y, pre[s], acc.y);
        acc.z = fmaf(v.z, pre[s], acc.z); acc.w = fmaf(v.w, pre[s], acc.w);
    }
    reinterpret_cast<float4*>(out)[i] = acc;
}

__global__ void hc_pre_kernel(const float* __restrict__ x, const float* __restrict__ pre, int pre_stride, int n_embd,
                              float* __restrict__ out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (n_embd >> 2)) return;
    float p[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) p[s] = pre[(size_t) t * pre_stride + s];
    hc_pre_col(x + (size_t) t * kHcMult * n_embd, p, n_embd, i, out + (size_t) t * n_embd);
}

// Stage: one float4 column of one token, all four destination streams.
__device__ __forceinline__ void hc_post_col(const float* __restrict__ f, const float* __restrict__ x,
                                            const float* __restrict__ coef, int n_embd, int i,
                                            float* __restrict__ out) {
    const int n4 = n_embd >> 2;
    const float4 fv = reinterpret_cast<const float4*>(f)[i];
    float4 xs[kHcMult];
#pragma unroll
    for (int s = 0; s < kHcMult; ++s) xs[s] = reinterpret_cast<const float4*>(x)[(size_t) s * n4 + i];
#pragma unroll
    for (int d = 0; d < kHcMult; ++d) {
        const float post = coef[4 + d];
        float4 o = make_float4(fv.x * post, fv.y * post, fv.z * post, fv.w * post);
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            const float c = coef[8 + s * 4 + d];
            o.x = fmaf(xs[s].x, c, o.x); o.y = fmaf(xs[s].y, c, o.y);
            o.z = fmaf(xs[s].z, c, o.z); o.w = fmaf(xs[s].w, c, o.w);
        }
        reinterpret_cast<float4*>(out)[(size_t) d * n4 + i] = o;
    }
}

__global__ void hc_post_kernel(const float* __restrict__ f, const float* __restrict__ x,
                               const float* __restrict__ coef, int coef_stride, int n_embd, float* __restrict__ out) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (n_embd >> 2)) return;
    hc_post_col(f + (size_t) t * n_embd, x + (size_t) t * kHcMult * n_embd, coef + (size_t) t * coef_stride, n_embd,
                i, out + (size_t) t * kHcMult * n_embd);
}

}  // namespace

void hc_pre(const float* x, const float* pre, int pre_stride, int n_tokens, int n_embd, float* out, void* stream) {
    const int n4 = n_embd / 4;
    hc_pre_kernel<<<dim3((n4 + 127) / 128, n_tokens), 128, 0, (cudaStream_t) stream>>>(x, pre, pre_stride, n_embd,
                                                                                         out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void hc_post(const float* f, const float* x, const float* coef, int coef_stride, int n_tokens, int n_embd,
             float* out, void* stream) {
    const int n4 = n_embd / 4;
    hc_post_kernel<<<dim3((n4 + 127) / 128, n_tokens), 128, 0, (cudaStream_t) stream>>>(f, x, coef, coef_stride,
                                                                                         n_embd, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::kernels
