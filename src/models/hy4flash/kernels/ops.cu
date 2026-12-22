// src/models/hy4flash/kernels/ops.cu - the sigmoid gate, small products, the stream fill and the Engram apply of
// Hy4-flash.
#include "basalt/models/hy4flash/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::models::hy4flash {
namespace {
__global__ void prefetch_lines(const uint8_t* weights,size_t bytes) {
    for (size_t at=128*(blockIdx.x*blockDim.x+threadIdx.x);at<bytes;at+=128*blockDim.x*gridDim.x)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(weights+at) : "memory");
}
}

void prefetch_q(const void* weights,size_t bytes,void* stream) {
    prefetch_lines<<<32,128,0,(cudaStream_t)stream>>>((const uint8_t*)weights,bytes);
}

namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Block sum in a fixed order; every thread gets the result.
template <int N>
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < N / 32; ++i) r += red[i];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float sigmoidf(float v) { return 1.f / (1.f + expf(-v)); }

__global__ void mul_sigmoid_kernel(const float* __restrict__ g, float* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigmoidf(g[i]);
}

__global__ void rows_gemv_kernel(const float* __restrict__ x, const float* __restrict__ gate, int n_expert, int n_embd,
                                 float scale, float* __restrict__ logits) {
    const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (e >= n_expert) return;
    const float4* w = reinterpret_cast<const float4*>(gate + (size_t) e * n_embd);
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * n_embd);
    float acc = 0.f;
    for (int i = lane; i < n_embd / 4; i += 32) {
        const float4 a = xv[i], b = w[i];
        acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc); acc = fmaf(a.z, b.z, acc); acc = fmaf(a.w, b.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[(size_t) t * n_expert + e] = acc * scale;
}

__global__ void wsum_tokens_kernel(const float* __restrict__ rows, const int32_t* __restrict__ map, const float* __restrict__ w, int K, int n,
                                   float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += w[t * K + k] * rows[(size_t) map[t * K + k] * n + i];
    out[(size_t) t * n + i] = acc;
}

__global__ void fill_kernel(const float* __restrict__ e, int n, float* __restrict__ x) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    const float v = e[(size_t) t * n + i];
    for (int s = 0; s < 4; ++s) x[((size_t) t * 4 + s) * n + i] = v;
}

__device__ __forceinline__ float e4m3_code_to_f32(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return __int_as_float(0x7fc00000);
    const float v = e ? ldexpf(1.f + (float) m * 0.125f, e - 7) : ldexpf((float) m, -9);
    return (b & 0x80) ? -v : v;
}

constexpr int kEngramNormWarps = 4;
constexpr int kEngramNormMaxW = 128;

// One warp per (token, col) row of W <= 128 F8_E4M3 codes: coalesced byte loads and float stores, exact sequential
// sum-of-squares on lane 0 (bit-for-bit identical to the host loop).
__global__ void __launch_bounds__(kEngramNormWarps * 32)
engram_norm_e4m3_kernel(const uint8_t* __restrict__ raw, const float* __restrict__ norm_w,
                        const float* __restrict__ valid_rows, int n_tok, int n_cols, int W, float* __restrict__ out) {
    __shared__ float lut[256];
    __shared__ float sbuf[kEngramNormWarps][kEngramNormMaxW];
    for (int i = threadIdx.x; i < 256; i += kEngramNormWarps * 32) lut[i] = e4m3_code_to_f32((uint8_t) i);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pair = (int) blockIdx.x * kEngramNormWarps + warp;
    if (pair >= n_tok * n_cols) return;
    const int t = pair / n_cols, c = pair - t * n_cols;
    const uint8_t* src = raw + (size_t) pair * W;
    for (int d = lane; d < W; d += 32) sbuf[warp][d] = lut[src[d]];
    __syncwarp();
    float r = 0.f;
    if (lane == 0) {
        float ss = 0.f;
        for (int d = 0; d < W; ++d) {
            const float v = sbuf[warp][d];
            ss = __fadd_rn(ss, __fmul_rn(v, v));
        }
        r = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, (float) W), 1.1920929e-07f)));
    }
    r = __shfl_sync(0xffffffffu, r, 0);
    const float valid = valid_rows[t];
    const float* nr = norm_w + (size_t) c * W;
    float* dst = out + (size_t) pair * W;
    for (int d = lane; d < W; d += 32) dst[d] = __fmul_rn(__fmul_rn(__fmul_rn(sbuf[warp][d], r), nr[d]), valid);
}

constexpr int kEngramThreads = 256;

// A block per stream.
__global__ void engram_kernel(const float* __restrict__ kv, const float* __restrict__ kv_b, const float* __restrict__ gate_w,
                              const float* __restrict__ pre_gamma, const float* __restrict__ hc_scale,
                              const float* __restrict__ valid_rows, EngramArgs a, float* __restrict__ x) {
    __shared__ float red[kEngramThreads / 32];
    const int i = blockIdx.x, t = blockIdx.y, n = a.n_embd;
    const float valid = valid_rows[t];
    float* xi = x + ((size_t) t * 4 + i) * n;
    const float* kvt = kv + (size_t) t * 5 * n;
    const float* key = kvt + (size_t) i * n;
    const float* kb = kv_b + (size_t) i * n;
    const float* val = kvt + (size_t) 4 * n;
    const float* vb = kv_b + (size_t) 4 * n;
    float ssx = 0.f, ssk = 0.f, ssv = 0.f;
    for (int j = threadIdx.x; j < n; j += kEngramThreads) {
        const float k = key[j] + kb[j], v = val[j] + vb[j];
        ssx = fmaf(xi[j], xi[j], ssx);
        ssk = fmaf(k, k, ssk);
        ssv = fmaf(v, v, ssv);
    }
    ssx = block_sum<kEngramThreads>(ssx, red);
    ssk = block_sum<kEngramThreads>(ssk, red);
    ssv = block_sum<kEngramThreads>(ssv, red);
    const float rx = rsqrtf(ssx / (float) n + a.eps), rk = rsqrtf(ssk / (float) n + a.eps), rv = rsqrtf(ssv / (float) n + a.eps);
    float dot = 0.f;
    for (int j = threadIdx.x; j < n; j += kEngramThreads)
        dot = fmaf((xi[j] * rx) * ((key[j] + kb[j]) * rk), gate_w[(size_t) i * n + j], dot);
    dot = block_sum<kEngramThreads>(dot, red) * rsqrtf((float) n);
    const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float gate = sigmoidf(dot < 0.f ? -mag : mag);
    for (int j = threadIdx.x; j < n; j += kEngramThreads) {
        const float signal = ((val[j] + vb[j]) * rv) * pre_gamma[j];
        xi[j] += signal * (gate + hc_scale[(size_t) i * n + j]) * valid;
    }
}

}  // namespace

void mul_sigmoid(const float* g, float* x, int n, void* stream) {
    if (n <= 0) return;
    mul_sigmoid_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(g, x, n);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void f32_gemm_rows(const float* x, const float* w, int rows, int cols, float scale, int n_tok, float* y, void* stream) {
    if (cols % 4) throw std::invalid_argument("f32_gemm_rows: cols");
    if (rows <= 0 || n_tok <= 0) return;
    rows_gemv_kernel<<<dim3((rows + 7) / 8, n_tok), 256, 0, (cudaStream_t) stream>>>(x, w, rows, cols, scale, y);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void weighted_sum_tokens(const float* rows, const int32_t* map, const float* w, int n_tok, int K, int n, float* out, void* stream) {
    if (n_tok <= 0 || n <= 0) return;
    wsum_tokens_kernel<<<dim3((n + 255) / 256, n_tok), 256, 0, (cudaStream_t) stream>>>(rows, map, w, K, n, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void fill_streams(const float* e, int n, int n_tok, float* x, void* stream) {
    if (n_tok <= 0 || n <= 0) return;
    fill_kernel<<<dim3((n + 255) / 256, n_tok), 256, 0, (cudaStream_t) stream>>>(e, n, x);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void engram_norm_e4m3(const uint8_t* raw, const float* norm_w, const float* valid, int n_tok, int n_cols, int W,
                      float* out, void* stream) {
    if (W < 1 || W > kEngramNormMaxW) throw std::invalid_argument("engram_norm_e4m3: W");
    const int pairs = n_tok * n_cols;
    if (pairs <= 0) return;
    const int blocks = (pairs + kEngramNormWarps - 1) / kEngramNormWarps;
    engram_norm_e4m3_kernel<<<blocks, kEngramNormWarps * 32, 0, (cudaStream_t) stream>>>(raw, norm_w, valid, n_tok, n_cols, W, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

void engram_apply(const float* kv, const float* kv_b, const float* gate_w, const float* pre_gamma, const float* hc_scale,
                  const float* valid, int n_tok, const EngramArgs& a, float* x, void* stream) {
    if (n_tok <= 0) return;
    engram_kernel<<<dim3(4, n_tok), kEngramThreads, 0, (cudaStream_t) stream>>>(kv, kv_b, gate_w, pre_gamma, hc_scale, valid, a, x);
    if (!stream) cudaStreamSynchronize(nullptr);
}


// Project each stream onto the complement of both directions in sequence.
__global__ void project_directions_kernel(float* x,const float* directions,int width) {
    const int stream=blockIdx.x%4;
    float* row=x+(size_t)blockIdx.x*width;
    __shared__ float reduction[8];
    for (int k=0;k<2;++k) {
        const float* d=directions+(size_t)(stream*2+k)*width;
        float dot=0.f;
        for (int i=threadIdx.x;i<width;i+=blockDim.x) dot=fmaf(row[i],d[i],dot);
        dot=block_sum<256>(dot,reduction);
        for (int i=threadIdx.x;i<width;i+=blockDim.x) row[i]-=dot*d[i];
        __syncthreads();
    }
}
void remove_directions(float* x,const float* dirs,int rows,int width,void* stream) {
    project_directions_kernel<<<rows*4,256,0,(cudaStream_t)stream>>>(x,dirs,width);
    if (!stream) cudaStreamSynchronize(nullptr);
}
}  // namespace basalt::models::hy4flash
