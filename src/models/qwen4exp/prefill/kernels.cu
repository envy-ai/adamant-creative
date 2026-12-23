// src/models/qwen4exp/prefill/kernels.cu - see include/basalt/models/qwen4exp/prefill/kernels.hpp.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "lora.hpp"
#include "../kernels/kv_noise.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::prefill {
namespace {

// One warp per rank component, one block per token or routed row. Both
// matmuls use the packed FP32 adapter data, and their scratch is independent
// of the decode graphs' fixed-size Pair::tmp.
__global__ void lora_project_kernel(qfn_lora::Pair p, const float* x, float* scratch,
                                    const int32_t* experts, const int32_t* tokens) {
    const int64_t t = blockIdx.x;
    const int r = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int expert = experts ? experts[t] : 0;
    const float* row = x + (tokens ? (int64_t) tokens[t] : t) * p.in;
    const float* a = p.a + ((int64_t) expert * 8 + r) * p.in;
    float sum = 0;
    for (int i = lane; i < p.in; i += 32) sum = fmaf(row[i], a[i], sum);
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffff, sum, d);
    if (lane == 0) scratch[t * 8 + r] = sum;
}

__global__ void lora_accumulate_kernel(qfn_lora::Pair p, const float* scratch, float* y,
                                       const int32_t* experts, int tiles) {
    const int64_t t = blockIdx.x / tiles;
    const int i = (blockIdx.x % tiles) * blockDim.x + threadIdx.x;
    if (i >= p.out) return;
    const int expert = experts ? experts[t] : 0;
    const float* b = p.b + ((int64_t) expert * p.out + i) * 8;
    float sum = 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) sum = fmaf(scratch[t * 8 + r], b[r], sum);
    y[t * p.out + i] += p.scale * sum;
}

__global__ void lora_group_ids_kernel(const int32_t* ids, const int32_t* slot,
                                      int32_t* grouped, int64_t rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) grouped[slot[i]] = ids[i];
}

__global__ void lora_gate_attn_kernel(float* attn, const float* q_full, uint16_t* out16,
                                      int64_t values, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const int64_t t = i / width, h = (i / 256) % (width / 256), d = i % 256;
    const float v = attn[i] * (1.0f / (1.0f + expf(-q_full[t * 2 * width + h * 512 + 256 + d])));
    attn[i] = v;
    out16[i] = __half_as_ushort(__float2half_rn(v));
}

__global__ void lora_swiglu_pair_kernel(float* gate, const float* up, uint16_t* out16,
                                        int64_t values) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= values) return;
    const float a = gate[i];
    const float v = a / (1.0f + __expf(-a)) * up[i];
    gate[i] = v;
    out16[i] = __half_as_ushort(__float2half_rn(isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f)));
}

__device__ float gdn_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

// ---------------------------------------------------------------- GDN
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T, int HV) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = gdn_sigmoid(ab[t * 2 * HV + HV + h]);
}
// one thread per channel, walks the chunk; then a second kernel normalises
__global__ void gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                float* __restrict__ h, int64_t T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}
// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
__global__ void gdn_conv_tiled_kernel(const float* __restrict__ hist, const float* __restrict__ qkv,
                                      const float* __restrict__ w, float* __restrict__ h, int64_t T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float w0 = w[c * 4], w1 = w[c * 4 + 1], w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = s / (1.0f + __expf(-s));
        v0 = v1; v1 = v2; v2 = x;
    }
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int64_t T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

unsigned gdn_blocks_for(int64_t n) { return (unsigned) ((n + 255) / 256); }

}  // namespace

using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape has its own copy of this file's code below and a case in each entry point");

// the kernels, once for each shape: Flash-Next's copy is the code it always had, the others have their own widths
#define Q4_NS prefill_flash
#define Q4_SHAPE kFlash
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS prefill_moe
#define Q4_SHAPE kMoe
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS prefill_a3b
#define Q4_SHAPE kA3b
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

namespace detail {

void lora_add(const qfn_lora::Pair& p, const float* x, float* y, int64_t rows,
              float* scratch, void* stream, const int32_t* experts, const int32_t* tokens) {
    if (rows <= 0) return;
    const int tiles = (p.out + 127) / 128;
    lora_project_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(p, x, scratch, experts, tokens);
    lora_accumulate_kernel<<<(unsigned) (rows * tiles), 128, 0, (cudaStream_t) stream>>>(p, scratch, y, experts, tiles);
    prefill_flash::check("prefill LoRA");
}

void lora_group_ids(const int32_t* ids, const int32_t* slot, int32_t* grouped,
                    int64_t rows, void* stream) {
    lora_group_ids_kernel<<<gdn_blocks_for(rows), 256, 0, (cudaStream_t) stream>>>(ids, slot, grouped, rows);
    prefill_flash::check("prefill LoRA grouping");
}

void lora_gate_attn(float* attn, const float* q_full, uint16_t* out16, int64_t T,
                    int64_t width, void* stream) {
    lora_gate_attn_kernel<<<gdn_blocks_for(T * width), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T * width, width);
    prefill_flash::check("prefill LoRA attention gate");
}

void lora_swiglu_pair(float* gate, const float* up, uint16_t* out16, int64_t values,
                      void* stream) {
    lora_swiglu_pair_kernel<<<gdn_blocks_for(values), 256, 0, (cudaStream_t) stream>>>(gate, up, out16, values);
    prefill_flash::check("prefill LoRA shared swiglu");
}

}  // namespace detail

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int HV) {
    gdn_gates_kernel<<<gdn_blocks_for(T * HV), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T, HV);
    prefill_flash::check("gdn_gates");
}
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, void* stream, int C) {
    if (T <= CONV_TILE) {
        gdn_conv_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, C);
    } else {
        gdn_conv_tiled_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0,
                                (cudaStream_t) stream>>>(history, qkv, conv_w, h, T, C);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, (cudaStream_t) stream>>>(history, qkv, T, C);
    }
    prefill_flash::check("gdn_conv");
}

// the entry points, to the active shape's copy
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size, uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, void* stream, const basalt::kernels::KvHostPools* host, const basalt::kernels::KvHostPools* stage, basalt::kernels::KvNoise noise) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage, noise); break;
        case kA3bShape: prefill_a3b::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage, noise); break;
        default: prefill_flash::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage, noise);
    }
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::to_f16(x, y, n, stream); break;
        case kA3bShape: prefill_a3b::to_f16(x, y, n, stream); break;
        default: prefill_flash::to_f16(x, y, n, stream);
    }
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::round_f16(x, y, n, stream); break;
        case kA3bShape: prefill_a3b::round_f16(x, y, n, stream); break;
        default: prefill_flash::round_f16(x, y, n, stream);
    }
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::to_bf16(x, y, n, stream, ylo); break;
        case kA3bShape: prefill_a3b::to_bf16(x, y, n, stream, ylo); break;
        default: prefill_flash::to_bf16(x, y, n, stream, ylo);
    }
}
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); break;
        case kA3bShape: prefill_a3b::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo); break;
        default: prefill_flash::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo);
    }
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo); break;
        case kA3bShape: prefill_a3b::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo); break;
        default: prefill_flash::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo);
    }
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: return prefill_moe::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        case kA3bShape: return prefill_a3b::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
        default: return prefill_flash::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo); break;
        case kA3bShape: prefill_a3b::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo); break;
        default: prefill_flash::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo);
    }
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_silu(lo, lo16, T, stream, lo16_lo); break;
        case kA3bShape: prefill_a3b::gr_silu(lo, lo16, T, stream, lo16_lo); break;
        default: prefill_flash::gr_silu(lo, lo16, T, stream, lo16_lo);
    }
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        case kA3bShape: prefill_a3b::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo); break;
        default: prefill_flash::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_write(R, bo, inj, inj_ld, T, stream); break;
        case kA3bShape: prefill_a3b::gr_write(R, bo, inj, inj_ld, T, stream); break;
        default: prefill_flash::gr_write(R, bo, inj, inj_ld, T, stream);
    }
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gr_broadcast(e, R, T, stream); break;
        case kA3bShape: prefill_a3b::gr_broadcast(e, R, T, stream); break;
        default: prefill_flash::gr_broadcast(e, R, T, stream);
    }
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::route(logits, ids, weights, T, n_expert, k, stream, norm); break;
        case kA3bShape: prefill_a3b::route(logits, ids, weights, T, n_expert, k, stream, norm); break;
        default: prefill_flash::route(logits, ids, weights, T, n_expert, k, stream, norm);
    }
}
void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::route_count(ids, n, hist, n_expert, stream); break;
        case kA3bShape: prefill_a3b::route_count(ids, n, hist, n_expert, stream); break;
        default: prefill_flash::route_count(ids, n, hist, n_expert, stream);
    }
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::blob_dequant(blob, gu16, down16, stream); break;
        case kA3bShape: prefill_a3b::blob_dequant(blob, gu16, down16, stream); break;
        default: prefill_flash::blob_dequant(blob, gu16, down16, stream);
    }
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::blob_dequant_f16(blob, gu16, down16, stream); break;
        case kA3bShape: prefill_a3b::blob_dequant_f16(blob, gu16, down16, stream); break;
        default: prefill_flash::blob_dequant_f16(blob, gu16, down16, stream);
    }
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::swiglu_interleaved(gu, h16, n, stream); break;
        case kA3bShape: prefill_a3b::swiglu_interleaved(gu, h16, n, stream); break;
        default: prefill_flash::swiglu_interleaved(gu, h16, n, stream);
    }
}
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream, int64_t width) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::swiglu_pair(g, u, h16, n, stream, width); break;
        case kA3bShape: prefill_a3b::swiglu_pair(g, u, h16, n, stream, width); break;
        default: prefill_flash::swiglu_pair(g, u, h16, n, stream, width);
    }
}
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::copy_f32_wide(dst, src, n, stream); break;
        case kA3bShape: prefill_a3b::copy_f32_wide(dst, src, n, stream); break;
        default: prefill_flash::copy_f32_wide(dst, src, n, stream);
    }
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::copy_i32(dst, src, n, stream); break;
        case kA3bShape: prefill_a3b::copy_i32(dst, src, n, stream); break;
        default: prefill_flash::copy_i32(dst, src, n, stream);
    }
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gather_rows16(x16, src, dst16, n, width, stream); break;
        case kA3bShape: prefill_a3b::gather_rows16(x16, src, dst16, n, width, stream); break;
        default: prefill_flash::gather_rows16(x16, src, dst16, n, width, stream);
    }
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T, int64_t k, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        case kA3bShape: prefill_a3b::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream); break;
        default: prefill_flash::moe_combine(Dm, slot, w, shared, sg, bo, T, k, stream);
    }
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::rms_rows(x, w, rows, cols, ld, eps, stream); break;
        case kA3bShape: prefill_a3b::rms_rows(x, w, rows, cols, ld, eps, stream); break;
        default: prefill_flash::rms_rows(x, w, rows, cols, ld, eps, stream);
    }
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0, const basalt::kernels::RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::rope(x, T, heads, dim, ld, pos0, scaling, stream); break;
        case kA3bShape: prefill_a3b::rope(x, T, heads, dim, ld, pos0, scaling, stream); break;
        default: prefill_flash::rope(x, T, heads, dim, ld, pos0, scaling, stream);
    }
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::split_q(q_full, q, T, stream); break;
        case kA3bShape: prefill_a3b::split_q(q_full, q, T, stream); break;
        default: prefill_flash::split_q(q_full, q, T, stream);
    }
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    switch (shape_index()) {
        case kMoeShape: prefill_moe::gate_attn(attn, q_full, out16, T, stream); break;
        case kA3bShape: prefill_a3b::gate_attn(attn, q_full, out16, T, stream); break;
        default: prefill_flash::gate_attn(attn, q_full, out16, T, stream);
    }
}

}  // namespace basalt::prefill
