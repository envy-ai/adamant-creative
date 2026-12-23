#pragma once

#include "basalt/models/qwen4exp/kernels/kv_noise.hpp"
#include <cuda_runtime.h>

namespace basalt::kernels {

// Match IEEE reductions even in kernels built with fast math.
__device__ __forceinline__ float kv_q8_add_rn(float a, float b) {
    float result;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(b));
    return result;
}

// Publish the optional sum next to the maximum before the existing block barrier.
__device__ __forceinline__ void kv_q8_warp_abs_sum(float a, float* warp_sums, int d, KvNoise noise) {
    if (noise.peak != 0) {
        for (int o = 16; o > 0; o >>= 1) a = kv_q8_add_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
        if ((d & 31) == 0) warp_sums[d >> 5] = a;
    }
}

// Counter-based noise follows the logical cell across page moves, prompt splits and graph replays.
__device__ __forceinline__ int kv_q8_round(float units, float sf, const float* group_sums,
                                           KvNoise noise, uint32_t pos, int head, bool value, int d) {
    if (noise.peak != 0) {
        const float sum_abs = kv_q8_add_rn(group_sums[0], group_sums[1]);
        float mean_abs, peak_abs, peak_units;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(mean_abs) : "f"(sum_abs), "f"(1.0f / 64.0f));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(peak_abs) : "f"(noise.peak), "f"(mean_abs));
        asm("div.rn.f32 %0, %1, %2;" : "=f"(peak_units) : "f"(peak_abs), "f"(sf));
        uint32_t x = (pos * 0x85ebca6bu) ^ noise.key;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x += (head * 512u + uint32_t(value) * 256u + d) * 0x9e3779b9u;
        x = (x ^ (x >> 16)) * 0x21f0aaadu;
        x = (x ^ (x >> 15)) * 0x735a2d97u;
        x ^= x >> 15;
        const float u = (float(int(x >> 9) * 2 + 1 - 8388608)) * 0x1p-23f;
        asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(units) : "f"(u), "f"(peak_units), "f"(units));
    }
    const int q = __float2int_rn(units);
    return q < -127 ? -127 : (q > 127 ? 127 : q);
}

}  // namespace basalt::kernels
