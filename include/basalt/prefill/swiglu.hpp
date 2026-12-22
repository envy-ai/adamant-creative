#pragma once
#include <cstdint>

namespace basalt::prefill {
/// h[r][k] = silu(min(gate, limit)) * clamp(up, -limit, limit) over gu[r][2 n_ff] (gate rows, then up rows).
void swiglu_split_clamped(const float* gu, float* h, int64_t rows, int n_ff, float limit, void* stream);

}  // namespace basalt::prefill
