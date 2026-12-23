#pragma once

#include <cstdint>

namespace basalt::kernels {

// Peak uniform dither as a fraction of the group's mean absolute value.
struct KvNoise {
    float peak = 0;
    uint32_t key = 0;
};

// One model per process. Launches capture the per-layer parameters by value.
inline KvNoise kv_noise_config{};
inline constexpr uint32_t kDraftKvLayer = 0xffffffffu;

inline KvNoise kv_noise_for(uint32_t layer) {
    return {kv_noise_config.peak, kv_noise_config.key + layer * 0x9e3779b9u};
}

}  // namespace basalt::kernels
