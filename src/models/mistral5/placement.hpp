#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::models::mistral5 {

// Retain most of the attainable decode cache after reserving prompt scratch.
inline bool fits_larger_chunk(uint64_t room, uint64_t regular, uint64_t larger, uint64_t slot, uint64_t cap) {
    if (!slot || !cap || larger < regular || larger > room) return false;
    const uint64_t before = std::min(cap, (room - regular) / slot);
    const uint64_t after = std::min(cap, (room - larger) / slot);
    return before && after * 8 >= before * 7;
}

struct LayerUsage {
    std::array<float, 512> heat{};
    std::array<int, 512> count{};
    bool cold = true;

    bool observe(const int32_t* ids, int pairs, int width, int used) {
        if (!ids || width <= 0 || width > (int) count.size() || used <= 0 || pairs <= 0 || pairs % used) return false;
        count.fill(0);
        for (int i = 0; i < pairs; ++i) {
            if (ids[i] < 0 || ids[i] >= width) return false;
            ++count[ids[i]];
        }
        // Bound the prompt's influence so a new continuation can change placement.
        const int rows = pairs / used;
        const float keep = std::exp2(-std::min(rows, 64) / 64.0f);
        const float scale = std::min(rows, 32) / (float) rows;
        for (int e = 0; e < width; ++e) heat[e] = heat[e] * keep + count[e] * scale;
        return true;
    }

    std::vector<int> hottest(int width) const {
        std::vector<int> order;
        for (int e = 0; e < width; ++e)
            if (count[e]) order.push_back(e);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return count[a] > count[b]; });
        return order;
    }

    struct Swap { int out = -1, in = -1; };

    // Only replace an unused slot. The incoming expert was already due a copy for this window.
    template<class Resident>
    Swap promotion(int width, Resident resident) const {
        Swap pick;
        for (int e = 0; e < width; ++e) {
            if (count[e]) {
                if (!resident(e) && (pick.in < 0 || heat[e] > heat[pick.in])) pick.in = e;
            } else if (resident(e) && (pick.out < 0 || heat[e] < heat[pick.out])) {
                pick.out = e;
            }
        }
        if (pick.in < 0 || pick.out < 0 || heat[pick.in] < heat[pick.out] + 2.0f) return {};
        return pick;
    }
};

}  // namespace basalt::models::mistral5
