#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <cstdint>
#include <map>
#include <vector>

namespace basalt::models::qwen4exp::iq3 {

// Measure only windows with CPU work. Smooth blocks of misses to limit placement churn.
struct MissCost {
    double us = 0, elapsed = 0;
    int jobs = 0;
    void observe(int count, double ms) {
        if (count <= 0 || !std::isfinite(ms) || ms <= 0) return;
        elapsed += ms * 1000;
        jobs += count;
        if (jobs < 64) return;
        const double sample = elapsed / jobs;
        us = us > 0 ? 0.75 * us + 0.25 * sample : sample;
        elapsed = 0;
        jobs = 0;
    }
};

using Pools = std::vector<std::vector<int32_t>>;
inline Pools compatible_layers(const std::vector<uint64_t>& bytes) {
    std::map<uint64_t, std::vector<int32_t>> groups;
    for (size_t l = 0; l < bytes.size(); ++l) groups[bytes[l]].push_back((int32_t) l);
    Pools pools;
    for (auto& group : groups) pools.push_back(std::move(group.second));
    return pools;
}

struct Move { float gain; int32_t layer, in, out, lout; };

// Equal byte counts keep both the device slot and the released host place interchangeable.
inline void rank_compatible(const Pools& pools, int64_t width, const std::vector<float>& usage,
                            const std::vector<int32_t>& slots, const std::vector<MissCost>& costs,
                            std::vector<Move>& swaps) {
    struct Item { float score; int32_t layer, expert; };
    const auto higher = [](const Item& a, const Item& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    };
    double sum = 0;
    int samples = 0;
    for (const auto& c : costs)
        if (c.us > 0) { sum += c.us; ++samples; }
    std::vector<Item> incoming, victims;
    swaps.clear();
    for (const auto& pool : pools) {
        incoming.clear();
        victims.clear();
        for (int32_t layer : pool) {
            const double us = costs[(size_t) layer].us;
            const float weight = us > 0 ? (float) std::clamp(us * samples / sum, 0.5, 2.0) : 1.0f;
            for (int32_t e = 0; e < width; ++e) {
                const size_t i = (size_t) layer * width + e;
                const Item item{usage[i] * weight, layer, e};
                if (slots[i] >= 0) victims.push_back(item);
                else if (usage[i] >= 2) incoming.push_back(item);
            }
        }
        const size_t n = std::min(incoming.size(), victims.size());
        if (!n) continue;
        std::partial_sort(incoming.begin(), incoming.begin() + (ptrdiff_t) n, incoming.end(), higher);
        std::partial_sort(victims.begin(), victims.begin() + (ptrdiff_t) n, victims.end(),
                          [&](const Item& a, const Item& b) { return higher(b, a); });
        for (size_t i = 0; i < n; ++i) {
            const auto& a = incoming[i];
            const auto& b = victims[i];
            if (a.score < b.score + 1.5f) break;
            swaps.push_back({a.score - b.score, a.layer, a.expert, b.expert, b.layer});
        }
    }
    std::stable_sort(swaps.begin(), swaps.end(), [](const Move& a, const Move& b) { return a.gain > b.gain; });
}

}  // namespace basalt::models::qwen4exp::iq3
