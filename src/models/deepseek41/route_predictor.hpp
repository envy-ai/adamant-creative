// Bounded associations between decoded routes and later file-backed selections.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::deepseek41::policy {

class RoutePredictor {
    struct Target {
        int expert = -1;
        int hits = 0;
    };
    struct Evidence {
        int seen = 0;
        Target top[3];

        void observe(const int* misses, int count) {
            if (seen == 32) {
                seen /= 2;
                for (auto& t : top) t.hits /= 2;
            }
            ++seen;
            for (int i = 0; i < count; ++i) {
                Target* slot = &top[0];
                for (auto& t : top) {
                    if (t.expert == misses[i]) { slot = &t; break; }
                    if (t.hits < slot->hits) slot = &t;
                }
                if (slot->expert == misses[i]) ++slot->hits;
                else if (slot->hits <= 1) *slot = {misses[i], 1};
            }
        }
    };
    struct Links {
        Evidence next_layer, next_token;
    };
    static constexpr int kAhead = 2;
    int layers_, experts_, budget_ = 0, expected_ = 0;
    std::vector<Links> links_;
    std::vector<std::vector<int>> last_;
    std::vector<int> hinted_;
    uint64_t hints_ = 0, matches_ = 0;

public:
    RoutePredictor(int layers, int experts) : layers_(layers), experts_(experts),
        links_((std::size_t) layers * experts), last_(layers), hinted_(layers, -1) {}

    void reset() {
        for (auto& ids : last_) ids.clear();
        std::fill(hinted_.begin(), hinted_.end(), -1);
        expected_ = 0;
        budget_ = 0;
    }
    uint64_t hints() const { return hints_; }
    uint64_t matches() const { return matches_; }

    // The caller accepts a hint only if the target still lives in a file and the worker is free.
    template<class Submit>
    void observe(int layer, const int* ids, int k, const int* misses, int count, Submit submit) {
        if (layers_ <= kAhead) return;
        if (layer != expected_) reset();
        expected_ = (layer + 1) % layers_;
        if (layer == 0) budget_ = 2;
        for (int i = 0; i < count; ++i)
            if (misses[i] == hinted_[layer]) ++matches_;
        hinted_[layer] = -1;

        // Each target layer owns both tables. Its previous routes predict across tokens.
        auto* row = links_.data() + (std::size_t) layer * experts_;
        for (int e : last_[(layer + layers_ - kAhead) % layers_])
            row[e].next_layer.observe(misses, count);
        for (int e : last_[layer]) row[e].next_token.observe(misses, count);
        last_[layer].assign(ids, ids + k);
        if (!budget_) return;
        const int future = (layer + kAhead) % layers_;
        row = links_.data() + (std::size_t) future * experts_;
        int best = -1, confidence = 0;
        const auto consider = [&](const Evidence& ev) {
            for (const auto& t : ev.top) {
                if (t.hits < 3 || 2 * t.hits < ev.seen) continue;
                const int score = 100 * t.hits / ev.seen;
                if (score > confidence) {
                    confidence = score;
                    best = t.expert;
                }
            }
        };
        for (int e : last_[layer]) consider(row[e].next_layer);
        for (int e : last_[future]) consider(row[e].next_token);
        if (best >= 0 && submit(future, best)) {
            hinted_[future] = best;
            --budget_;
            ++hints_;
        }
    }
};

}  // namespace basalt::models::deepseek41::policy
