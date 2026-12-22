#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::models::hy4flash {

constexpr int kSpecListMax = 32;

struct SpecDistribution {
    int32_t ids[kSpecListMax]{};
    double probs[kSpecListMax]{};
};

namespace spec_detail {

inline uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double uniform(uint64_t seed, uint64_t counter, uint64_t domain) {
    return static_cast<double>(mix(seed ^ mix(counter) ^ domain) >> 11) * 0x1.0p-53;
}

// Invalid or duplicate support cannot be used as an acceptance distribution.
inline double total(const SpecDistribution& distribution) {
    double sum = 0.0;
    for (int i = 0; i < kSpecListMax; ++i) {
        const double probability = distribution.probs[i];
        if (!std::isfinite(probability) || probability < 0.0) return 0.0;
        if (probability == 0.0) continue;
        if (distribution.ids[i] < 0) return 0.0;
        for (int j = 0; j < i; ++j)
            if (distribution.probs[j] > 0.0 && distribution.ids[j] == distribution.ids[i])
                return 0.0;
        sum += probability;
    }
    return std::isfinite(sum) ? sum : 0.0;
}

inline double mass(const SpecDistribution& distribution, int32_t id) {
    for (int i = 0; i < kSpecListMax; ++i)
        if (distribution.ids[i] == id && distribution.probs[i] > 0.0)
            return distribution.probs[i];
    return 0.0;
}

inline int32_t draw(const SpecDistribution& distribution, double total, double uniform) {
    double remaining = uniform * total;
    int32_t last = -1;
    for (int i = 0; i < kSpecListMax; ++i) {
        const double weight = distribution.probs[i];
        if (weight == 0.0) continue;
        last = distribution.ids[i];
        if (remaining < weight) return last;
        remaining -= weight;
    }
    return last;
}

}  // namespace spec_detail

// Proposal draws must use the same distribution later passed to spec_verify.
inline int32_t spec_draw(const SpecDistribution& q, uint64_t seed, uint64_t counter) {
    const double total = spec_detail::total(q);
    if (total == 0.0) return -1;
    return spec_detail::draw(q, total, spec_detail::uniform(seed, counter, 0x7894dc338a7d02ddULL));
}

// On rejection draw from the positive residual p-q. The returned token always
// has the target law when the proposal was drawn from q.
inline int32_t spec_verify(const SpecDistribution& q, int32_t draft, const SpecDistribution& p,
                           int32_t ordinary_pick, uint64_t seed, uint64_t counter) {
    const double p_total = spec_detail::total(p);
    const double q_total = spec_detail::total(q);
    if (p_total == 0.0 || q_total == 0.0) return ordinary_pick;

    const double proposed = spec_detail::mass(q, draft) / q_total;
    if (proposed == 0.0) return ordinary_pick;
    const double target = spec_detail::mass(p, draft) / p_total;
    const double accept = spec_detail::uniform(seed, counter, 0x8d58ac26afe12e47ULL);
    if (accept * proposed < target) return draft;

    SpecDistribution residual{};
    double residual_total = 0.0;
    for (int i = 0; i < kSpecListMax; ++i) {
        const int32_t id = p.ids[i];
        residual.ids[i] = id;
        if (p.probs[i] == 0.0) continue;
        const double q_mass = spec_detail::mass(q, id) / q_total;
        residual.probs[i] = std::max(p.probs[i] / p_total - q_mass, 0.0);
        residual_total += residual.probs[i];
    }
    if (residual_total == 0.0) return ordinary_pick;
    return spec_detail::draw(residual, residual_total,
                             spec_detail::uniform(seed, counter, 0xbbf2d589e5a7804bULL));
}

// A wide target is already normalized in vocabulary order. Only rejected rows
// need the pass over the vocabulary. Their private host copy becomes the residual.
inline int32_t spec_verify_dense(const SpecDistribution& q, int32_t draft, double* p, int vocab,
                                 int32_t ordinary_pick, uint64_t seed, uint64_t counter) {
    if (!p || draft < 0 || draft >= vocab) return ordinary_pick;
    const double total = spec_detail::total(q);
    if (total == 0.0 || !std::isfinite(p[draft])) return ordinary_pick;
    const double proposed = spec_detail::mass(q, draft) / total;
    if (proposed == 0.0) return ordinary_pick;
    if (spec_detail::uniform(seed, counter, 0x8d58ac26afe12e47ULL) * proposed < p[draft]) return draft;
    for (int i = 0; i < kSpecListMax; ++i) {
        if (q.probs[i] == 0.0) continue;
        const int id = q.ids[i];
        if (id >= vocab) return ordinary_pick;
        p[id] = std::max(0.0, p[id] - q.probs[i] / total);
    }
    double sum = 0;
    for (int i = 0; i < vocab; ++i) sum += p[i];
    if (!(sum > 0.0) || !std::isfinite(sum)) return ordinary_pick;
    double remaining = sum * spec_detail::uniform(seed, counter, 0xbbf2d589e5a7804bULL);
    int last = ordinary_pick;
    for (int i = 0; i < vocab; ++i) {
        if (p[i] <= 0.0) continue;
        if (remaining < p[i]) return i;
        remaining -= p[i];
        last = i;
    }
    return last;
}

}  // namespace basalt::models::hy4flash
