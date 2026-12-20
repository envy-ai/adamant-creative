#pragma once

#include "basalt/core/conversation_cache.hpp"

namespace basalt::program::background_prefix {

inline constexpr size_t parking_limit = size_t{12} << 30;
inline constexpr size_t cache_limit = size_t{4} << 30;
inline constexpr size_t checkpoint_limit = size_t{1} << 30;

// Keep coarse boundaries even before halfway. Sample finer chunks more densely near the tail.
inline bool boundary(int64_t from, int64_t to, int64_t end) {
    if (to >= end || end < 1024) return false;
    if (to - from >= (end + 7) / 8) return true;
    for (int fraction : {32, 48, 56, 58, 60, 61, 62, 63}) {
        const auto target = end * fraction / 64;
        if (from < target && target <= to) return true;
    }
    return false;
}

inline size_t bytes(const std::vector<core::ConversationCheckpoint>& checks) {
    size_t used = checks.capacity() * sizeof(core::ConversationCheckpoint);
    for (const auto& ck : checks) used += ck.bytes();
    return used;
}

inline bool fits(size_t held, size_t add, size_t limit) {
    return held <= limit && add <= limit - held;
}

// The live scene, suspended work and reusable prefix share one transfer budget.
// Retry physical admission after releasing optional state, since free RAM may have changed.
template<class Admit, class Evict>
inline bool admit_transfer(size_t held, size_t image, size_t guard, size_t optional, Admit admit, Evict evict) {
    if (!fits(held, image, parking_limit) || !fits(held + image, guard, parking_limit)) return false;
    const auto need = image + guard;
    if (fits(held + need, optional, parking_limit) && admit(need)) return true;
    if (!optional) return false;
    evict();
    return admit(need);
}

// Oldest positions leave first. At least the exact prompt end is stored by the image itself.
inline bool make_room(std::vector<core::ConversationCheckpoint>& checks, size_t slots, size_t need) {
    if (!slots || need > checkpoint_limit) return false;
    while (!checks.empty() && (checks.size() >= slots || !fits(bytes(checks), need, checkpoint_limit)))
        checks.erase(checks.begin());
    return fits(bytes(checks), need, checkpoint_limit);
}

}  // namespace basalt::program::background_prefix
