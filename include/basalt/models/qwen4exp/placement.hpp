#pragma once

#include <cstdint>
#include <span>
#include <map>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp {

// Restore the requested set, keeping hits in place and matching leftover slots by their original size.
using SlotEntry = std::pair<int32_t, int32_t>;
inline std::vector<SlotEntry> restore_slots(const std::vector<SlotEntry>& want,
                                            const std::vector<int32_t>& res, const std::vector<int32_t>& holder,
                                            const std::vector<uint64_t>& bytes, int64_t width) {
    std::vector<uint8_t> in_set(res.size(), 0);
    for (const auto& [slot, i] : want)
        if (slot >= 0 && slot < (int32_t) holder.size()) in_set[(size_t) i] = 1;
    std::vector<SlotEntry> out;
    std::vector<int32_t> missing;
    std::map<uint64_t, std::vector<int32_t>> spare;
    for (const auto& [slot, i] : want) {
        if (slot < 0 || slot >= (int32_t) holder.size()) continue;
        const auto current = holder[(size_t) slot];
        const bool free = current < 0 || !in_set[(size_t) current];
        if (res[(size_t) i] < 0) {
            if (free) out.emplace_back(slot, i);
            else missing.push_back(i);
        } else if (free) {
            spare[bytes[(size_t) (i / width)]].push_back(slot);
        }
    }
    for (int32_t i : missing) {
        auto& slots = spare[bytes[(size_t) (i / width)]];
        if (slots.empty()) continue;
        out.emplace_back(slots.back(), i);
        slots.pop_back();
    }
    return out;
}

class PromptLoans {
    std::vector<uint8_t> mask_;
public:
    void set(size_t count, std::span<const std::pair<int32_t, int32_t>> lent) {
        mask_.clear();
        if (lent.empty()) return;
        mask_.resize(count);
        for (const auto& entry : lent) mask_[(size_t) entry.first] = 1;
    }
    bool on_gpu(size_t i, int32_t slot) const {
        return slot >= 0 || (!mask_.empty() && mask_[i]);
    }
};

}  // namespace basalt::models::qwen4exp
