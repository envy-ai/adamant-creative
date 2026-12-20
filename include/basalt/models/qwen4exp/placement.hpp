#pragma once

#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp {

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
