#pragma once

#include "basalt/protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::program::serve {

inline bool decision_probabilities(const std::vector<float>& logits, const std::vector<int64_t>& ids,
                                   std::vector<double>& probabilities) {
    probabilities.clear();
    for (const int64_t id : ids) {
        const double value = logits[(size_t) id];
        if (!std::isfinite(value)) return false;
        probabilities.push_back(value);
    }
    const double maximum = *std::max_element(probabilities.begin(), probabilities.end());
    double total = 0.0;
    for (double& value : probabilities) total += (value = std::exp(value - maximum));
    for (double& value : probabilities) value /= total;
    return true;
}

inline bool score_decision_row(const std::vector<float>& logits, const std::vector<int64_t>& ids,
                               bool logprobs, std::vector<double>& scores) {
    if (!logprobs) return decision_probabilities(logits, ids, scores);
    const double maximum = *std::max_element(logits.begin(), logits.end());
    if (!std::isfinite(maximum)) return false;
    double total = 0.0;
    for (const double value : logits) total += std::exp(value - maximum);
    if (!std::isfinite(total)) return false;
    const double log_total = std::log(total);
    scores.clear();
    for (const int64_t id : ids) {
        const double value = logits[(size_t) id];
        if (!std::isfinite(value)) return false;
        scores.push_back(value - maximum - log_total);
    }
    return true;
}

inline void emit_decision_scores(int slot, const std::vector<double>& scores) {
    std::string line = slot >= 0 ? "BSCORE " + std::to_string(slot) : "SCORE";
    for (const double value : scores) {
        char text[32];
        std::snprintf(text, sizeof text, " %.17g", value);
        line += text;
    }
    basalt::protocol::emit_text(line + "\n");
}

}  // namespace basalt::program::serve
