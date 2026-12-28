#pragma once

#include "basalt/kernels/logprobs.hpp"
#include "basalt/protocol.hpp"

#include <cstdio>
#include <string>

namespace basalt::program::serve {

inline void emit_token_logprobs(int slot, const basalt::kernels::LogprobItem* row, int top,
                                bool entropy_bits, const float* raw_logit = nullptr) {
    std::string line = slot >= 0 ? "BTL " + std::to_string(slot) : "TL";
    char text[48];
    std::snprintf(text, sizeof text, " %d %.9g", (int) row[0].id, (double) row[0].logprob);
    line += text;
    for (int k = 1; k <= top; ++k) {
        std::snprintf(text, sizeof text, " %d:%.9g", (int) row[k].id, (double) row[k].logprob);
        line += text;
    }
    if (raw_logit != nullptr) {
        std::snprintf(text, sizeof text, " raw:%.9g", (double) *raw_logit);
        line += text;
    }
    if (entropy_bits) {
        std::snprintf(text, sizeof text, " entropy:%.9g", (double) row[0].entropy_bits);
        line += text;
    }
    basalt::protocol::emit_text(line + "\n");
}

}  // namespace basalt::program::serve
