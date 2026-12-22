#pragma once
#include "models/hy4flash/session.hpp"
#include "models/hy4flash/prompt_experts.hpp"

namespace basalt::models::hy4flash {

// Owns the expert-cache loan for one contiguous text or image span.
struct Session::Prompt {
    Prompt(Session& owner,const model::PrefillRequest& r) : s(owner), request(r) {}
    ~Prompt();
    Prompt(const Prompt&) = delete;
    Prompt& operator=(const Prompt&) = delete;
    void open(int requested);
    void close();

    Session& s;
    const model::PrefillRequest& request;
    int offset = 0;
    Rows rows{};
    std::unique_ptr<PromptExperts> experts;
    int capacity = 0;
    uint8_t* arena = nullptr;
    uint8_t* backup = nullptr;
    size_t loan = 0;
};
} // namespace basalt::models::hy4flash
