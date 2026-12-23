#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace basalt::models::hy4flash {

class Hy4Model;

// The next-token prediction block has its own position-indexed state and workspace.
class Mtp {
public:
    Mtp(Hy4Model& model, cudaStream_t stream, int max_drafts);
    ~Mtp();
    Mtp(const Mtp&) = delete;
    Mtp& operator=(const Mtp&) = delete;
    uint64_t host_expert_bytes() const;
    std::string info_words() const;

    // Device rows of normalized trunk hidden states at positions first_pos-1...;
    // next_tokens is host memory, with the token at first_pos corresponding to row 0.
    // Updates only the attention and indexer history.
    void observe(const float* hidden_rows, const int32_t* next_tokens, int64_t first_pos, int rows);
    void reset();
    void rewind(int64_t pos);

    // hidden is the device trunk row immediately before anchor at pos. Returned IDs
    // and confidence (unfiltered softmax probabilities) are host arrays. The
    // optional chooser sees device logits on the session stream and returns a token.
    // The anchor's cell is retained; chained proposals are tentative and overwritten
    // by the next teacher-forced update.
    using Pick = std::function<int32_t(const float* device_logits, int draft_i)>;
    void propose(const float* hidden, int32_t anchor, int64_t pos, int32_t* ids, float* confidence,
                 int max_n, int& n, const Pick& choose = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::hy4flash
