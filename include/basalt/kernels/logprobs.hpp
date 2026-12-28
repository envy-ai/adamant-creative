#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

// For each row, the chosen token followed by the K highest-scoring tokens.
// Ties are ordered by ascending token ID. Scores are natural log probabilities
// under the unmodified, full-vocabulary softmax of the head logits.
struct LogprobItem {
    int32_t id;
    float logprob;
    float entropy_bits;  // Full-distribution entropy on the chosen item when requested.
};

constexpr int kLogprobsMaxTop = 20;

// Device scratch for logprobs_extract. The head vocabulary must contain at most
// 262144 entries, as in the split sampler. Returns zero for unsupported sizes.
size_t logprobs_scratch_bytes(int rows, int vocab, int top_k);

// All pointers, including chosen and out, are device pointers. Scratch is at
// least logprobs_scratch_bytes(rows, vocab, top_k) bytes. The caller preserves
// logits until the stream has finished, and transfers only rows*(K+1) items.
// Each chosen token ID must belong to the head vocabulary.
// Returns false without launching for invalid dimensions.
bool logprobs_extract(const float* logits, int rows, int vocab, const int32_t* chosen,
                      int top_k, void* scratch, LogprobItem* out, void* stream, bool entropy = false);

}  // namespace basalt::kernels
