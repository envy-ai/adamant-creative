#pragma once

#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"

namespace basalt::core {

// One request on one device. The session and its resident KV prefix must stay
// live on that device. The caller finishes pending commits before transfers.
class DecodeRollback {
public:
    DecodeRollback() = default;
    ~DecodeRollback();
    DecodeRollback(const DecodeRollback&) = delete;
    DecodeRollback& operator=(const DecodeRollback&) = delete;

    bool reserve(SessionState& session, const ModelGeometry& geometry, size_t stride,
                 size_t window, size_t byte_budget, std::string& error);
    // One immutable point for a branch; tokens below it must remain unchanged.
    bool save_point(size_t position, std::string& error);
    bool restore_point(std::vector<int32_t>& consumed, std::string& error);
    size_t bytes() const { return bytes_; }
    bool park(std::vector<unsigned char>& host);
    cudaError_t resume(const std::vector<unsigned char>& host);

    // Observe each consumed prefix in order, starting at the first sampled head.
    bool record(size_t position, std::string& error);
    size_t oldest() const { return floor_; }

    // Replace the token at target (an absolute token index). On success the
    // session and consumed end at the anchor. Feed pending in order, recording
    // each step. Only the final ID is new output. A transfer error is fatal.
    bool replace(size_t target, size_t released, int32_t replacement,
                 std::vector<int32_t>& consumed, std::vector<int32_t>& pending,
                 std::string& error);

private:
    bool transfer(size_t position, bool save, std::string& error);
    SessionState* session_ = nullptr;
    ModelGeometry geometry_{};
    cudaStream_t stream_ = nullptr;
    unsigned char* buffer_ = nullptr;
    size_t stride_ = 0, window_ = 0, slots_ = 0, slot_bytes_ = 0, bytes_ = 0;
    size_t base_ = 0, floor_ = 0, released_ = 0, last_ = 0;
    bool started_ = false;
    int32_t saved_ple_prev_[2] = {-1, -1}, saved_ple_token_ = -1;
};

} // namespace basalt::core
