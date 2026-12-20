#include "basalt/models/qwen4exp/decode/rollback.hpp"
#include "conversation_checked.hpp"

#include <algorithm>

namespace basalt::core {
namespace {
bool fail(std::string& error, const char* why) {
    error = std::string("decode rollback: ") + why;
    return false;
}

bool snapshot_bytes(const SessionState& ss, const ConversationStateSizes& z, size_t& bytes) {
    using conversation_detail::add;
    size_t per = z.tail;
    return add(per, z.dead) && add(per, z.block_pos) &&
           conversation_detail::product(bytes, {per, (size_t) ss.qsa_alloc}) &&
           add(bytes, z.gdn) && add(bytes, ss.ple_hist ? z.ple : 0);
}
} // namespace

DecodeRollback::~DecodeRollback() {
    if (stream_) cudaStreamDestroy(stream_);
    if (buffer_) cudaFree(buffer_);
}

bool DecodeRollback::reserve(SessionState& ss, const ModelGeometry& g, size_t stride,
                             size_t window, size_t budget, std::string& error) {
    if (buffer_ || !stride || g.qsa_interval <= 0 || g.idx_block <= 0 ||
        g.idx_block != basalt::kernels::qsa_real_shapes().idx_block)
        return fail(error, "invalid configuration");
    ConversationStateSizes z;
    if (!conversation_checkpoint_targets(ss, g, 0, z, error)) return false;
    if (ss.qsa_alloc != g.n_qsa_layers() || ss.gdn_alloc != g.n_gdn_layers() ||
        ss.gdn_ord0 || ss.qsa_ord0 || !ss.kv_extra.empty())
        return fail(error, "requires a full single-device session without drafting");
    for (int64_t j = 0; j < ss.qsa_alloc; ++j)
        if (ss.qsa_states[j].kv_mode != 0 &&
            !(ss.qsa_states[j].kv_mode == 1 && ss.qsa_states[j].host.present()))
            return fail(error, "requires positional KV");

    size_t slots = window ? (window - 1) / stride : 0, per = 0, total = 0;
    if (!conversation_detail::add(slots, window ? 3 : 1) || !snapshot_bytes(ss, z, per) || !per ||
        !conversation_detail::product(total, {slots, per}) || total > budget)
        return fail(error, "checkpoint storage exceeds budget");
    cudaStream_t stream = nullptr;
    auto status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return fail(error, cudaGetErrorString(status));
    unsigned char* storage = nullptr;
    status = cudaMalloc(&storage, total);
    if (status != cudaSuccess) {
        cudaStreamDestroy(stream);
        return fail(error, cudaGetErrorString(status));
    }
    session_ = &ss;
    geometry_ = g;
    stream_ = stream;
    buffer_ = storage;
    stride_ = stride;
    window_ = window;
    slots_ = slots;
    slot_bytes_ = per;
    bytes_ = total;
    return true;
}

bool DecodeRollback::park(std::vector<unsigned char>& host) {
    if (!buffer_ || host.size() != bytes_ ||
        cudaMemcpy(host.data(), buffer_, bytes_, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaFree(buffer_) != cudaSuccess) return false;
    buffer_ = nullptr;
    return true;
}

cudaError_t DecodeRollback::resume(const std::vector<unsigned char>& host) {
    if (buffer_ || host.size() != bytes_) return cudaErrorInvalidValue;
    const auto status = cudaMalloc(&buffer_, bytes_);
    if (status != cudaSuccess) return status;
    return cudaMemcpy(buffer_, host.data(), bytes_, cudaMemcpyHostToDevice);
}

bool DecodeRollback::transfer(size_t pos, bool save, std::string& error) {
    auto& ss = *session_;
    ConversationStateSizes z;
    if (!conversation_checkpoint_targets(ss, geometry_, pos, z, error)) return false;
    size_t per = 0;
    if (!snapshot_bytes(ss, z, per) || per != slot_bytes_) return fail(error, "session layout changed");

    // Keep the prompt even when the moving window wraps.
    const size_t slot = pos == base_ ? 0 : 1 + ((pos - base_) / stride_) % (slots_ - 1);
    auto* ptr = buffer_ + slot * slot_bytes_;
    cudaError_t status = cudaSuccess;
    auto copy = [&](void* dst, const void* src, size_t n) {
        if (status == cudaSuccess && n)
            status = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, stream_);
    };
    auto move = [&](void* field, size_t n) {
        if (save) copy(ptr, field, n);
        else copy(field, ptr, n);
        ptr += n;
    };
    move(ss.gdn_state, z.gdn);
    if (ss.ple_hist) move(ss.ple_hist, z.ple);
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
        auto& st = ss.qsa_states[j];
        move(st.idx_tail, z.tail);
        move(st.idx_dead, z.dead);
        move(st.idx_block_pos, z.block_pos);
        // A later branch can finish the previously partial indexer block.
        if (!save && pos)
            copy(st.idx_pooled + (pos / geometry_.idx_block) * geometry_.idx_key_dim, st.idx_dead, z.dead);
    }
    const auto sync = cudaStreamSynchronize(stream_);
    if (status == cudaSuccess) status = sync;
    if (status == cudaSuccess) return true;
    session_ = nullptr;
    return fail(error, cudaGetErrorString(status));
}

bool DecodeRollback::save_point(size_t pos, std::string& error) {
    if (!session_ || window_ || pos > (size_t) session_->max_cells)
        return fail(error, "invalid checkpoint position");
    base_ = pos;
    saved_ple_prev_[0] = session_->ple_prev[0];
    saved_ple_prev_[1] = session_->ple_prev[1];
    saved_ple_token_ = session_->ple_token;
    started_ = transfer(pos, true, error);
    return started_;
}

bool DecodeRollback::restore_point(std::vector<int32_t>& consumed, std::string& error) {
    if (!session_ || window_ || !started_ || consumed.size() < base_)
        return fail(error, "invalid checkpoint restore");
    if (!transfer(base_, false, error)) return false;
    consumed.resize(base_);
    session_->ple_prev[0] = saved_ple_prev_[0];
    session_->ple_prev[1] = saved_ple_prev_[1];
    session_->ple_token = saved_ple_token_;
    return true;
}

bool DecodeRollback::record(size_t pos, std::string& error) {
    if (!session_ || pos > (size_t) session_->max_cells || (started_ && pos != last_ + 1))
        return fail(error, "invalid consumed position");
    if (!started_) base_ = floor_ = pos;
    if ((pos - base_) % stride_ == 0 && !transfer(pos, true, error)) return false;
    started_ = true;
    last_ = pos;
    if (pos > window_) floor_ = std::max(floor_, pos - window_);
    return true;
}

bool DecodeRollback::replace(size_t target, size_t released, int32_t replacement,
                             std::vector<int32_t>& consumed, std::vector<int32_t>& pending,
                             std::string& error) {
    if (!session_ || !started_ || replacement < 0 || &consumed == &pending || consumed.size() != last_ ||
        target < released || target < base_ || target < released_ || target > last_)
        return fail(error, "invalid replacement or rewind boundary");
    const size_t anchor = target < floor_ ? base_ : target - (target - base_) % stride_;
    std::vector<int32_t> next(consumed.begin() + anchor, consumed.begin() + target);
    next.push_back(replacement);
    if (!transfer(anchor, false, error)) return false;
    session_->ple_prev[0] = anchor >= 2 ? consumed[anchor - 2] : -1;
    session_->ple_prev[1] = anchor >= 1 ? consumed[anchor - 1] : -1;
    consumed.resize(anchor);
    pending.swap(next);
    // Replaying to a later position overwrites each intervening slot in order.
    released_ = std::max(released_, released);
    if (anchor == base_) floor_ = base_;
    last_ = anchor;
    return true;
}
} // namespace basalt::core
