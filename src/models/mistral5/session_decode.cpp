// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1 || !r.tokens) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos < 0 || r.pos > m_.context() || r.n_tokens > m_.context() - r.pos)
        return {model::Status::Error, "mistral5: the window runs past the context"};
    if (!std::all_of(r.tokens, r.tokens + r.n_tokens, [this](int32_t token) { return token >= 0 && token < g_.n_vocab; }))
        return {model::Status::Error, "mistral5: token id outside the vocabulary"};
    std::string err;
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0 + n - head, head, err);
        if (!p || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            cudaMemcpy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    bias_.clear();
    if (!bias) return {};
    bias_.assign(bias, bias + g_.n_vocab);
    if (cudaMemcpyAsync(d_bias_, bias_.data(), (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: logit bias copy failed"};
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: row is not in the last window"};
    auto params = sampling_;
    params.counter += row;
    if (bias) {
        if (cudaMemcpyAsync(d_mask_, bias, (size_t) g_.n_vocab * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: grammar bias copy failed"};
        params.logit_bias = d_mask_;
    }
    bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab,
                      history_len_ ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, params, pick_, stream_);
    if (cudaMemcpyAsync(pick_h_, pick_, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: resample failed"};
    token = *pick_h_;
    return {};
}

model::Result Session::copy_logits(float* out) {
    if (head_rows_ < 1) return {model::Status::Error, "mistral5: no logits"};
    if (cudaMemcpy(out, logits_ + (size_t) (head_rows_ - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                   cudaMemcpyDeviceToHost) != cudaSuccess) return {model::Status::Error, "mistral5: copying logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.clear();
    if (n > 0) hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    return "kv=" + std::string(m_.kv_fmt() == KvFmt::Fp8 ? "fp8" : "int8") +
           " expert_slots=" + std::to_string(m_.experts()->slots()) +
           " peer_slots=" + std::to_string(m_.experts()->peer_slots());
}

Session::ExpertCounts Session::expert_counts() const {
    const auto& e = *m_.experts();
    return {e.hits(), e.lookups(), e.lookups() - e.hits(), 0};
}

} // namespace basalt::models::mistral5
