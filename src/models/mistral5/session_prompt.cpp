// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"


#include <algorithm>
#include <exception>

namespace basalt::models::mistral5 {

// The position-indexed attention and indexer rows stay in the session. Only the recurrent
// state, convolution history and optional last hidden row need copies at a prefix boundary.
size_t Session::running_bytes() const {
    return gs_floats_ * sizeof(float) + conv_bytes() + (m_.mtp() ? g_.n_embd * sizeof(float) : 0);
}

model::Result Session::save_running(uint8_t* host, int64_t pos) {
    if (stale_) return stale();
    if (!host || pos <= 0 || pos > (int64_t) hist_.size())
        return {model::Status::Error, "mistral5: invalid prompt checkpoint"};
    stale_ = true;
    std::string err;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    if (m_.mtp() && mtp_next_ != pos - 1)
        return {model::Status::Error, "mistral5: incomplete draft history"};
    auto save = [&](const float* src, size_t bytes) {
        const auto rc = cudaMemcpyAsync(host, src, bytes, cudaMemcpyDeviceToHost, stream_);
        host += bytes;
        return rc == cudaSuccess;
    };
    const bool ok = save(gs_, gs_floats_ * sizeof(float)) && save(gconv_, conv_bytes()) &&
                    (!m_.mtp() || save(h_last_, g_.n_embd * sizeof(float)));
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !ok)
        return {model::Status::Error, "mistral5: saving prompt state failed"};
    stale_ = false;
    return {};
}

model::Result Session::restore_running(const uint8_t* host, int64_t pos) {
    if (!host || pos <= 0 || pos > (int64_t) hist_.size())
        return {model::Status::Error, "mistral5: invalid prompt checkpoint"};
    stale_ = true;
    auto restore = [&](float* dst, size_t bytes) {
        const auto rc = cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, stream_);
        host += bytes;
        return rc == cudaSuccess;
    };
    const bool ok = restore(gs_, gs_floats_ * sizeof(float)) && restore(gconv_, conv_bytes()) &&
                    (!m_.mtp() || restore(h_last_, g_.n_embd * sizeof(float)));
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !ok)
        return {model::Status::Error, "mistral5: restoring prompt state failed"};
    hist_.resize((size_t) pos);
    win_pos_ = pos;
    win_rows_ = head_rows_ = ds_.pending = 0;
    win_tok_.clear();
    mtp_next_ = m_.mtp() ? pos - 1 : 0;
    stale_ = false;
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos < 0 || r.n_tokens < 0 || r.pos > m_.context() || r.n_tokens > m_.context() - r.pos)
        return {model::Status::Error, "mistral5: the prompt runs past the context"};
    if (r.n_tokens > 0 && (!r.tokens || !std::all_of(r.tokens, r.tokens + r.n_tokens,
        [this](int32_t token) { return token >= 0 && token < g_.n_vocab; })))
        return {model::Status::Error, "mistral5: token id outside the vocabulary"};
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    int done = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int left = r.n_tokens - t0;
        const int n = std::min(w_.R, left);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        const bool ok = forward(r.tokens + t0, n, at, 0, nullptr, err);
        if (!ok) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    int& nx, int& ny) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    const int E = g_.n_embd;
    std::vector<float> embeddings((size_t) 2 * E);
    const int32_t ids[] = {g_.img_break, g_.img_end};
    try {
        if (cudaMemcpyAsync(w_.io, ids, sizeof(ids), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying image token ids failed"};
        gather_embedding(w_.io, 2, w_.hn);
        const auto copy = cudaMemcpyAsync(embeddings.data(), w_.hn, embeddings.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_);
        const auto synced = cudaStreamSynchronize(stream_);
        if (copy != cudaSuccess || synced != cudaSuccess)
            return {model::Status::Error, "mistral5: reading image token embeddings failed"};
        std::string err;
        if (!enc.encode(data, bytes, embeddings.data(), embeddings.data() + E, rows, n_rows, err))
            return {model::Status::Error, "mistral5: " + err};
    } catch (const std::exception& e) {
        cudaStreamSynchronize(stream_);
        return {model::Status::Error, "mistral5: " + std::string(e.what())};
    }
    nx = n_rows;
    ny = 1;
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int, int, int64_t pos) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1 || !rows) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos < 0 || pos > m_.context() || n_rows > m_.context() - pos)
        return {model::Status::Error, "mistral5: the prompt runs past the context"};
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        const int n = std::min(w_.R, left);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool ok = cudaMemcpyAsync(w_.hn, rows + (size_t) t0 * E, (size_t) n * E * 4, cudaMemcpyHostToDevice,
                                        stream_) == cudaSuccess && forward(nullptr, n, pos + t0, 0, w_.hn, err);
        if (!ok) return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the picture's rows failed") : err)};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
