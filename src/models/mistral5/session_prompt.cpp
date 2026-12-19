// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"


#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5 {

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
        const int n = std::min(kRows, left);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        const bool ok = forward(r.tokens + t0, n, at, 0, nullptr, err);
        if (!ok) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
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
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const auto* h = static_cast<const uint16_t*>(m_.embedding_host())) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (cudaMemcpy(raw.data(), static_cast<const uint16_t*>(m_.embedding()) + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    std::string err;
    if (!enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err)) return {model::Status::Error, "mistral5: " + err};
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
        const int n = std::min(kRows, left);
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
