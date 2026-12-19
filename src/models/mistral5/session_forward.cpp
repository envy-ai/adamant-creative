// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/mxfp4_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "prompt_product.hpp"

#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

static void bf16_rows(const float* x, int64_t ldx, const uint16_t* weights, float* y, int64_t ldy,
                      int64_t n_in, int64_t n_out, int rows, void* stream) {
    for (int row = 0; row < rows; row += 8)
        bk::bf16_gemv_fp32_mmvf_multi(x + row * ldx, ldx, weights, y + row * ldy, ldy, n_in, n_out,
                                     std::min(8, rows - row), stream);
}

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    cudaEventSynchronize(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * w_.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[rows + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * rows * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A short call leaves a reversible window. A long prompt commits the recurrence in place.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    try {
        if (embeds) replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
        else if (m_.embedding_type() == BF16)
            embed_streams(static_cast<const uint16_t*>(m_.embedding()), w_.io, rows, g_.n_embd, w_.streams, stream_);
        else {
            gather_embedding(w_.io, rows, w_.hn);
            replicate_streams(w_.hn, rows, g_.n_embd, w_.streams, stream_);
        }
        const bool window = rows <= kRows;
        body(w_, rows, head, keys, window);
        if (!window) {
            if (m_.mtp()) {
                std::vector<int32_t> next;
                if (!tokens) {
                    next.assign((size_t) rows, g_.img_token);
                    tokens = next.data();
                }
                if (pos0 > 0 && mtp_next_ == pos0 - 1 &&
                    !mtp_history(w_, pos0 - 1, 1, tokens, h_last_, err)) return false;
                if (!mtp_history(w_, pos0, rows - 1, tokens + 1, w_.hn, err)) return false;
                if (cudaMemcpyAsync(h_last_, w_.hn + (size_t) (rows - 1) * g_.n_embd, g_.n_embd * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
                    err = "cannot keep the last prompt row";
                    return false;
                }
                mtp_next_ = pos0 + rows - 1;
            }
            win_pos_ = pos0 + rows;
            win_rows_ = 0;
            return check(err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    win_pos_ = pos0;
    win_rows_ = rows;
    if (tokens) win_tok_.assign(tokens, tokens + rows);
    else win_tok_.assign((size_t) rows, g_.img_token);
    return check(err);
}

void Session::gather_embedding(const int32_t* tokens, int rows, float* out) {
    if (m_.embedding_type() == BF16)
        embed_rows(static_cast<const uint16_t*>(m_.embedding()), tokens, rows, g_.n_embd, out, stream_);
    else
        bk::iq_embed_rows(m_.embedding_type(), m_.embedding(), m_.embedding_row_bytes(), tokens, rows, g_.n_embd, out, stream_);
}

void Session::projection(Work& w, const Projection& m, const float* x, int rows, float* y) {
    if (m.type == BF16) {
        bf16_rows(x, m.K, reinterpret_cast<const uint16_t*>(m.w), y, m.rows, m.K, m.rows, rows, stream_);
        return;
    }
    if (m.type == F32) {
        bk::f32_gemv_mmvf_cols(x, reinterpret_cast<const float*>(m.w), y, m.K, m.rows, rows, stream_);
        return;
    }
    if (rows > kRows && m.K % 256 == 0 && (m.type == Q6_K || m.type == Q8_0) && prefill::mmq::fits(m.type, m.rows)) {
        if (!mmq_) mmq_ = std::make_unique<prefill::mmq::Context>();
        prompt_product(*mmq_, m.type, m.w, m.K, m.rows, x, rows, w.xq, y, stream_);
        return;
    }
    bk::quantize_q8_1_rows(x, rows, m.K, w.xq, stream_);
    if (m.type == MXFP8) {
        bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
    } else {
        const size_t stride = (size_t) (m.K / 32) * 36;
        for (int row = 0; row < rows; row += 8)
            bk::native_mmvq(m.type, m.w, static_cast<const uint8_t*>(w.xq) + row * stride,
                            y + row * m.rows, (int) m.K, (int) m.rows, std::min(8, rows - row), stream_);
    }
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    projection(w, b.gdp.in, w.xa, rows, w.proj);
    float* ab = window ? rec_ab_ + (size_t) b.state * kRows * abw : w.ab;
    bf16_rows(w.xa, E, b.gdp.ab.w, ab, abw, E, abw, rows, stream_);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        float* in = rec_in_ + (size_t) b.state * kRows * cc;
        float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
        cudaMemcpy2DAsync(in, (size_t) cc * 4, w.proj, (size_t) P * 4, (size_t) cc * 4, (size_t) rows, cudaMemcpyDeviceToDevice, stream_);
        gdp_conv(in, cc, b.gdp.conv, cst, rows, s, conv, stream_);
        gdp_scan(conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, st, gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);
    } else {
        gdp_conv(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, stream_);
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
        gdp_scan(w.conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, st, st, rows, s, w.go, stream_);
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, stream_);
    projection(w, b.gdp.out, w.gn, rows, w.upd);
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    projection(w, s.qkv, x, rows, w.proj);
    kv_store(w.proj + qd, w.proj + qd + g_.head_dim, ld, pos, rows, c, stream_);
    projection(w, s.idx_kw, x, rows, w.kw);
    if (!keys_only) {
        bk::layernorm_affine_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        projection(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq, w.kw, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, pos, rows, keys_only ? 0 : g_.idx_heads, head_scale, c, w.qf,
                w.qw, stream_);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out) {
    sdsa_keys(w, s, c, x, rows, pos, keys <= g_.top_k);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    for (int r0 = 0; r0 < rows; r0 += w.slice) {
        const int n = std::min(w.slice, rows - r0);
        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, c, keys, w.scores, keys,
                   stream_);
        idx_topk(w.scores, keys, pos + r0, n, g_.top_k, keys, w.sel, stream_);
        sdsa_attend(w.proj + (size_t) r0 * ld, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, c, keys, w.attn_scr,
                    w.att + (size_t) r0 * qd, stream_);
    }
    projection(w, s.out, w.att, rows, out);
}

// Route normalized rows, then combine the expert outputs in latent space before projecting back.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, float* out) {
    const int LT = g_.n_latent, k = g_.n_used;
    projection(w, mw.router, x, rows, w.rlog);
    bk::router_select(w.rlog, mw.bias, rows, g_.n_expert, k, g_.routed_scale, w.ids, w.rw, stream_);
    projection(w, mw.lat_down, x, rows, w.lat);
    routed_experts(w, mw, rows);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    projection(w, mw.lat_up, w.latn, rows, out);
}

// Prompt groups reuse weight reads while retaining the router's output order.
void Session::routed_experts(Work& w, const MoeWeights& mw, int rows) {
    const int LT = g_.n_latent, k = g_.n_used;
    bk::quantize_q8_1_rows(w.lat, rows, LT, w.exq, stream_);
    std::string err;
    TierExperts& ex = *m_.experts();
    if (!ex.prepare(mw.layer, w.ids, rows * k, stream_, err)) throw std::runtime_error(err);
    if (ex.group_count() > 0) {
        bk::mxfp4_prompt(ex.groups(), ex.group_count(), w.exq, rows * k, k, LT, g_.n_ff_exp, g_.clamp,
                         w.ex_hidden, w.ex_hidden_q, w.ex_rows, stream_);
        return;
    }
    bk::mxfp4_experts(ex.pointers(), w.exq, rows * k, k, LT, g_.n_ff_exp, g_.clamp,
                      w.ex_hidden, w.ex_hidden_q, w.ex_rows, stream_);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out) {
    projection(w, mw.sh_up, x, rows, w.ffh);
    relu2(w.ffh, w.ffh, (int64_t) rows * mw.sh_up.rows, g_.clamp, stream_);
    projection(w, mw.sh_down, w.ffh, rows, out);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into w.hn (and the session's tap with `window`), the head over the last `head` rows into the logits.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + rows;
    for (const BlockWeights& b : m_.blocks()) {
        if (b.b.kind == Kind::Mlp) {
            read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_, g_.direct_residual);
            projection(w, b.up, w.xf, rows, w.ffh);
            relu2(w.ffh, w.ffh, (int64_t) rows * b.up.rows, g_.clamp, stream_);
            projection(w, b.down, w.ffh, rows, w.upd);
            write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_, g_.direct_residual);
            continue;
        }
        if (b.moe.layer >= 0) read_norm(w.streams, b.moe.read, b.moe.norm, eps, rows, E, w.xr, stream_, g_.direct_residual);
        read_norm(w.streams, b.attn.read, b.attn_norm, eps, rows, E, w.xa, stream_, g_.direct_residual);
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd);
        write_streams(w.streams, w.upd, b.attn.write, b.attn.retain, g_.max_forget, rows, E, stream_, g_.direct_residual);
        if (b.moe.layer < 0) continue;
        read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_, g_.direct_residual);
        moe(w, b.moe, w.xr, rows, w.routed);
        shared_expert(w, b.moe, w.xf, rows, w.upd);
        add(w.routed, w.upd, w.upd, (int64_t) rows * E, stream_);
        write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_, g_.direct_residual);
    }
    read_norm(w.streams, m_.readout(), m_.output_norm(), eps, rows, E, w.hn, stream_, g_.direct_residual);
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    if (head > 0) projection(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, logits_);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = bias_.empty() ? nullptr : d_bias_;
    if (r.history_len < 0 || r.history_len > kMaxHistory || (r.history_len > 0 && !r.history)) {
        err = "invalid sampling history";
        return nullptr;
    }
    history_len_ = r.history_len;
    if (history_len_ > 0 && cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_,
                                            (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "sampling history copy failed";
        return nullptr;
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, stream_);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
