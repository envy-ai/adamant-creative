// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed expert cache and staging.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
uint64_t matrix_bytes(int type, int64_t rows, int64_t K) {
    if (rows <= 0 || K <= 0 || K % 2) return 0;
    switch (type) {
    case F32: return (uint64_t) rows * K * 4;
    case BF16: return (uint64_t) rows * K * 2;
    case MXFP8: return K % 128 == 0 && rows % 16 == 0 ? (uint64_t) rows * (K / 128) * 132 : 0;
    case Q8_0: return K % 32 == 0 ? (uint64_t) rows * (K / 32) * 34 : 0;
    case Q6_K: return K % 256 == 0 ? (uint64_t) rows * (K / 256) * 210 : 0;
    default: return 0;
    }
}

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    experts_.reset();
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

float* Mistral5Model::small(const std::string& name, uint64_t floats, core::DirectUploader& reads, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != F32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    if (!reads.upload(pack_.file.path(), t->offset, t->bytes, p, err)) return {};
    core::progress_beat();
    return static_cast<float*>(p);
}

bool Mistral5Model::projection(const std::string& name, int64_t rows, int64_t K, core::DirectUploader& reads, Projection& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name);
    const uint64_t bytes = t ? matrix_bytes(t->type, rows, K) : 0;
    if (!t || !bytes ||
        t->shape != std::vector<uint64_t>{(uint64_t) K, (uint64_t) rows} || t->bytes != bytes) {
        err = name + (t ? " has an unsupported weight format or shape" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    if (!reads.upload(pack_.file.path(), t->offset, t->bytes, p, err)) return {};
    core::progress_beat();
    m = {static_cast<const uint8_t*>(p), rows, K, t->type};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::bf16(const std::string& name, int64_t rows, int64_t K, core::DirectUploader& reads, Bf16& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != BF16 || t->shape != std::vector<uint64_t>{(uint64_t) K, (uint64_t) rows} ||
        t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    if (!reads.upload(pack_.file.path(), t->offset, t->bytes, p, err)) return {};
    core::progress_beat();
    m = {static_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, core::DirectUploader& reads, Ports& p, std::string& err) {
    const std::string n = b + port;
    return (p.read = small(n + "_read", kStreams, reads, err)) && (p.write = small(n + "_write", kStreams, reads, err)) &&
           (p.retain = small(n + "_retain", pack_.geo.direct_residual ? kStreams * kStreams : kStreams, reads, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::DirectUploader& reads, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    return projection(b + "attn_qkv", qd + 2 * g.head_dim, E, reads, w.qkv, err) && projection(b + "attn_out", E, qd, reads, w.out, err) &&
           projection(b + "idx_q", (int64_t) g.idx_heads * g.idx_dim, E, reads, w.idx_q, err) &&
           projection(b + "idx_kw", kw_rows, E, reads, w.idx_kw, err) &&
           (w.q_norm = small(b + "idx_q_norm", (uint64_t) E, reads, err)) &&
           (w.q_norm_b = small(b + "idx_q_norm_b", (uint64_t) E, reads, err)) &&
           (w.k_norm = small(b + "idx_k_norm", (uint64_t) g.idx_dim, reads, err)) &&
           (w.k_norm_b = small(b + "idx_k_norm_b", (uint64_t) g.idx_dim, reads, err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::DirectUploader& reads, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const int64_t sf = g.n_ff_exp;
    return (w.norm = small(b + "moe_norm", (uint64_t) E, reads, err)) &&
           (w.bias = small(b + "moe_router_bias", (uint64_t) g.n_expert, reads, err)) &&
           (w.lat_norm = small(b + "moe_lat_norm", (uint64_t) LT, reads, err)) &&
           projection(b + "moe_router", g.n_expert, E, reads, w.router, err) &&
           projection(b + "moe_lat_down", LT, E, reads, w.lat_down, err) && projection(b + "moe_lat_up", E, LT, reads, w.lat_up, err) &&
           projection(b + "shexp_up", sf, E, reads, w.sh_up, err) && projection(b + "shexp_down", E, sf, reads, w.sh_down, err);
}

model::Result Mistral5Model::open(const model::LoadRequest& req) {
    if (req.paths.size() != 1) return {model::Status::Error, "mistral5: expected one pack"};
    if (req.sessions != 1 || req.peer_devices.size() > 1)
        return {model::Status::Error, "mistral5: one slot and at most one expert peer"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    kv_ = req.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.pattern.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    core::DirectUploader reads;
    const int64_t E = g.n_embd, V = g.n_vocab;

    // The card gathers the embedding rows from mapped host memory or VRAM.
    {
        const TensorRef* t = pack_.find("token_embd");
        if (!t || (t->type != BF16 && t->type != Q8_0) ||
            t->shape != std::vector<uint64_t>{(uint64_t) E, (uint64_t) V} || t->bytes != matrix_bytes(t->type, V, E))
            return fail("token_embd: unsupported format or shape");
        embd_type_ = t->type;
        embd_row_bytes_ = t->bytes / V;
        if (cudaHostAlloc(&embd_host_, t->bytes, cudaHostAllocMapped) == cudaSuccess) {
            if (cudaHostGetDevicePointer(&embd_dev_, embd_host_, 0) != cudaSuccess ||
                !platform::pread_all(fd_, embd_host_, t->bytes, t->offset)) return fail("cannot load mapped embedding");
        } else {
            cudaGetLastError();
            embd_dev_ = device_buf(t->bytes);
            if (!embd_dev_ || !reads.upload(path, t->offset, t->bytes, embd_dev_, err)) return fail("cannot load embedding");
        }
    }
    if (!projection("output", V, E, reads, head_, err) || !(output_norm_ = small("output_norm", (uint64_t) E, reads, err)) ||
        !(readout_ = small("readout", kStreams, reads, err)))
        return fail(err);

    const GdpShape& gs = g.gdp;
    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, err); };
        if (w.b.kind == Kind::Mlp) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, w.ffn, err) ||
                !projection(b + "ffn_up", g.n_ff, E, reads, w.up, err) || !projection(b + "ffn_down", E, g.n_ff, reads, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm", (uint64_t) E)) || !ports(b, "attn", reads, w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            GdpWeights& d = w.gdp;
            const int64_t in_rows = gs.conv_cols() + gs.out_cols();
            if (!projection(b + "gdp_in", in_rows, E, reads, d.in, err) || !projection(b + "gdp_out", E, gs.out_cols(), reads, d.out, err) ||
                !bf16(b + "gdp_ab", (int64_t) gs.heads * (1 + gs.n), E, reads, d.ab, err) ||
                !(d.conv = S("gdp_conv", (uint64_t) gs.conv_cols() * gs.conv)) || !(d.a_log = S("gdp_a_log", (uint64_t) gs.heads)) ||
                !(d.dt_bias = S("gdp_dt_bias", (uint64_t) gs.heads)) || !(d.norm = S("gdp_norm", (uint64_t) gs.out_cols())))
                return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm", (uint64_t) E)) || !ports(b, "ffn", reads, w.ffn, err) ||
                !(w.moe.read = S("moe_read", kStreams)) || !moe(b, w.b.moe, reads, w.moe, err))
                return fail(err);
        }
    }
    // the MTP block: drafts with --spec 2 or more
    if (g.mtp_layers > 0 && req.draft && req.spec >= 2) {
        MtpWeights& m = mtp_w_;
        const std::string b = "mtp.";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, reads, err); };
        if (!(m.enorm = S("enorm", (uint64_t) E)) || !(m.hnorm = S("hnorm", (uint64_t) E)) || !(m.norm = S("norm", (uint64_t) E)) ||
            !(m.attn_norm = S("attn_norm", (uint64_t) E)) || !(m.ffn_norm = S("ffn_norm", (uint64_t) E)) ||
            !projection(b + "eh_proj", E, 2 * E, reads, m.eh, err) || !sdsa(b, reads, m.sdsa, err) ||
            !moe(b, g.n_moe, reads, m.moe, err))
            return fail(err);
        mtp_ = true;
        drafts_ = std::min({req.spec - 1, g.mtp_depth, kMaxDrafts});
    }
    if (g.n_moe < 1) return fail("missing routed expert layers");
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the card's spare
    uint64_t vision_room = 0;
    if (req.vision) {
        if (!g.vision) return fail("--vision: the pack has no image encoder");
        if (!vis_.stage(pack_, fd_, err)) return fail("vision: " + err);
        vision_room = vis_.region_bytes();
        basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                          "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vision_room / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return fail("cannot read free GPU memory");
    reserve_mib_ = req.vram_reserve_mib > 0 ? req.vram_reserve_mib : 512;
    const uint64_t reserve = (uint64_t) reserve_mib_ * kMiB;
    // Size the prompt workspace and one copy of each distinct staged expert before filling the cache.
    uint64_t need = 0;
    uint64_t slot = 0;
    for (const auto& layer : pack_.experts) slot = std::max(slot, (layer.blob_bytes + 255) / 256 * 256);
    prompt_rows_ = want < kChunk ? kChunk / 2 : kChunk;
    const int larger = 2 * kChunk;
    if (core::exp_flag("m5_prefill") == larger && want >= larger && req.peer_devices.empty() &&
        req.sessions <= 1 && req.diag_tier_vram < 0 && !req.diag_tier_frozen) {
        const uint64_t fixed = reserve + vision_room + slot * g.n_expert;
        const uint64_t cap = (uint64_t) (g.n_moe + (mtp_ ? 1 : 0)) * g.n_expert;
        if (free_b > fixed && fits_larger_chunk(free_b - fixed, session_bytes(g, want, kv_, mtp_, kChunk),
                                               session_bytes(g, want, kv_, mtp_, larger), slot,
                                               req.expert_cache < 0 ? cap : std::min(cap, (uint64_t) req.expert_cache)))
            prompt_rows_ = larger;
    }
    for (;; prompt_rows_ /= 2) {
        need = session_bytes(g, want, kv_, mtp_, prompt_rows_) + vision_room;
        const int staged = std::min(g.n_expert, prompt_rows_ * g.n_used);
        if (need + reserve + slot * staged <= free_b) break;
        if (prompt_rows_ == kRows) return fail("insufficient device memory for the context and session");
    }
    ctx_ = want;
    experts_ = std::make_unique<TierExperts>();
    if (!experts_->open(pack_, req, g.n_moe + (mtp_ ? 1 : 0), prompt_rows_, free_b - need - reserve, err)) return fail(err);
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, %lld expert slots, %lld peer slots, context %lld, %s KV, %d drafts",
                      (double) weight_bytes_ / kGiB, (long long) experts_->slots(), (long long) experts_->peer_slots(), (long long) ctx_,
                      kv_ == KvFmt::Fp8 ? "fp8" : "int8", drafts_);
    basalt::log::info("basalt mistral5", "prompt chunk: %d rows", prompt_rows_);
    return {};
}

model::Result Mistral5Model::make_session(std::unique_ptr<model::ModelSession>& out) {
    if (session_made_) return {model::Status::Error, "mistral5: one session per loaded model"};
    std::string err;
    out = mistral5::make_session(*this, err);
    if (!out) return {model::Status::Error, err};
    session_made_ = true;
    return {};
}

} // namespace basalt::models::mistral5
