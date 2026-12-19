// A loaded Mistral 5 pack: dense weights in their stored format on the main card, mapped token embeddings,
// and MXFP4 routed experts in the device cache or mapped RAM.
#pragma once

#include "basalt/core/direct_upload.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int64_t kDefaultContext = 32768;
/// Rows of a prompt chunk on the prompt path.
constexpr int kChunk = 1024;
/// MTP drafts after an anchor at most (the pack's depth caps it).
constexpr int kMaxDrafts = 3;

enum WeightType : int { F32 = 0, Q8_0 = 8, Q6_K = 14, BF16 = 30, MXFP8 = 46 };

/// A matrix [rows][K] on the card, in its stored weight format.
struct Projection {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
    int type = BF16;
};
/// A BF16 matrix [rows][K] on the card.
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// Residual stream coefficients: checkpoint logits or GGUF read, write and mixing weights.
struct Ports {
    const float *read = nullptr, *write = nullptr, *retain = nullptr;
};

struct SdsaWeights {
    Projection qkv, out, idx_q;
    Projection idx_kw;   ///< the indexer's key projection (kIdxDim rows), its head weights, zero rows to a multiple of 16
    const float *q_norm = nullptr, *q_norm_b = nullptr, *k_norm = nullptr, *k_norm_b = nullptr;
};
struct GdpWeights {
    Projection in, out;
    Bf16 ab;       ///< the decay inputs (heads) and the steps' betas (heads x n)
    const float *conv = nullptr, *a_log = nullptr, *dt_bias = nullptr, *norm = nullptr;
};
struct MoeWeights {
    int layer = -1;   ///< the experts' layer (the tier's index)
    const float *read = nullptr, *norm = nullptr, *bias = nullptr, *lat_norm = nullptr;
    Projection router, lat_down, lat_up;
    Projection sh_up, sh_down;
};
struct BlockWeights {
    Block b;
    int state = -1;   ///< the DeltaProduct's state index, or the sparse attention's cache index
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    Ports attn, ffn;
    GdpWeights gdp;
    SdsaWeights sdsa;
    Projection up, down;     ///< a dense MLP block's
    MoeWeights moe;   ///< layer -1: none
};
/// The MTP block: its input projection of [rms(embedding) | rms(hidden)], a sparse attention with BF16 caches, the
/// routed and shared experts, and its final norm before the model's head.
struct MtpWeights {
    const float *enorm = nullptr, *hnorm = nullptr, *norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    Projection eh;
    SdsaWeights sdsa;
    MoeWeights moe;
};

class TierExperts;

class Mistral5Model final : public model::LoadedModel {
public:
    Mistral5Model();
    ~Mistral5Model() override;
    model::Result open(const model::LoadRequest& req);
    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::vector<BlockWeights>& blocks() const { return blocks_; }
    const MtpWeights* mtp() const { return mtp_ ? &mtp_w_ : nullptr; }
    const void* embedding() const { return embd_dev_; }
    const void* embedding_host() const { return embd_host_; }   ///< null when the table is in VRAM
    int embedding_type() const { return embd_type_; }
    size_t embedding_row_bytes() const { return embd_row_bytes_; }
    const Projection& head() const { return head_; }
    const float* readout() const { return readout_; }
    const float* output_norm() const { return output_norm_; }
    KvFmt kv_fmt() const { return kv_; }
    int device() const { return device_; }
    const model::LoadRequest& flags() const { return flags_; }
    int drafts() const { return drafts_; }   ///< the MTP's drafts after an anchor (0: no drafting)
    TierExperts* experts() const { return experts_.get(); }
    uint64_t weight_bytes() const { return weight_bytes_; }
    ImageEncoder& encoder() const { return vis_; }

private:
    float* small(const std::string& name, uint64_t floats, core::DirectUploader& reads, std::string& err);
    bool projection(const std::string& name, int64_t rows, int64_t K, core::DirectUploader& reads, Projection& m, std::string& err);
    bool bf16(const std::string& name, int64_t rows, int64_t K, core::DirectUploader& reads, Bf16& m, std::string& err);
    bool ports(const std::string& b, const char* port, core::DirectUploader& reads, Ports& p, std::string& err);
    bool sdsa(const std::string& b, core::DirectUploader& reads, SdsaWeights& w, std::string& err);
    bool moe(const std::string& b, int layer, core::DirectUploader& reads, MoeWeights& w, std::string& err);
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<BlockWeights> blocks_;
    MtpWeights mtp_w_;
    bool mtp_ = false;
    int drafts_ = 0;
    std::vector<void*> dev_;
    void* embd_host_ = nullptr;
    void* embd_dev_ = nullptr;
    int embd_type_ = BF16;
    size_t embd_row_bytes_ = 0;
    Projection head_;
    float *readout_ = nullptr, *output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0;
    KvFmt kv_ = KvFmt::Fp8;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    int reserve_mib_ = 0;
    std::unique_ptr<TierExperts> experts_;
    mutable ImageEncoder vis_;
    bool session_made_ = false;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err);
/// The device bytes a session takes for `context` positions beside the weights: its caches, its states and its scratch.
uint64_t session_bytes(const Geometry& g, int64_t context, KvFmt kv, bool mtp);

}  // namespace basalt::models::mistral5
