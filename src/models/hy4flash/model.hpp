#pragma once
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "models/hy4flash/pack.hpp"
#include "models/hy4flash/vision_encoder.hpp"

namespace basalt::models::hy4flash {
// IDs are stored in conversation checkpoints. ID 4 holds the vision position records.
enum class KvFormat : int { Invalid=0, Fp8=1, F32=2, Fp16=3, Rot8=5, Rot4=6 };
KvFormat parse_kv(const std::string& name);
struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    std::vector<uint64_t> shape;
};
class Hy4Model final : public model::LoadedModel {
public:
    ~Hy4Model() override;
    model::Result open(const model::LoadRequest& req);
    model::Result make_session(std::unique_ptr<model::ModelSession>& out) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    const Geometry& geo() const { return pack_.geo; }
    const DevTensor& tensor(const std::string& name) const;
    const DevTensor& tensor(int layer, const char* suffix) const;
    const Pack& pack() const { return pack_; }
    const model::LoadRequest& flags() const { return flags_; }
    bool embedding_row(int32_t token, float* out) const;
    const uint8_t* expert(int layer, int expert) const;
    void advise(int layer, int expert) const;
    bool resident(int layer,int expert) const;
    // The caller has completed all copies and reads of the promoted expert before exchanging its RAM slot.
    void demote_to_ram(int layer, int old_expert, int new_expert, const uint8_t* saved);
    bool ram_pinned() const { return all_pinned_; }
    bool pinned(int layer,int e) const;
    uint64_t ram_bytes() const { return ram_bytes_; }
    const kernels::cpu::NativeFmt& format(int layer) const { return formats_.at(layer); }
    core::ExpertCache& cache() { return cache_; }
    ngram::PleReader& engram_reader() { return engram_; }
    bool prepare_experts(std::string& err, uint64_t draft_bytes);
    bool fp32() const { return kv_==KvFormat::F32; }
    KvFormat kv_format(bool local) const { return local && !fp32()?KvFormat::Fp16:kv_; }
    bool packed_kv() const { return kv_==KvFormat::Fp8 || kv_==KvFormat::Rot8 || kv_==KvFormat::Rot4; }
    int rotation_bits() const { return kv_==KvFormat::Rot8?8:kv_==KvFormat::Rot4?4:0; }
    size_t kv_row_bytes(bool local) const;
    const float* directions() const { return directions_; }
    ImageEncoder& encoder() { return encoder_; }
private:
    bool prepare_ram(const std::vector<std::pair<int32_t,int32_t>>& rank, std::string& err, uint64_t draft_bytes);
    KvFormat kv_ = KvFormat::Fp16;
    Pack pack_;
    ImageEncoder encoder_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::map<std::string, DevTensor> dev_;
    platform::MappedFile map_;
    uint8_t* ram_ = nullptr;
    uint64_t ram_bytes_ = 0;
    std::vector<uint64_t> ram_offsets_;
    core::RamPin pin_;
    bool all_pinned_ = false;
    core::ExpertCache cache_;
    ngram::PleReader engram_;
    std::vector<kernels::cpu::NativeFmt> formats_;
    float* directions_ = nullptr;
    int64_t context_ = 0;
    bool session_made_ = false;
};
std::unique_ptr<model::ModelSession> make_session(Hy4Model& model);
}  // namespace basalt::models::hy4flash
