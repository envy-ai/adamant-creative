#pragma once
#include "basalt/core/expert_cache.hpp"
#include "basalt/kernels/mxfp4_experts.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/model/adapter.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/placement.hpp"
#include <cuda_runtime.h>
#include <memory>

namespace basalt::models::mistral5 {

// Fixed-address VRAM homes and a staging arena for selected experts from mapped RAM.
class TierExperts {
public:
    ~TierExperts();
    bool open(const Pack& pack, const model::LoadRequest& req, int layers, int rows, uint64_t room, std::string& err);
    bool prepare(int layer, const int32_t* ids, int pairs, cudaStream_t stream, std::string& err);
    const uint8_t* const* pointers() const { return pointers_; }
    const kernels::Mxfp4Group* groups() const { return groups_; }
    int group_count() const { return group_count_; }
    int64_t slots() const { return cache_.slots(); }
    int64_t peer_slots() const { return peer_cache_.slots(); }
    int64_t hits() const { return hits_; }
    int64_t lookups() const { return lookups_; }
    uint64_t staging_bytes() const { return (uint64_t) staging_slots_ * slot_bytes_; }

private:
    const uint8_t* blob(int layer, int expert) const;
    bool fill_profile(const std::string& path, std::string& err);
    bool open_peer(const model::LoadRequest& req, std::string& err);
    const Pack* pack_ = nullptr;
    platform::MappedFile view_;
    core::ExpertCache cache_;
    core::ExpertCache peer_cache_;
    int main_device_ = 0, peer_device_ = -1;
    std::string error_;
    int layers_ = 0, max_pairs_ = 0, staging_slots_ = 0;
    size_t slot_bytes_ = 0;
    uint8_t* staging_ = nullptr;
    const uint8_t** pointers_ = nullptr;
    int32_t* host_ids_ = nullptr;
    const uint8_t** host_ptrs_ = nullptr;
    kernels::Mxfp4Group *groups_ = nullptr, *host_groups_ = nullptr;
    int group_count_ = 0;
    int64_t hits_ = 0, lookups_ = 0;
    std::vector<LayerUsage> usage_;
    int pending_layer_ = -1;
    LayerUsage::Swap pending_;
    bool frozen_ = false;
};

} // namespace basalt::models::mistral5
