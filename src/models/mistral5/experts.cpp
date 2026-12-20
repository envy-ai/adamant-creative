#include "models/mistral5/experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/core/on_device.hpp"
#include <algorithm>
#include <array>

namespace basalt::models::mistral5 {

TierExperts::~TierExperts() {
    if (peer_device_ >= 0) {
        core::OnDevice on(peer_device_);
        peer_cache_.close();
    }
    if (staging_) cudaFree(staging_);
    if (pointers_) cudaFree(pointers_);
    if (host_ids_) cudaFreeHost(host_ids_);
    if (host_ptrs_) cudaFreeHost(host_ptrs_);
    if (groups_) cudaFree(groups_);
    if (host_groups_) cudaFreeHost(host_groups_);
}

const uint8_t* TierExperts::blob(int layer, int expert) const {
    const auto& e = pack_->experts[layer];
    return view_.data() + e.offset + (size_t) expert * e.blob_bytes;
}

bool TierExperts::open(const Pack& pack, const model::LoadRequest& req, int layers, int rows, uint64_t room, std::string& err) {
    if (cudaGetDevice(&main_device_) != cudaSuccess) { err = "cannot find the main card"; return false; }
    pack_ = &pack;
    layers_ = layers;
    max_pairs_ = rows * pack.geo.n_used;
    staging_slots_ = std::min(max_pairs_, pack.geo.n_expert);
    frozen_ = req.diag_tier_frozen;
    auto mapped = platform::MappedFile::open_ro(pack.experts_range.path, &err,
                                                {pack.experts_range.offset, pack.experts_range.bytes, false});
    if (!mapped) return false;
    view_ = std::move(*mapped);
    for (int l = 0; l < layers_; ++l) {
        const auto& e = pack.experts[l];
        if (e.offset > view_.size() || e.blob_bytes > (view_.size() - e.offset) / pack.geo.n_expert) {
            err = "expert layer is outside the pack";
            return false;
        }
        slot_bytes_ = std::max(slot_bytes_, (size_t) ((e.blob_bytes + 255) / 256 * 256));
    }
    if (!slot_bytes_ || staging_bytes() > room) {
        err = "no device memory for routed expert staging";
        return false;
    }
    if (cudaMalloc(&staging_, staging_bytes()) != cudaSuccess ||
        cudaMalloc(&groups_, max_pairs_ * sizeof(*groups_)) != cudaSuccess ||
        cudaHostAlloc(&host_groups_, max_pairs_ * sizeof(*host_groups_), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&pointers_, kRows * pack.geo.n_used * sizeof(*pointers_)) != cudaSuccess ||
        cudaHostAlloc(&host_ids_, max_pairs_ * sizeof(*host_ids_), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&host_ptrs_, max_pairs_ * sizeof(*host_ptrs_), cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot allocate routed expert staging";
        return false;
    }
    const int64_t max_slots = (int64_t) layers_ * pack.geo.n_expert;
    int64_t slots = std::min<int64_t>(max_slots, (room - staging_bytes()) / slot_bytes_);
    if (req.expert_cache >= 0) slots = std::min<int64_t>(slots, req.expert_cache);
    if (req.diag_tier_vram >= 0) slots = std::min<int64_t>(slots, (int64_t) req.diag_tier_vram * layers_);
    if (slots > 0) {
        cache_.set_per_layer_admission(true);
        if (!cache_.open(slots, layers_, pack.geo.n_expert, slot_bytes_, err)) return false;
    }
    if (!open_peer(req, err)) return false;
    if (core::exp_flag("m5_adapt") == 1 && !frozen_ && req.peer_devices.empty() && req.sessions <= 1 &&
        cache_.valid() && slots < max_slots) {
        usage_.resize((size_t) layers_);
        for (auto& u : usage_) u.cold = req.expert_profile.empty();
        log::info("basalt mistral5", "adaptive expert cache: %lld slots", (long long) slots);
    }
    if ((cache_.valid() || peer_cache_.valid()) && (!req.expert_profile.empty() || peer_cache_.valid()))
        return fill_profile(req.expert_profile, err);
    return true;
}

bool TierExperts::open_peer(const model::LoadRequest& req, std::string& err) {
    if (req.peer_devices.empty()) return true;
    peer_device_ = req.peer_devices.front();
    if (peer_device_ == main_device_) { err = "expert peer is the main card"; return false; }
    core::OnDevice peer(peer_device_);
    int selected = -1;
    size_t free = 0, total = 0;
    if (cudaGetDevice(&selected) != cudaSuccess || selected != peer_device_ || cudaMemGetInfo(&free, &total) != cudaSuccess) {
        err = "cannot query the expert peer";
        return false;
    }
    const uint64_t reserve = (uint64_t) std::max(req.peer_reserve_mib, 0) << 20;
    const int64_t remaining_slots = (int64_t) layers_ * pack_->geo.n_expert - cache_.slots();
    const int64_t slots = free > reserve ? std::min<int64_t>(remaining_slots, (free - reserve) / slot_bytes_) : 0;
    if (slots <= 0) return true;
    peer_cache_.set_per_layer_admission(true);
    return peer_cache_.open(slots, layers_, pack_->geo.n_expert, slot_bytes_, err);
}

bool TierExperts::fill_profile(const std::string& path, std::string& err) {
    std::vector<std::pair<int32_t, int32_t>> rank;
    int64_t slots = 0;
    if (!path.empty()) {
        if (!core::read_expert_profile(core::FileRange(path), pack_->experts.size(), pack_->geo.n_expert, rank, slots, err)) return false;
    } else {
        for (int expert = 0; expert < pack_->geo.n_expert; ++expert)
            for (int layer = 0; layer < layers_; ++layer) rank.emplace_back(layer, expert);
    }
    for (const auto& [layer, expert] : rank) {
        if (layer >= layers_) continue;
        const int32_t slot = cache_.admit(layer, expert);
        if (slot >= 0 && !cache_.fill_slot_blocking(slot, blob(layer, expert), err, pack_->experts[layer].blob_bytes)) return false;
        core::progress_beat();
    }
    if (peer_cache_.valid()) {
        core::OnDevice peer(peer_device_);
        for (const auto& [layer, expert] : rank) {
            if (layer >= layers_ || cache_.slot_of(layer, expert) >= 0) continue;
            const int32_t slot = peer_cache_.admit(layer, expert);
            if (slot >= 0 && !peer_cache_.fill_slot_blocking(slot, blob(layer, expert), err, pack_->experts[layer].blob_bytes)) return false;
            core::progress_beat();
        }
    }
    return true;
}

bool TierExperts::prepare(int layer, const int32_t* ids, int pairs, cudaStream_t stream, std::string& err) {
    if (!error_.empty()) { err = error_; return false; }
    if (layer < 0 || layer >= layers_ || pairs < 1 || pairs > max_pairs_) {
        err = "invalid routed expert batch";
        return false;
    }
    if (cudaMemcpyAsync(host_ids_, ids, pairs * sizeof(*ids), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "cannot read routed expert choices";
        if (pending_layer_ >= 0) error_ = err;
        return false;
    }
    // The previous slot copy precedes this stream's read of the next router choices.
    if (pending_layer_ >= 0) {
        cache_.replace(pending_layer_, pending_.out, pending_.in);
        pending_layer_ = -1;
    }
    std::array<const uint8_t*, 512> selected{};
    std::array<bool, 512> cached{};
    int staged = 0;
    const size_t bytes = pack_->experts[layer].blob_bytes;
    LayerUsage::Swap promote;
    if (!usage_.empty()) {
        auto& u = usage_[(size_t) layer];
        const auto& g = pack_->geo;
        if (!u.observe(host_ids_, pairs, g.n_expert, g.n_used)) {
            err = "routed expert id outside the pack";
            return false;
        }
        if (u.cold && pairs > kRows * g.n_used) {
            for (int e : u.hottest(g.n_expert)) {
                const int32_t slot = cache_.admit(layer, e);
                if (slot < 0) break;
                if (!cache_.fill_slot(slot, blob(layer, e), stream, err, bytes)) { error_ = err; return false; }
                cached[e] = true;   // admitted here, so the first use is a miss
            }
        } else if (pairs <= kRows * g.n_used) {
            promote = u.promotion(g.n_expert, [&](int e) { return cache_.slot_of(layer, e) >= 0; });
        }
        u.cold = false;
    }
    for (int p = 0; p < pairs; ++p) {
        const int e = host_ids_[p];
        if (e < 0 || e >= pack_->geo.n_expert) {
            err = "routed expert id outside the pack";
            return false;
        }
        ++lookups_;
        if (selected[e]) {
            hits_ += cached[e];
            host_ptrs_[p] = selected[e];
            continue;
        }
        const int32_t resident = cache_.slot_of(layer, e);
        if (resident >= 0) {
            if (!cached[e]) ++hits_;
            selected[e] = cache_.device_slot(resident);
            cached[e] = true;
        } else {
            const int32_t peer_slot = peer_cache_.slot_of(layer, e);
            const int32_t slot = peer_slot < 0 && cache_.valid() && !frozen_ ? cache_.admit(layer, e) : -1;
            if (slot >= 0) {
                if (!cache_.fill_slot(slot, blob(layer, e), stream, err, bytes)) { error_ = err; return false; }
                selected[e] = cache_.device_slot(slot);
                cached[e] = true;
            } else if (promote.in == e) {
                const int32_t victim = cache_.slot_of(layer, promote.out);
                if (!cache_.fill_slot(victim, blob(layer, e), stream, err, bytes)) { error_ = err; return false; }
                selected[e] = cache_.device_slot(victim);
                cached[e] = true;
                pending_layer_ = layer;
                pending_ = promote;
            } else {
                uint8_t* dest = staging_ + (size_t) staged++ * slot_bytes_;
                const cudaError_t copied = peer_slot >= 0
                    ? cudaMemcpyPeerAsync(dest, main_device_, peer_cache_.device_slot(peer_slot), peer_device_, bytes, stream)
                    : cudaMemcpyAsync(dest, blob(layer, e), bytes, cudaMemcpyHostToDevice, stream);
                if (copied != cudaSuccess) {
                    err = "cannot stage routed expert";
                    error_ = err;
                    return false;
                }
                selected[e] = dest;
            }
        }
        host_ptrs_[p] = selected[e];
    }
    group_count_ = pairs > kRows * pack_->geo.n_used ? kernels::group_mxfp4(host_ids_, host_ptrs_, pairs, host_groups_) : 0;
    const auto sent = group_count_ > 0
        ? cudaMemcpyAsync(groups_, host_groups_, group_count_ * sizeof(*groups_), cudaMemcpyHostToDevice, stream)
        : cudaMemcpyAsync(pointers_, host_ptrs_, pairs * sizeof(*host_ptrs_), cudaMemcpyHostToDevice, stream);
    if (sent != cudaSuccess) {
        err = "cannot stage routed expert pointers";
        return false;
    }
    core::progress_beat();
    return true;
}

} // namespace basalt::models::mistral5
