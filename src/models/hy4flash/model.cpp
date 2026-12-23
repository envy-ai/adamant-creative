#include "models/hy4flash/model.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "basalt/artifact/dequant.hpp"
#include "basalt/core/direct_upload.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
bool trunk_tensor(const TensorRef& t, int layers) {
    if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") return false;
    if (t.name.find("_exps.weight") != std::string::npos) return false;
    if (t.name.rfind("blk.", 0) == 0 && std::stoi(t.name.substr(4)) >= layers) return false;
    return true;
}
void validate_weights(const Pack& pack) {
    const Geometry& g=pack.geo;
    auto matrix=[&](const std::string& n,std::initializer_list<uint64_t> shape,int type=-1) {
        const TensorRef* t=pack.find(n);
        require(t && t->shape==std::vector<uint64_t>(shape) && (type<0 || t->type==type),"invalid tensor "+n);
        uint64_t rows=1;
        for (size_t i=1;i<t->shape.size();++i) rows*=t->shape[i];
        const int ni=(int)t->shape[0];
        const uint64_t want=t->type==0?(uint64_t)ni*rows*4:t->type==30?(uint64_t)ni*rows*2:
            kernels::native_mmvq_weight_bytes(t->type,ni,(int)rows);
        require(t->bytes==want,"invalid tensor byte count "+n);
    };
    const uint64_t E=g.n_embd,L=g.n_latent,F=g.n_ff_exp,Q=g.q_lora;
    matrix("token_embd.weight",{E,(uint64_t)g.n_vocab},8);
    matrix("output.weight",{E,(uint64_t)g.n_vocab});
    matrix("output_norm.weight",{E},0);
    matrix("output_hc_fn.weight",{4*E,4},0);
    matrix("output_hc_base.weight",{4},0);
    matrix("output_hc_scale.weight",{1},0);
    for (int l=0;l<g.n_layers;++l) {
        const std::string prefix="blk."+std::to_string(l)+".";
        auto w=[&](const char* n,std::initializer_list<uint64_t> sh,int t=-1) { matrix(prefix+n,sh,t); };
        const uint64_t H=g.heads[l],V=H*g.v_dim,D=g.idx_dim;
        for (const char* n:{"attn_norm.weight","post_attention_norm.weight","ffn_norm.weight","post_ffw_norm.weight"}) w(n,{E},0);
        for (const char* n:{"hc_attn_fn.weight","hc_ffn_fn.weight"}) w(n,{4*E,8},0);
        for (const char* n:{"hc_attn_base.weight","hc_ffn_base.weight"}) w(n,{8},0);
        for (const char* n:{"hc_attn_scale.weight","hc_ffn_scale.weight"}) w(n,{2},0);
        w("attn_q_a.weight",{E,Q}); w("attn_q_a_norm.weight",{Q},0);
        w("attn_q_b.weight",{Q,H*g.qk_dim}); w("attn_kv_a_mqa.weight",{E,(uint64_t)(g.kv_lora+g.rope_dim)});
        w("attn_kv_a_norm.weight",{(uint64_t)g.kv_lora},0);
        w("attn_k_b.weight",{(uint64_t)(g.qk_dim-g.rope_dim),(uint64_t)g.kv_lora,H},8);
        w("attn_v_b.weight",{(uint64_t)g.kv_lora,(uint64_t)g.v_dim,H},8);
        w("attn_gate.weight",{E,V}); w("attn_output.weight",{V,E}); w("attn_sinks.weight",{H},0);
        if (!g.swa[l]) {
            w("indexer.attn_k.weight",{E,D}); w("indexer.k_norm.weight",{D},0);
            w("indexer_compressor_value.weight",{D,D}); w("indexer_compressor_gate.weight",{D,D});
            w("indexer_compressor_ape.weight",{D,(uint64_t)g.idx_pool},0); w("indexer_compressor_norm.weight",{D},0);
            w("indexer.attn_q_b.weight",{Q,D*g.idx_heads}); w("indexer.proj.weight",{E,(uint64_t)g.idx_heads},0);
        }
        if (l<g.n_dense) {
            w("ffn_gate.weight",{E,(uint64_t)g.n_ff}); w("ffn_up.weight",{E,(uint64_t)g.n_ff}); w("ffn_down.weight",{(uint64_t)g.n_ff,E});
        } else {
            w("ffn_gate_inp.weight",{E,(uint64_t)g.n_expert}); w("exp_probs_b.bias",{(uint64_t)g.n_expert},0);
            w("ffn_routed_down.weight",{E,L}); w("ffn_routed_up.weight",{L,E});
            w("ffn_gate_shexp.weight",{E,F}); w("ffn_up_shexp.weight",{E,F}); w("ffn_down_shexp.weight",{F,E});
        }
    }
    const EngramInfo& en=pack.engram;
    for (int l:en.layers) {
        const std::string p="blk."+std::to_string(l)+".";
        matrix(p+"engram_lookup_norm.weight",{(uint64_t)en.row_values,(uint64_t)en.n_cols()},0);
        matrix(p+"engram_kv.weight",{(uint64_t)en.row_values*en.n_cols(),5*E});
        matrix(p+"engram_kv_b.weight",{E,5},0); matrix(p+"engram_gate.weight",{E,4},0);
        matrix(p+"engram_hc_scale.weight",{E,4},0); matrix(p+"engram_pre_gamma.weight",{E},0);
    }
}

}
KvFormat parse_kv(const std::string& name) {
    if (name.empty() || name=="fp16") return KvFormat::Fp16;
    if (name=="fp8") return KvFormat::Fp8;
    if (name=="f32") return KvFormat::F32;
    if (name=="int8-convrot") return KvFormat::Rot8;
    if (name=="int4-convrot") return KvFormat::Rot4;
    return KvFormat::Invalid;
}

size_t Hy4Model::kv_row_bytes(bool local) const {
    switch (kv_format(local)) {
        case KvFormat::Fp8: return kFp8RowBytes;
        case KvFormat::Rot8: return kRot8RowBytes;
        case KvFormat::Rot4: return kRot4RowBytes;
        case KvFormat::Fp16: return (geo().kv_lora+geo().rope_dim)*sizeof(uint16_t);
        case KvFormat::F32: return (geo().kv_lora+geo().rope_dim)*sizeof(float);
        default: throw std::invalid_argument("unknown Hy4 KV format");
    }
}

Hy4Model::~Hy4Model() {
    for (auto& [name, t] : dev_) cudaFree(t.ptr);
    if (directions_) cudaFree(directions_);
    if (ram_) core::unpin_ram(ram_,pin_);
    platform::free_aligned(ram_);
}
const DevTensor& Hy4Model::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    if (it == dev_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}
const DevTensor& Hy4Model::tensor(int layer, const char* suffix) const {
    return tensor("blk." + std::to_string(layer) + "." + suffix);
}
model::Result Hy4Model::open(const model::LoadRequest& req) {
    try {
        std::string err;
        require(req.paths.size() == 1 && req.sessions <= 1 && req.peer_devices.empty() && req.spec >= 0 && req.spec <= 8,
                "one card, one session and a maximum window of eight tokens required");
        if (!open_pack(req.paths[0], pack_, err)) throw std::runtime_error(err);
        require(req.expert_spill_cache.empty() &&
                req.diag_tier_ram < 0 && req.diag_tier_vram < 0 && req.drafter_device < 0 && req.diag_dump.empty(),
                "unsupported expert migration, diagnostic or drafting option");
        require(!req.vision || !pack_.vision.empty(), "--vision needs a vision/mmproj section");
        kv_=parse_kv(req.kv);
        require(kv_!=KvFormat::Invalid,"unknown Hy4 KV format");
        flags_ = req;
        const Geometry& g = geo();
        context_ = req.max_context > 0 ? req.max_context : 8192;
        require(context_ <= g.context_length && context_ <= INT32_MAX, "context exceeds model limit");
        validate_weights(pack_);
        formats_.resize(g.n_layers);
        uint64_t total_weights = 0;
        for (const auto& [name, t] : pack_.tensors) if (trunk_tensor(t, g.n_layers)) total_weights += t.bytes;
        for (int l = g.n_dense; l < g.n_layers; ++l) {
            const auto& e = pack_.experts[l];
            if (!kernels::cpu::native_fmt(e.gu_type, e.d_type, g.n_latent, g.n_ff_exp, formats_[l], err, g.clamp_exp[l]))
                throw std::runtime_error(err);
            require(formats_[l].bytes == e.blob_bytes && e.offset <= pack_.experts_range.bytes &&
                    e.blob_bytes <= (pack_.experts_range.bytes-e.offset)/g.n_expert, "invalid expert blob layout");
        }
        auto map = platform::MappedFile::open_ro(req.paths[0], &err);
        if (!map) throw std::runtime_error(err);
        map_ = std::move(*map);
        const EngramInfo& en = pack_.engram;
        require(en.present && !en.layers.empty(), "missing Engram table");
        if (!engram_.open(req.paths[0], en.file_offset, en.rows, 256, 1ull << 20, err, en.row_bytes))
            throw std::runtime_error(err);
        int device = 0;
        check(cudaGetDevice(&device));
        const std::string target = core::LoadProgress::cuda(device);
        core::LoadProgress::announce_total(total_weights);
        core::LoadProgress::plan(target, total_weights);
        core::LoadProgress progress(target, total_weights);
        core::DirectUploader uploader;
        for (const auto& [name,t] : pack_.tensors) {
            if (!trunk_tensor(t,g.n_layers)) continue;
            require(t.bytes && t.offset <= map_.size() && t.bytes <= map_.size()-t.offset, "out of bounds tensor " + name);
            auto& d = dev_[name]; d.type = t.type; d.shape = t.shape;
            check(cudaMalloc(&d.ptr, t.bytes));
            if (!uploader.upload(req.paths[0], t.offset, t.bytes, d.ptr, err))
                throw std::runtime_error("loading " + name + ": " + err);
            progress.add(t.bytes);
        }
        progress.finish();
        const bool ablate = pack_.file.find("ablation") != nullptr;
        require(ablate == (pack_.file.meta().get("ablation") != nullptr), "ablation metadata and section disagree");
        if (ablate) {
            std::vector<uint8_t> raw;
            if (!pack_.file.read("ablation",raw,err)) throw std::runtime_error(err);
            uint32_t dims[4]{};
            const size_t bytes=(size_t)(g.n_layers+1)*8*g.n_embd*sizeof(float);
            require(raw.size()==sizeof(dims)+bytes,"invalid ablation section size");
            std::memcpy(dims,raw.data(),sizeof(dims));
            require(dims[0]==(uint32_t)g.n_layers+1 && dims[1]==4 && dims[2]==2 && dims[3]==(uint32_t)g.n_embd,
                    "invalid ablation geometry");
            check(cudaMalloc((void**)&directions_,bytes));
            check(cudaMemcpy(directions_,raw.data()+sizeof(dims),bytes,cudaMemcpyHostToDevice));
        }
        log::info("basalt hy4flash","ablation %s", ablate ? "on" : "off");
        if (req.vision) {
            if (!encoder_.stage(pack_.vision,g.n_embd,err)) throw std::runtime_error("vision: " + err);
            log::info("basalt hy4flash","vision arena %.1f MiB",(double) encoder_.device_bytes()/1048576.0);
        }
        desc_.arch = "hy4flash"; desc_.n_layers = g.n_layers; desc_.n_embd = g.n_embd; desc_.n_vocab = g.n_vocab;
        desc_.n_expert = g.n_expert; desc_.n_expert_used = g.n_used; desc_.n_ff_exp = g.n_ff_exp;
        desc_.n_expert_shared = g.n_shared; desc_.context_length = g.context_length;
        for (const auto& e : pack_.experts) { desc_.expert_gate_up_type.push_back(e.gu_type); desc_.expert_down_type.push_back(e.d_type); }
        return {};
    } catch (const std::exception& e) { return {model::Status::Error, "hy4flash: " + std::string(e.what())}; }
}
bool Hy4Model::embedding_row(int32_t token, float* out) const {
    const auto* t = pack_.find("token_embd.weight");
    const size_t row = (size_t) geo().n_embd / 32 * 34;
    if (!t || t->type != 8 || token < 0 || token >= geo().n_vocab || t->offset > map_.size() ||
        (uint64_t)(token+1)*row > std::min(t->bytes,map_.size()-t->offset)) return false;
    const uint8_t* p = map_.data() + t->offset + (size_t)token * row;
    for (int b = 0; b < geo().n_embd/32; ++b) dequantize_q8_0(p+b*34, out+b*32);
    return true;
}
const uint8_t* Hy4Model::expert(int layer, int e) const {
    if (resident(layer,e)) return ram_+ram_offsets_[(size_t)layer*geo().n_expert+e];
    const auto& x = pack_.experts[layer];
    return map_.data() + pack_.experts_range.offset + x.offset + (uint64_t)e*x.blob_bytes;
}
bool Hy4Model::resident(int layer,int e) const {
    return ram_ && ram_offsets_[(size_t)layer*geo().n_expert+e] != UINT64_MAX;
}
bool Hy4Model::pinned(int layer, int e) const {
    if (!resident(layer,e)) return false;
    const auto offset = ram_offsets_[(size_t)layer*geo().n_expert+e];
    return offset < pin_.registered_bytes && pack_.experts[layer].blob_bytes <= pin_.registered_bytes-offset;
}
void Hy4Model::demote_to_ram(int layer, int old_expert, int new_expert, const uint8_t* saved) {
    auto& old = ram_offsets_[(size_t)layer*geo().n_expert+old_expert];
    auto& promoted = ram_offsets_[(size_t)layer*geo().n_expert+new_expert];
    if (old != UINT64_MAX || promoted == UINT64_MAX || !saved)
        throw std::runtime_error("invalid Hy4 expert RAM exchange");
    std::memcpy(ram_+promoted,saved,pack_.experts[layer].blob_bytes);
    old=promoted;
    promoted=UINT64_MAX;
}
void Hy4Model::advise(int layer, int e) const {
    if (resident(layer,e)) return;
    const auto& x = pack_.experts[layer];
    map_.prefetch(pack_.experts_range.offset + x.offset + (uint64_t)e*x.blob_bytes, x.blob_bytes);
}
bool Hy4Model::prepare_experts(std::string& err, uint64_t draft_bytes) {
    const Geometry& g = geo();
    size_t free = 0, total = 0, stride = 0;
    if (cudaMemGetInfo(&free,&total) != cudaSuccess) { err = "cannot size expert cache"; return false; }
    for (int l = g.n_dense; l < g.n_layers; ++l) stride = std::max(stride, (size_t)pack_.experts[l].blob_bytes);
    stride = (stride + 255) & ~size_t(255);
    size_t reserve = (size_t)std::max(1024, flags_.vram_reserve_mib) << 20;
    if (flags_.prefill_chunk_limit!=8 || flags_.expert_retention || flags_.expert_prefetch) {
        // Leave room for GPU page tables for registered host memory and MMQ stream-k scratch.
        size_t expert_bytes=0;
        for (int l=g.n_dense;l<g.n_layers;++l) expert_bytes+=pack_.experts[l].blob_bytes*g.n_expert;
        reserve+=expert_bytes/512+(64ull<<20);
    }
    if (flags_.expert_prefetch) reserve+=2*stride;
    size_t room = free > reserve ? free-reserve : 0;
    const int capacity = (g.n_layers-g.n_dense)*g.n_expert;
    const int limit = flags_.expert_cache > 0 ? std::min(flags_.expert_cache, capacity) : capacity;
    std::vector<std::pair<int32_t,int32_t>> rank;
    int64_t prof_slots = 0;
    const auto prof = flags_.expert_profile.empty() ? pack_.file.range("profile") : core::FileRange(flags_.expert_profile);
    if (!prof.empty()) {
        // Profile IDs count routed layers only. Both placement tiers use absolute block IDs.
        if (!core::read_expert_profile(prof,g.n_layers-g.n_dense,g.n_expert,rank,prof_slots,err)) return false;
        for (auto& pair : rank) pair.first += g.n_dense;
    }
    if (rank.empty()) {
        const int slots = (int)std::min<size_t>(limit, room/stride);
        cache_.set_per_layer_admission(true);
        if (slots && !cache_.open(slots,g.n_layers,g.n_expert,stride,err)) return false;
    } else {
        // A fixed ranking lets each slot hold exactly its expert, including mixed gate/down types.
        std::vector<int64_t> sizes;
        uint64_t upload_bytes = 0;
        for (const auto& entry : rank) {
            const uint64_t bytes = pack_.experts[entry.first].blob_bytes;
            const uint64_t aligned = (bytes + 255) & ~uint64_t(255);
            if (aligned > room || sizes.size() == (size_t)limit) break;
            sizes.push_back((int64_t)bytes);
            upload_bytes += bytes;
            room -= aligned;
        }
        if (!sizes.empty()) {
            if (!cache_.open_sized(sizes,g.n_layers,g.n_expert,err)) return false;
            core::LoadProgress progress("cuda0", upload_bytes, true);
            core::DirectUploader uploader;
            for (size_t i=0; i<sizes.size(); ++i) {
                const auto [l,e] = rank[i];
                const int32_t slot = cache_.admit(l,e);
                if (slot != (int32_t)i) { err="duplicate expert or inconsistent profile slot"; return false; }
                const auto& x = pack_.experts[l];
                if (!uploader.upload(pack_.file.path(),pack_.experts_range.offset+x.offset+(uint64_t)e*x.blob_bytes,
                                     x.blob_bytes,cache_.device_slot(slot),err)) return false;
                progress.add(x.blob_bytes);
            }
            progress.finish();
            log::info("basalt hy4flash","%zu expert slots, %llu bytes", sizes.size(), (unsigned long long)upload_bytes);
        }
    }
    return prepare_ram(rank,err,draft_bytes);
}
bool Hy4Model::prepare_ram(const std::vector<std::pair<int32_t,int32_t>>& ranked, std::string& err, uint64_t draft_bytes) {
    const auto& g=geo();
    core::detail::HostMemory mem;
    if (!core::detail::host_available_memory(mem)) { err="cannot size RAM experts"; return false; }
    core::RamGrid grid;
    grid.n_layers=g.n_layers; grid.n_expert=g.n_expert; grid.file_base=pack_.experts_range.offset;
    uint64_t wanted=0, largest=0;
    for (int l=0;l<g.n_layers;++l) {
        const auto& el=pack_.experts[l];
        grid.layer_offset.push_back(el.offset); grid.blob_bytes.push_back(el.blob_bytes);
        if (l<g.n_dense) continue;
        largest=std::max(largest,el.blob_bytes*(uint64_t)g.n_expert);
        for (int e=0;e<g.n_expert;++e) if (cache_.slot_of(l,e)<0) wanted+=el.blob_bytes;
    }
    const uint64_t reserve=std::max<uint64_t>(8ull<<30,platform::ram_reserve());
    uint64_t budget=core::ram_tier_room(mem.available,reserve+core::file_cache_keep(mem.available,reserve,false,wanted,{largest,0}),false);
    if (flags_.resident_budget) {
        if (draft_bytes>flags_.resident_budget) { err="draft experts exceed resident budget"; return false; }
        budget=std::min(budget,flags_.resident_budget-draft_bytes);
        if (budget<wanted) {
            const auto floor=core::file_cache_floor(wanted-budget,wanted,{largest,0});
            budget=std::min(budget,core::ram_tier_room(mem.available,reserve+floor,false));
        }
    }
    ram_offsets_.assign((size_t)g.n_layers*g.n_expert,UINT64_MAX);
    auto place=[&](int l,int e) {
        if (l<g.n_dense || l>=g.n_layers || e<0 || e>=g.n_expert || cache_.slot_of(l,e)>=0) return;
        auto& off=ram_offsets_[(size_t)l*g.n_expert+e];
        const uint64_t bytes=pack_.experts[l].blob_bytes;
        if (off==UINT64_MAX && bytes<=budget-ram_bytes_) { off=ram_bytes_; ram_bytes_+=bytes; }
    };
    if (wanted>budget) for (auto [l,e]:ranked) place(l,e);
    for (int e=0;e<g.n_expert;++e) for (int l=g.n_dense;l<g.n_layers;++l) place(l,e);
    if (ram_bytes_) {
        uint64_t offset=0;
        for (int l=g.n_dense;l<g.n_layers;++l) for (int e=0;e<g.n_expert;++e) {
            auto& off=ram_offsets_[(size_t)l*g.n_expert+e];
            if (off!=UINT64_MAX) { off=offset; offset+=pack_.experts[l].blob_bytes; }
        }
        ram_=core::alloc_ram(ram_bytes_);
        if (!ram_) { err="cannot allocate RAM expert tier"; return false; }
        const int fd=platform::open_fd_utf8(pack_.file.path());
        if (fd<0) { err="cannot open experts for direct loading"; return false; }
        core::LoadProgress progress("ram",ram_bytes_);
        core::RamLoad load;
        load.fd=fd; load.threads=8; load.progress=&progress;
        load.groups=core::ram_arena_runs(grid,ram_,ram_offsets_,UINT64_MAX,std::vector<uint8_t>(ram_offsets_.size(),0));
        core::RamLoadStats stats;
        const bool ok=core::read_ram_runs(load,stats,err);
        platform::close_fd(fd);
        if (!ok) return false;
        // Registration is optional. Never displace resident experts to pay for driver bookkeeping.
        if ((flags_.prefill_chunk_limit != 8 || flags_.expert_retention || flags_.expert_prefetch) &&
            core::detail::host_available_memory(mem) &&
            mem.available > reserve + core::file_cache_floor(wanted-ram_bytes_,wanted,{largest,0}) +
                            core::pin_tracking_bytes(ram_bytes_)) {
            pin_=core::pin_ram(ram_,ram_bytes_,0,{},false);
            all_pinned_=wanted==ram_bytes_ && pin_.registered_bytes==ram_bytes_;
            if (!pin_.registered_bytes) log::warn("basalt hy4flash","expert staging via host buffer: %s",pin_.refused.c_str());
        }
        progress.finish();
    }
    log::info("basalt hy4flash","expert RAM %.2f GiB, file %.2f GiB",(double)ram_bytes_/1073741824.0,
              (double)(wanted-ram_bytes_)/1073741824.0);
    return true;
}
model::Result Hy4Model::make_session(std::unique_ptr<model::ModelSession>& out) {
    if (session_made_) return {model::Status::Error, "hy4flash: one session supported"};
    try { out = hy4flash::make_session(*this); session_made_ = true; return {}; }
    catch (const std::exception& e) { return {model::Status::Error, "hy4flash: " + std::string(e.what())}; }
}
} // namespace basalt::models::hy4flash
