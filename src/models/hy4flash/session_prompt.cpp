#include "models/hy4flash/session_prompt.hpp"
#include "models/hy4flash/decode_experts.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace basalt::models::hy4flash {
namespace {
constexpr int kMinPrompt = 192;
constexpr int kMaxPrompt = 16384;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
}

size_t Session::Rows::layout(const Geometry& g,int n,uint8_t* arena) {
    size_t bytes=0;
    auto take=[&](auto& result,size_t count) {
        using Ptr=std::remove_reference_t<decltype(result)>;
        if (arena) result=reinterpret_cast<Ptr>(arena+bytes);
        bytes+=(count*sizeof(*result)+255)&~size_t(255);
    };
    const size_t e=(size_t)n*g.n_embd, l=(size_t)n*g.n_latent, pairs=(size_t)n*g.n_used;
    take(x,4*e); take(other,4*e); take(xn,e); take(cur,e); take(out,e);
    take(coef,(size_t)n*kernels::kHcCoef); take(hcwork,kernels::hc_plain_workspace_floats(n));
    take(lat,l); take(lat_out,l); take(route_log,(size_t)n*g.n_expert); take(route_weights,pairs);
    take(parts,pairs*g.n_latent); take(ids,pairs); take(combine_map,pairs);
    return bytes;
}

void Session::Prompt::open(int requested) {
    auto& m=s.m_;
    auto& cache=m.cache();
    const int cap=m.flags().prefill_chunk_limit;
    int n=std::min(requested,cap>0?cap:kMaxPrompt);
    if (n<kMinPrompt || !s.dense_ || !s.cache_valid_) return;
    if (auto r=s.prepare(); !r.ok()) throw std::runtime_error(r.message);
    core::detail::HostMemory mem;
    if (!core::detail::host_available_memory(mem)) {
        log::warn("basalt hy4flash","RAM availability unknown, using %d rows",Rmax);
        return;
    }
    const uint64_t reserve=std::max<uint64_t>(8ull<<30,platform::ram_reserve())+(512ull<<20);
    size_t free=0,total=0;
    check(cudaMemGetInfo(&free,&total));
    const size_t keep=(size_t)std::max(1024,m.flags().vram_reserve_mib)<<20;
    const size_t spare=free>keep+(64ull<<20)?free-keep-(64ull<<20):0;
    if (mem.available<reserve) {
        log::warn("basalt hy4flash","insufficient prompt RAM, using %d rows",Rmax);
        return;
    }
    for (;n>=kMinPrompt;n=(n+1)/2) {
        const size_t group=PromptExperts::bytes(m,n);
        if (!group) break;
        const size_t bytes=rows.layout(s.g_,n,nullptr)+group;
        int first=-1;
        if (bytes<=spare) {
            auto rc=cudaMalloc(&arena,bytes);
            if (rc==cudaErrorMemoryAllocation) { cudaGetLastError(); continue; }
            check(rc);
        } else {
            if ((size_t)cache.bytes()<bytes) continue;
            first=(int)cache.slots_within(cache.bytes()-bytes);
            const size_t saved=cache.bytes()-cache.bytes_of(first);
            if (mem.available<reserve+saved+core::pin_tracking_bytes(saved)) continue;
            auto rc=cudaMallocHost(&backup,saved);
            if (rc==cudaErrorMemoryAllocation) { cudaGetLastError(); continue; }
            check(rc);
            auto* borrowed=cache.device_slot(first);
            s.mx(backup,borrowed,saved,cudaMemcpyDeviceToHost);
            s.sync();
            arena=borrowed;
            loan=saved;
        }
        const size_t offset=rows.layout(s.g_,n,arena);
        experts=std::make_unique<PromptExperts>(m,n,arena+offset,s.st_,first,backup,s.stable_decode_?nullptr:s.decode_.get());
        prefill::mmq::iota(rows.combine_map,(int64_t)n*s.g_.n_used,s.st_);
        capacity=n;
        log::info("basalt hy4flash","prompt %d rows, %.1f MiB workspace, %.1f MiB borrowed",
                  n,bytes/1048576.,loan/1048576.);
        return;
    }
    log::warn("basalt hy4flash","prompt workspace unavailable, using %d rows",Rmax);
}

void Session::Prompt::close() {
    experts.reset();
    if (loan) {
        s.cache_valid_=false;
        s.mx(arena,backup,loan,cudaMemcpyHostToDevice);
        s.sync();
        s.cache_valid_=true;
        loan=0;
        arena=nullptr;
    }
    if (backup) { check(cudaFreeHost(backup)); backup=nullptr; }
    if (arena) { check(cudaFree(arena)); arena=nullptr; }
    capacity=0;
}

Session::Prompt::~Prompt() {
    try { close(); }
    catch (const std::exception& e) {
        log::error("basalt hy4flash","prompt cleanup: %s",e.what());
        if (backup) cudaFreeHost(backup);
    }
}

void Session::prefill(const model::PrefillRequest& r,const ImageRows* image) {
    if (!r.n_tokens || (r.stop && r.stop())) return;
    if (decode_) decode_->finish_pending();
    Prompt prompt(*this,r);
    prompt.open(r.n_tokens);
    for (int at=0;at<r.n_tokens;) {
        if (r.stop && r.stop()) break;
        prompt.offset=at;
        const int left=r.n_tokens-at;
        // Stop borrowing before a short tail re-enters the resident expert path.
        if (prompt.capacity && left<kMinPrompt) prompt.close();
        const int n=std::min(left,prompt.capacity?prompt.capacity:Rmax);
        Prompt* current=prompt.capacity?&prompt:nullptr;
        if (image) {
            const ImageRows part{image->rows+(size_t)at*g_.n_embd,image->rope_start,image->nx,at};
            run(nullptr,n,r.pos+at,false,&part,current);
        } else {
            run(r.tokens+at,n,r.pos+at,false,nullptr,current);
        }
        at+=n;
        if (r.progress) r.progress(at);
        core::progress_beat();
    }
    prompt.close();
}
} // namespace basalt::models::hy4flash
