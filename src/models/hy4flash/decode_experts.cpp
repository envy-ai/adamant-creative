#include "models/hy4flash/decode_experts.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace basalt::models::hy4flash {
namespace {
namespace bk = kernels;
using Clock = std::chrono::steady_clock;
constexpr int kMaxRows = 8;
constexpr int kStageCount = 2;
constexpr int kHeatInterval = 8;
constexpr int kPromptTail = 128;
constexpr float kDecay = .98f;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

template <typename T>
struct Pinned {
    T* data = nullptr;
    void allocate(size_t count) {
        check(cudaHostAlloc(reinterpret_cast<void**>(&data), count*sizeof(T), cudaHostAllocDefault));
    }
    ~Pinned() { if (data) cudaFreeHost(data); }
    T& operator[](size_t i) { return data[i]; }
};

struct Routes {
    int count = 0;
    std::array<int, kMaxRows> token, dest;
};
} // namespace

struct DecodeExperts::Impl {
    Hy4Model& m;
    const Geometry& g;
    cudaStream_t stream, copy = nullptr;
    cudaEvent_t started = nullptr, copied = nullptr, consumed = nullptr, swapped = nullptr;
    const bool frozen, adaptive, prefetch;
    size_t blob_stride = 0, act_stride = 0;
    uint8_t* staged = nullptr;
    Pinned<uint8_t> victim;
    Pinned<int32_t> ids, starts, groups, tokens, destinations;
    Pinned<float> lat, cpu_parts;
    Pinned<uint64_t> pointers;
    std::vector<Routes> routes;
    std::vector<int> order, candidates;
    std::vector<bk::cpu::ExpertJobMulti> jobs;
    std::vector<uint8_t> acts;
    std::vector<float> heat;
    std::vector<int> age;
    std::vector<double> cpu_cost, cpu_tail;
    double copy_ms=0, bytes_per_ms=0, exchange_ms=0;
    size_t previous_bytes=0;
    struct Exchange {
        int layer = -1, old_expert = -1, promoted = -1;
        bool save_old = false;
    } pending;
    bool broken = false;
    uint64_t staged_bytes = 0, staged_rows = 0, swap_count = 0, swap_bytes = 0, cpu_rows = 0;
    double cpu_ms = 0, join_ms = 0, route_ms = 0, swap_wait_ms = 0;

    Impl(Hy4Model& model, cudaStream_t st)
        : m(model), g(model.geo()), stream(st),
          frozen(m.flags().diag_tier_frozen || core::exp_flag("hy4_fixed")),
          adaptive(!frozen && m.flags().expert_retention), prefetch(!frozen && m.flags().expert_prefetch) {
        const int cap = kMaxRows*g.n_used;
        try {
            ids.allocate(cap);
            starts.allocate(cap+1);
            groups.allocate(1);
            tokens.allocate(cap);
            destinations.allocate(cap);
            lat.allocate((size_t)kMaxRows*g.n_latent);
            cpu_parts.allocate((size_t)cap*g.n_latent);
            pointers.allocate(cap);
            routes.resize(g.n_expert);
            order.reserve(cap);
            candidates.reserve(cap);
            jobs.reserve(cap);
            for (int l=g.n_dense; l<g.n_layers; ++l) {
                blob_stride = std::max(blob_stride, (size_t)m.pack().experts[l].blob_bytes);
                act_stride = std::max(act_stride, m.format(l).act_bytes);
            }
            blob_stride = (blob_stride+255)&~size_t(255);
            acts.resize(kMaxRows*act_stride);
            if (adaptive || prefetch) {
                check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
                check(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
                check(cudaEventCreateWithFlags(&swapped, cudaEventDisableTiming));
            }
            if (prefetch) {
                check(cudaEventCreate(&started));
                check(cudaEventCreate(&copied));
                check(cudaMalloc(reinterpret_cast<void**>(&staged), kStageCount*blob_stride));
            }
            if (adaptive || prefetch) {
                cpu_cost.assign(g.n_layers, 0.0);
                cpu_tail.assign(g.n_layers, 0.0);
            }
            if (adaptive) {
                victim.allocate(blob_stride);
                heat.assign((size_t)g.n_layers*g.n_expert, 0.f);
                age.resize(g.n_layers);
                for (int l=g.n_dense;l<g.n_layers;++l) age[l]=l%kHeatInterval;
                for (int l=g.n_dense; l<g.n_layers; ++l)
                    for (int e=0; e<g.n_expert; ++e)
                        if (m.cache().slot_of(l,e)>=0) score(l,e)=1.5f;
            }
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }
    void release() noexcept {
        if (copy) cudaStreamSynchronize(copy);
        if (stream) cudaStreamSynchronize(stream);
        if (staged) cudaFree(staged);
        if (swapped) cudaEventDestroy(swapped);
        if (consumed) cudaEventDestroy(consumed);
        if (started) cudaEventDestroy(started);
        if (copied) cudaEventDestroy(copied);
        if (copy) cudaStreamDestroy(copy);
    }

    float& score(int layer, int expert) {
        return heat[(size_t)layer*g.n_expert+expert];
    }

    void observe(int layer, const int32_t* route_ids, int rows) {
        if (!adaptive) return;
        const int n = std::min(rows,kPromptTail);
        // Down-weight stale routing history and learn the most recent rows of this chunk.
        float factor = std::pow(kDecay,(float)n);
        for (int e=0; e<g.n_expert; ++e) score(layer,e)*=factor;
        float current=1.f;
        for (int t=rows-1; t>=rows-n; --t) {
            for (int j=0; j<g.n_used; ++j) {
                int e=route_ids[(size_t)t*g.n_used+j];
                if (e<0 || e>=g.n_expert) throw std::runtime_error("invalid Hy4 route");
                score(layer,e)+=current;
            }
            current*=kDecay;
        }
    }

    void group(int rows) {
        for (int e:order) routes[e].count=0;
        order.clear();
        for (int t=0; t<rows; ++t) for (int j=0; j<g.n_used; ++j) {
            int i=t*g.n_used+j, e=ids[i];
            if (e<0 || e>=g.n_expert || routes[e].count>=rows)
                throw std::runtime_error("invalid router selection");
            auto& r=routes[e];
            if (!r.count) order.push_back(e);
            r.token[r.count]=t;
            r.dest[r.count++]=i;
        }
    }

    void finish_pending() {
        if (broken) throw std::runtime_error("invalid Hy4 cache after failed exchange");
        if (pending.layer<0) return;
        const auto start=Clock::now();
        if (cudaEventSynchronize(swapped)!=cudaSuccess) {
            broken=true;
            throw std::runtime_error("Hy4 expert exchange did not complete");
        }
        try {
            if (pending.save_old)
                m.demote_to_ram(pending.layer,pending.old_expert,pending.promoted,victim.data);
            m.cache().replace(pending.layer,pending.old_expert,pending.promoted);
        } catch (...) {
            broken=true;
            throw;
        }
        pending={};
        ++swap_count;
        const double wait=elapsed_ms(start);
        swap_wait_ms+=wait;
        exchange_ms=swap_count>1?.95*exchange_ms+.05*wait:wait;
    }

    void maybe_swap(int layer) {
        if (!adaptive || !m.cache().valid()) return;
        if (++age[layer]<kHeatInterval) return;
        age[layer]=0;
        auto& cache=m.cache();
        int promoted=-1, old=-1;
        for (int e=0; e<g.n_expert; ++e) {
            if (cache.slot_of(layer,e)<0) {
                if ((promoted<0 || score(layer,e)>score(layer,promoted)) && m.pinned(layer,e)) promoted=e;
            } else if (!(routes[e].count && routes[e].token[0]==0) && (old<0 || score(layer,e)<score(layer,old))) old=e;
        }
        if (old<0 || promoted<0) return;
        const float gain=score(layer,promoted)-1.25f*score(layer,old);
        if (gain<2.f || (cpu_cost[layer]>0 && gain*cpu_cost[layer]<exchange_ms)) return;
        const size_t bytes=m.pack().experts[layer].blob_bytes;
        auto* slot=cache.device_slot(cache.slot_of(layer,old));
        const bool save_old=!m.resident(layer,old);
        // The GPU can keep running later operations while the copy queue exchanges the expert bytes.
        // Publish the new CPU and GPU owners only after the exchange completes.
        try {
            check(cudaEventRecord(consumed,stream));
            check(cudaStreamWaitEvent(copy,consumed,0));
            if (save_old) check(cudaMemcpyAsync(victim.data,slot,bytes,cudaMemcpyDeviceToHost,copy));
            check(cudaMemcpyAsync(slot,m.expert(layer,promoted),bytes,cudaMemcpyHostToDevice,copy));
            check(cudaEventRecord(swapped,copy));
        } catch (...) {
            broken=true;
            throw;
        }
        pending={layer,old,promoted,save_old};
        swap_bytes+=bytes*(save_old?2:1);
    }

    void run(int layer, int rows, const float* input, const int32_t* route_ids, float* parts,
             bk::cpu::ExpertPool& pool, model::ModelSession::ExpertCounts& counts,
             bool stable, DeviceBuffers dev, const std::function<void()>& shared) {
        if (rows<=0 || rows>kMaxRows || layer<g.n_dense || layer>=g.n_layers)
            throw std::runtime_error("invalid Hy4 decode expert geometry");
        const int n=rows*g.n_used, L=g.n_latent, F=g.n_ff_exp;
        const size_t part_bytes=(size_t)n*L*sizeof(float);
        const bool experiment=!stable && !frozen;
        static const bool profile=core::exp_flag("hy4_profile")!=0;
        const bool timing=profile || adaptive || prefetch || m.flags().diag_tier_frozen;
        auto start=timing?Clock::now():Clock::time_point{};
        check(cudaMemcpyAsync(ids.data,route_ids,(size_t)n*sizeof(int32_t),cudaMemcpyDeviceToHost,stream));
        check(cudaMemcpyAsync(lat.data,input,(size_t)rows*L*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        if (timing) route_ms+=elapsed_ms(start);
        finish_pending();
        group(rows);
        // Only the anchor is guaranteed to survive verification.
        if (experiment && adaptive) observe(layer,ids.data,1);
        // The route synchronization above also completed the previous stage's stream wait.
        if (previous_bytes) {
            float ms=0;
            check(cudaEventElapsedTime(&ms,started,copied));
            if (ms>0) {
                copy_ms+=ms;
                const double rate=previous_bytes/ms;
                bytes_per_ms=bytes_per_ms?.9*bytes_per_ms+.1*rate:rate;
            }
            previous_bytes=0;
        }

        const auto& fmt=m.format(layer);
        const auto& el=m.pack().experts[layer];
        auto& cache=m.cache();
        const bool gpu_ok=bk::native_expert_supported(el.gu_type,el.d_type,L,F);
        // Choose a bounded PCIe share only from pinned RAM. Its bandwidth is shared with the CPU
        // experts, so stage only when enough other misses remain to cover the transfer.
        candidates.clear();
        int misses=0;
        if (experiment && rows==1 && prefetch && gpu_ok) {
            for (int e:order) if (cache.slot_of(layer,e)<0) {
                ++misses;
                if (m.pinned(layer,e)) candidates.push_back(e);
            }
        }
        int stage_n=std::min({kStageCount,(int)candidates.size(),misses/4});
        if (stage_n && cpu_cost[layer]>0) {
            const double transfer_ms=el.blob_bytes/(bytes_per_ms>0?bytes_per_ms:12e6);
            const double slack=std::min(cpu_tail[layer],cpu_cost[layer]*misses*.75);
            while (stage_n && transfer_ms*stage_n>slack) --stage_n;
        }
        jobs.clear();
        int ng=0, ne=0, ns=0;
        starts[0]=0;
        for (int e:order) {
            const auto& r=routes[e];
            const int slot=gpu_ok?cache.slot_of(layer,e):-1;
            const auto it=std::find(candidates.begin(),candidates.begin()+stage_n,e);
            const bool stage_it=it!=candidates.begin()+stage_n;
            if (slot>=0 || stage_it) {
                if (stage_it) {
                    pointers[ng]=(uint64_t)(staged+(size_t)ns++*blob_stride);
                    counts.offloaded+=r.count;
                    staged_rows+=r.count;
                    staged_bytes+=el.blob_bytes;
                } else {
                    pointers[ng]=(uint64_t)cache.device_slot(slot);
                    counts.lookups+=r.count;
                    counts.hits+=r.count;
                }
                for (int j=0; j<r.count; ++j) {
                    tokens[ne]=r.token[j];
                    destinations[ne++]=r.dest[j];
                }
                starts[++ng]=ne;
            } else {
                counts.lookups+=r.count;
                cpu_rows+=r.count;
                if (!m.resident(layer,e)) counts.files+=r.count;
                m.advise(layer,e);
                bk::cpu::ExpertJobMulti job;
                job.blob=m.expert(layer,e);
                job.nt=r.count;
                for (int j=0; j<r.count; ++j) {
                    job.nact[j]=acts.data()+(size_t)r.token[j]*act_stride;
                    job.out[j]=cpu_parts.data+(size_t)r.dest[j]*L;
                }
                jobs.push_back(job);
            }
        }
        groups[0]=ng;
        std::fill_n(cpu_parts.data,(size_t)n*L,0.f);
        if (!jobs.empty()) for (int t=0; t<rows; ++t)
            bk::cpu::native_quant_act(fmt,lat.data+(size_t)t*L,acts.data()+(size_t)t*act_stride);
        const auto cpu_start=timing?Clock::now():Clock::time_point{};
        if (!jobs.empty()) pool.start_split_multi_native(fmt,jobs.data(),(int)jobs.size());
        try {
            if (stage_n) {
                check(cudaEventRecord(started,copy));
                for (int j=0; j<stage_n; ++j)
                    check(cudaMemcpyAsync(staged+(size_t)j*blob_stride,m.expert(layer,candidates[j]),
                                          el.blob_bytes,cudaMemcpyHostToDevice,copy));
                check(cudaEventRecord(copied,copy));
                previous_bytes=stage_n*el.blob_bytes;
            }
            check(cudaMemsetAsync(parts,0,part_bytes,stream));
            if (stage_n) shared();
            if (ng) {
                check(cudaMemcpyAsync(dev.pointers,pointers.data,(size_t)ng*sizeof(uint64_t),cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(dev.starts,starts.data,(size_t)(ng+1)*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(dev.groups,groups.data,sizeof(int32_t),cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(dev.tokens,tokens.data,(size_t)ne*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(dev.destinations,destinations.data,(size_t)ne*sizeof(int32_t),cudaMemcpyHostToDevice,stream));
                bk::native_quantize_q8_1(input,dev.quantized,L,rows,stream);
                if (stage_n) check(cudaStreamWaitEvent(stream,copied,0));
                const auto layout=bk::native_expert_layout(el.gu_type,el.d_type,L,F,g.clamp_exp[layer]);
                bk::native_expert_grouped(layout,(const unsigned long long*)dev.pointers,dev.starts,dev.groups,
                                         dev.destinations,dev.tokens,ng,ne,dev.quantized,dev.scratch,parts,stream,ng);
            }
            if (!stage_n) shared();
        } catch (...) {
            if (!jobs.empty()) pool.finish_split_multi_native();
            if (copy) cudaStreamSynchronize(copy);
            throw;
        }
        if (!jobs.empty()) {
            const auto join_start=timing?Clock::now():Clock::time_point{};
            pool.finish_split_multi_native();
            if (timing) {
                const double took=elapsed_ms(cpu_start);
                const double joined=elapsed_ms(join_start);
                cpu_ms+=took;
                join_ms+=joined;
                if (experiment && rows==1 && (prefetch || adaptive)) {
                    const double per_expert=took/jobs.size();
                    auto& state=cpu_cost[layer];
                    auto& tail=cpu_tail[layer];
                    tail=state>0?tail*.9+joined*.1:joined;
                    state=state>0?state*.9+per_expert*.1:per_expert;
                }
            }
        }
        check(cudaMemcpyAsync(dev.cpu_parts,cpu_parts.data,part_bytes,cudaMemcpyHostToDevice,stream));
        bk::add_inplace(parts,dev.cpu_parts,(size_t)n*L,stream);
        // Preserve first-use admission on unprofiled packs. Never admit tentative draft rows.
        if (gpu_ok && cache.valid() && cache.per_layer_admission() && !frozen &&
            (rows==1 || m.flags().spec<2)) {
            bool filling=false;
            std::string err;
            for (int e:order) {
                if (cache.slot_of(layer,e)>=0) continue;
                const int slot=cache.admit(layer,e);
                if (slot<0) continue;
                if (!filling) {
                    check(cudaStreamSynchronize(stream));
                    filling=true;
                }
                if (!cache.fill_slot_blocking(slot,m.expert(layer,e),err,el.blob_bytes)) {
                    broken=true;
                    throw std::runtime_error("expert cache fill: "+err);
                }
            }
        }
        if (experiment && gpu_ok) maybe_swap(layer);
    }

    std::string info_words() const {
        return "hy4_cpu_rows="+std::to_string(cpu_rows)+" hy4_stage_rows="+std::to_string(staged_rows)+
               " hy4_stage_bytes="+std::to_string(staged_bytes)+" hy4_swaps="+std::to_string(swap_count)+
               " hy4_swap_bytes="+std::to_string(swap_bytes)+" hy4_cpu_ms="+std::to_string(cpu_ms)+
               " hy4_join_ms="+std::to_string(join_ms)+" hy4_route_ms="+std::to_string(route_ms)+
               " hy4_copy_ms="+std::to_string(copy_ms)+" hy4_swap_wait_ms="+std::to_string(swap_wait_ms);
    }
};

DecodeExperts::DecodeExperts(Hy4Model& m, cudaStream_t stream) : impl_(std::make_unique<Impl>(m, stream)) {}
DecodeExperts::~DecodeExperts() = default;
void DecodeExperts::finish_pending() { impl_->finish_pending(); }
void DecodeExperts::observe_prompt(int l, const int32_t* ids, int rows) { impl_->observe(l,ids,rows); }
std::string DecodeExperts::info_words() const { return impl_->info_words(); }
void DecodeExperts::run(int layer, int rows, const float* lat, const int32_t* ids, float* parts,
                        bk::cpu::ExpertPool& pool, model::ModelSession::ExpertCounts& counts,
                        bool stable, DeviceBuffers dev, const std::function<void()>& shared) {
    impl_->run(layer,rows,lat,ids,parts,pool,counts,stable,dev,shared);
}
} // namespace basalt::models::hy4flash
