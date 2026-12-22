#include "models/hy4flash/session.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/elementwise.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace bk = basalt::kernels;
void Session::ffn(int l,int R) {
    const int E=g_.n_embd,F=g_.n_ff_exp,L=g_.n_latent,K=g_.n_used;
    auto mlp = [&](const char* gate,const char* up,const char* down,int width,float* result) {
        float* up_rows=gu_+(size_t)R*width;
        gemm(l,gate,xn_,gu_,E,width,R);
        gemm(l,up,xn_,up_rows,E,width,R);
        const auto& weight=m_.tensor(l,down);
        if (!bk::native_mmvq_supported(weight.type) || weight.shape.size()!=2 ||
            weight.shape[0]!=(uint64_t)width || weight.shape[1]!=(uint64_t)E)
            throw std::runtime_error("invalid MLP down projection");
        bk::native_swiglu_quantize_q8_1(gu_,up_rows,q8_,width,R,st_);
        bk::native_mmvq(weight.type,weight.ptr,q8_,result,width,E,R,st_);
    };
    if (l<g_.n_dense) {
        mlp("ffn_gate.weight","ffn_up.weight","ffn_down.weight",g_.n_ff,mlp_);
        return;
    }
    const auto& router=m_.tensor(l,"ffn_gate_inp.weight");
    if (router.type==30) bk::router_bf16(xn_,(const uint16_t*)router.ptr,f(l,"exp_probs_b.bias"),R,g_.n_expert,E,K,
                                        g_.expert_scale,route_log_,ids_,route_weights_,st_);
    else {
        gemm(router,xn_,route_log_,E,g_.n_expert,R);
        bk::router_select(route_log_,f(l,"exp_probs_b.bias"),R,g_.n_expert,K,g_.expert_scale,ids_,route_weights_,st_);
    }
    gemm(l,"ffn_routed_down.weight",xn_,lat_,E,L,R);
    const int n=R*K;
    mx(host_ids_.data(),ids_,(size_t)n*4,cudaMemcpyDeviceToHost);
    mx(host_lat_.data(),lat_,(size_t)R*L*4,cudaMemcpyDeviceToHost);
    sync();

    const auto& fmt=m_.format(l);
    const auto& el=m_.pack().experts[l];
    auto& cache=m_.cache();
    const bool gpu_ok=cache.valid() && bk::native_expert_supported(el.gu_type,el.d_type,L,F);
    std::vector<std::array<int,Rmax>> group(g_.n_expert);
    std::vector<std::array<int,Rmax>> dest(g_.n_expert);
    std::vector<int> used(g_.n_expert);
    std::vector<int> order;
    for (int t=0;t<R;++t) for (int j=0;j<K;++j) {
        const int i=t*K+j,e=host_ids_[i];
        if (e<0 || e>=g_.n_expert || used[e]>=R) throw std::runtime_error("invalid router selection");
        if (used[e]==0) order.push_back(e);
        group[e][used[e]]=t; dest[e][used[e]++]=i;
    }
    std::vector<bk::cpu::ExpertJobMulti> jobs;
    jobs.reserve(order.size());
    std::array<std::vector<uint8_t>,Rmax> acts;
    for (int t=0;t<R;++t) {
        acts[t].resize(fmt.act_bytes);
        bk::cpu::native_quant_act(fmt,host_lat_.data()+(size_t)t*L,acts[t].data());
    }
    std::fill(host_parts_.begin(),host_parts_.begin()+(size_t)n*L,0.f);
    std::vector<uint64_t> pointers;
    std::vector<int32_t> starts{0}, etok, edst;
    for (int e : order) {
        const int count=used[e];
        counts_.lookups+=count;
        int32_t slot=gpu_ok?cache.slot_of(l,e):-1;
        if (slot>=0) {
            counts_.hits+=count;
            pointers.push_back((uint64_t)cache.device_slot(slot));
            for (int j=0;j<count;++j) { etok.push_back(group[e][j]); edst.push_back(dest[e][j]); }
            starts.push_back((int32_t)etok.size());
        } else {
            m_.advise(l,e);
            if (!m_.resident(l,e)) counts_.files+=count;
            bk::cpu::ExpertJobMulti job;
            job.blob=m_.expert(l,e); job.nt=count;
            for (int j=0;j<count;++j) {
                job.nact[j]=acts[group[e][j]].data();
                job.out[j]=host_parts_.data()+(size_t)dest[e][j]*L;
            }
            jobs.push_back(job);
        }
    }
    // GPU and CPU work have disjoint output rows. The separate buffers permit an overlapped join.
    if (cudaMemsetAsync(gpu_parts_,0,(size_t)n*L*4,st_)!=cudaSuccess) throw std::runtime_error("zeroing expert rows failed");
    if (!pointers.empty()) {
        const int32_t groups=(int32_t)pointers.size();
        mx(grp_ptr_,pointers.data(),pointers.size()*8,cudaMemcpyHostToDevice);
        mx(grp_start_,starts.data(),starts.size()*4,cudaMemcpyHostToDevice);
        mx(grp_num_,&groups,4,cudaMemcpyHostToDevice);
        mx(ent_tok_,etok.data(),etok.size()*4,cudaMemcpyHostToDevice);
        mx(ent_dst_,edst.data(),edst.size()*4,cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1(lat_,xlat_q8_,L,R,st_);
        const auto lay=bk::native_expert_layout(el.gu_type,el.d_type,L,F,g_.clamp_exp[l]);
        bk::native_expert_grouped(lay,(const unsigned long long*)grp_ptr_,grp_start_,grp_num_,ent_dst_,ent_tok_,
                                   groups,(int)etok.size(),xlat_q8_,expert_work_,gpu_parts_,st_,groups);
    }
    if (!jobs.empty()) pool_->start_split_multi_native(fmt,jobs.data(),(int)jobs.size());
    try { mlp("ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight",F,shared_); }
    catch (...) { if (!jobs.empty()) pool_->finish_split_multi_native(); throw; }
    if (!jobs.empty()) pool_->finish_split_multi_native();
    mx(cpu_parts_,host_parts_.data(),(size_t)n*L*4,cudaMemcpyHostToDevice);
    bk::add_inplace(gpu_parts_,cpu_parts_,(size_t)n*L,st_);
    weighted_sum_tokens(gpu_parts_,combine_map_,route_weights_,R,K,L,lat_out_,st_);
    gemm(l,"ffn_routed_up.weight",lat_out_,mlp_,L,E,R);
    bk::add_inplace(mlp_,shared_,(size_t)R*E,st_);
    sync();

    // On a pack without a routing profile, the static tier fills its per-layer share as experts are first used.
    if (gpu_ok && cache.per_layer_admission()) {
        std::string err;
        for (int e:order) {
            if (cache.slot_of(l,e)>=0) continue;
            const int32_t slot=cache.admit(l,e);
            if (slot>=0 && !cache.fill_slot_blocking(slot,m_.expert(l,e),err,el.blob_bytes))
                throw std::runtime_error("expert cache fill: "+err);
        }
    }
}
} // namespace basalt::models::hy4flash
