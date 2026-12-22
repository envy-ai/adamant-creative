#include "models/hy4flash/session.hpp"
#include "models/hy4flash/session_prompt.hpp"
#include "models/hy4flash/decode_experts.hpp"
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
void Session::ffn(int l,int R,Rows& b,Prompt* prompt) {
    const int E=g_.n_embd,F=g_.n_ff_exp,L=g_.n_latent,K=g_.n_used;
    auto mlp = [&](const char* gate,const char* up,const char* down,int width,float* result) {
        const auto& gw=m_.tensor(l,gate);
        const auto& uw=m_.tensor(l,up);
        const auto& weight=m_.tensor(l,down);
        if (!bk::native_mmvq_supported(weight.type) || weight.shape.size()!=2 ||
            weight.shape[0]!=(uint64_t)width || weight.shape[1]!=(uint64_t)E)
            throw std::runtime_error("invalid MLP down projection");
        const bool fast=prompt && E%512==0 && prefill::mmq::fits(gw.type,width) && prefill::mmq::fits(uw.type,width);
        for (int i=0;i<R;) {
            const int n=std::min(fast?AttentionRows:Rmax,R-i);
            const auto* input=b.xn+(size_t)i*E;
            auto* output=result+(size_t)i*E;
            if (fast && n>Rmax) {
                gemm(gw,input,gu_,E,width,n,2*width);
                gemm(uw,input,gu_+width,E,width,n,2*width);
                prefill::mmq::swiglu(gu_,h_,n,width,false,st_);
                gemm(weight,h_,output,width,E,n);
            } else {
                float* up_rows=gu_+(size_t)n*width;
                gemm(gw,input,gu_,E,width,n);
                gemm(uw,input,up_rows,E,width,n);
                bk::native_swiglu_quantize_q8_1(gu_,up_rows,q8_,width,n,st_);
                bk::native_mmvq(weight.type,weight.ptr,q8_,output,width,E,n,st_);
            }
            i+=n;
        }
    };
    if (l<g_.n_dense) {
        mlp("ffn_gate.weight","ffn_up.weight","ffn_down.weight",g_.n_ff,b.out);
        return;
    }
    const auto& router=m_.tensor(l,"ffn_gate_inp.weight");
    if (router.type==30) bk::router_bf16(b.xn,(const uint16_t*)router.ptr,f(l,"exp_probs_b.bias"),R,g_.n_expert,E,K,
                                        g_.expert_scale,b.route_log,b.ids,b.route_weights,st_);
    else {
        gemm(router,b.xn,b.route_log,E,g_.n_expert,R);
        bk::router_select(b.route_log,f(l,"exp_probs_b.bias"),R,g_.n_expert,K,g_.expert_scale,b.ids,b.route_weights,st_);
    }
    gemm(l,"ffn_routed_down.weight",b.xn,b.lat,E,L,R);
    if (prompt) {
        prompt->experts->run(l,R,b.lat,b.ids,b.parts);
        mlp("ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight",F,b.cur);
        weighted_sum_tokens(b.parts,b.combine_map,b.route_weights,R,K,L,b.lat_out,st_);
        gemm(l,"ffn_routed_up.weight",b.lat_out,b.out,L,E,R);
        bk::add_inplace(b.out,b.cur,(size_t)R*E,st_);
        return;
    }
    DecodeExperts::DeviceBuffers work{cpu_parts_,grp_ptr_,grp_start_,grp_num_,ent_tok_,ent_dst_,
                                       xlat_q8_,expert_work_};
    decode_->run(l,R,b.lat,b.ids,b.parts,*pool_,counts_,stable_decode_ || prefill_only_,work,[&] {
        mlp("ffn_gate_shexp.weight","ffn_up_shexp.weight","ffn_down_shexp.weight",F,b.cur);
        if (l2_ && R==1 && !prefill_only_ && l+1<g_.n_layers) {
            const auto& q=m_.tensor(l+1,"attn_q_a.weight");
            if (q.type==8) prefetch_q(q.ptr,(size_t)E*g_.q_lora/32*34,st_);
        }
    });
    weighted_sum_tokens(b.parts,b.combine_map,b.route_weights,R,K,L,b.lat_out,st_);
    gemm(l,"ffn_routed_up.weight",b.lat_out,b.out,L,E,R);
    bk::add_inplace(b.out,b.cur,(size_t)R*E,st_);
}
} // namespace basalt::models::hy4flash
