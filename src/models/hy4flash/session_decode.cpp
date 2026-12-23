#include "models/hy4flash/session.hpp"
#include "models/hy4flash/decode_experts.hpp"
#include "models/hy4flash/mtp.hpp"
#include "basalt/log.hpp"
#include "basalt/core/diag.hpp"
#include <algorithm>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace bk = basalt::kernels;
namespace {
model::Result failure(const std::exception& e) { return {model::Status::Error,"hy4flash: "+std::string(e.what())}; }
}

void Session::end_request() {
    if (profile_ && decode_) log::info("hy4flash","%s",info_words().c_str());
}

void Session::begin_request(bool seeded,bool allow_spec_sampling) {
    stable_decode_=m_.flags().diag_tier_frozen || core::exp_flag("hy4_fixed") ||
                   (seeded && !m_.flags().expert_retention && !m_.flags().expert_prefetch);
    sampled_=allow_spec_sampling && !seeded && mtp_;
    proposal_count_=0;
    next_observation_=-1;
    if (mtp_) mtp_->reset();
}

void Session::draw(bk::SamplerParams sp,int32_t* out,int row,int rows,bool metadata) {
    const int list=bk::sampler_list_len(sp.top_k,g_.n_vocab);
    const bool dense=metadata && list>kSpecListMax;
    if ((dense || list>bk::kSamplerNarrowMax) && !sp.greedy && sp.temperature>0 &&
        !bk::sampler_wide_reserve(g_.n_vocab,st_)) throw std::runtime_error("sampler allocation failed");
    sp.counter+=row;
    if (metadata) {
        sp.n_top=dense?g_.n_vocab:kSpecListMax;
        sp.top_ids=dense?nullptr:top_ids_;
        sp.top_probs=top_probs_;
    }
    bk::sample_tokens(logits_+(size_t)row*g_.n_vocab,rows,g_.n_vocab,
                      penalty_len_?penalty_+row*penalty_len_:nullptr,penalty_len_,sp,pick_,st_);
    mx(out,pick_,rows*sizeof(int32_t),cudaMemcpyDeviceToHost);
    sync();
}

void Session::read_distribution(SpecDistribution& dist,int row) {
    mx(dist.ids,top_ids_+row*kSpecListMax,sizeof(dist.ids),cudaMemcpyDeviceToHost);
    mx(dist.probs,top_probs_+row*kSpecListMax,sizeof(dist.probs),cudaMemcpyDeviceToHost);
    sync();
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    try {
        const int R=r.n_tokens;
        if (R<1 || R>max_window() || !r.tokens) throw std::runtime_error("invalid decode window");
        if (r.history_len<0 || r.history_len>4096 || (r.history_len && !r.history))
            throw std::runtime_error("invalid penalty history");
        run(r.tokens,R,r.pos,true);
        sampling_=r.sampling?*r.sampling:bk::SamplerParams{};
        if (!r.sampling) sampling_.greedy=true;
        sampling_.logit_bias=bias_on_?bias_:nullptr;
        penalty_len_=r.history_len;
        if (penalty_len_) mx(penalty_,r.history,(size_t)R*penalty_len_*sizeof(int32_t),cudaMemcpyHostToDevice);
        if (r.next_token || r.row_tokens) {
            int32_t picks[Rmax];
            const bool verify=sampled_ && !sampling_.greedy && sampling_.temperature>0 && !bias_on_ &&
                R>1 && R-1<=proposal_count_ && r.pos==anchor_pos_ &&
                r.tokens[0]==anchor_ && std::equal(r.tokens+1,r.tokens+R,proposals_);
            draw(sampling_,picks,0,R,verify);
            if (verify) {
                for (int i=0;i<R-1;++i) {
                    if (bk::sampler_list_len(sampling_.top_k,g_.n_vocab)>kSpecListMax) {
                        dense_target_.resize(g_.n_vocab);
                        mx(dense_target_.data(),top_probs_+(size_t)i*g_.n_vocab,g_.n_vocab*sizeof(double),cudaMemcpyDeviceToHost);
                        sync();
                        picks[i]=spec_verify_dense(proposed_[i],proposals_[i],dense_target_.data(),g_.n_vocab,
                                                   picks[i],sampling_.seed,sampling_.counter+i);
                    } else {
                        SpecDistribution target;
                        read_distribution(target,i);
                        picks[i]=spec_verify(proposed_[i],proposals_[i],target,picks[i],sampling_.seed,sampling_.counter+i);
                    }
                    if (picks[i]!=proposals_[i]) break;
                }
            }
            if (r.row_tokens) std::copy_n(picks,R,r.row_tokens);
            if (r.next_token) *r.next_token=picks[R-1];
        }
        proposal_count_=0;
        if (r.logits) return copy_logits(r.logits);
        return {};
    } catch (const std::exception& e) { return failure(e); }
}

model::Result Session::draft_begin(int32_t anchor,int64_t pos) {
    if (!mtp_) return {model::Status::NotImplemented,"hy4flash: no prediction block loaded"};
    if (!logits_valid_ || pos<=last_pos_ || pos>last_pos_+last_rows_)
        return {model::Status::Error,"hy4flash: invalid draft anchor"};
    anchor_=anchor;
    anchor_pos_=pos;
    return {};
}

model::Result Session::draft_end(int32_t* ids,float* conf,int max_n,int& n) {
    n=proposal_count_=0;
    if (!mtp_ || max_n<1 || anchor_pos_+1>=m_.context()) return {};
    if (stable_decode_ && m_.cache().per_layer_admission()) return {};
    try {
        const int kept=(int)(anchor_pos_-last_pos_);
        mtp_->rewind(last_pos_+1);
        if (kept>1) mtp_->observe(small_.xn,history_.data()+last_pos_+1,last_pos_+1,kept-1);
        Mtp::Pick choose;
        if (sampled_ && !sampling_.greedy && sampling_.temperature>0 && !bias_on_) {
            choose=[&](const float* logits,int i) {
                bk::SamplerParams q;
                q.top_k=std::min(8,bk::sampler_list_len(sampling_.top_k,g_.n_vocab));
                q.temperature=sampling_.temperature;
                q.top_p=sampling_.top_p;
                q.n_top=kSpecListMax;
                q.top_ids=top_ids_;
                q.top_probs=top_probs_;
                bk::sample_tokens(logits,1,g_.n_vocab,nullptr,0,q,pick_,st_);
                read_distribution(proposed_[i],0);
                const int32_t proposal=spec_draw(proposed_[i],sampling_.seed,sampling_.counter+kept+i);
                if (proposal>=0) return proposal;
                // Invalid probability metadata falls back to a target-verified ordinary draft.
                int32_t pick;
                mx(&pick,pick_,sizeof(pick),cudaMemcpyDeviceToHost);
                sync();
                return pick;
            };
        }
        mtp_->propose(small_.xn+(size_t)(kept-1)*g_.n_embd,anchor_,anchor_pos_,ids,conf,max_n,n,choose);
        if (choose) {
            // Proposal-dependent window selection would bias the distribution.
            if (conf) std::fill_n(conf,n,1.f);
            std::copy_n(ids,n,proposals_);
            proposal_count_=n;
        }
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
} // namespace basalt::models::hy4flash
