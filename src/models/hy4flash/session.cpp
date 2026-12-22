#include "models/hy4flash/session.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/conversation_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace bk = basalt::kernels;
namespace {
constexpr int kPenaltyWindowCap = 4096;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
model::Result failure(const std::exception& e) { return {model::Status::Error, "hy4flash: " + std::string(e.what())}; }
}
Session::Session(Hy4Model& m) : m_(m),g_(m.geo()) {}
Session::~Session() {
    if (st_) cudaStreamSynchronize(st_);
    for (void* p : alloc_) cudaFree(p);
    if (st_) cudaStreamDestroy(st_);
}
void Session::mx(void* dst,const void* src,size_t bytes,cudaMemcpyKind kind) {
    check(cudaMemcpyAsync(dst,src,bytes,kind,st_));
}
void Session::sync() { check(cudaStreamSynchronize(st_)); }
const float* Session::f(int l,const char* key) {
    const auto& t = m_.tensor(l,key);
    if (t.type != 0) throw std::runtime_error(std::string(key) + " must be FP32");
    return static_cast<const float*>(t.ptr);
}
const float* Session::f(const char* key) {
    const auto& t = m_.tensor(key);
    if (t.type != 0) throw std::runtime_error(std::string(key) + " must be FP32");
    return static_cast<const float*>(t.ptr);
}
void Session::init() {
    check(cudaStreamCreateWithFlags(&st_,cudaStreamNonBlocking));
    const int E=g_.n_embd,H=*std::max_element(g_.heads.begin(),g_.heads.end()), Q=g_.q_lora,L=g_.n_latent;
    const int V=g_.n_vocab,F=std::max(g_.n_ff,g_.n_ff_exp),D=g_.idx_dim,R=Rmax;
    const int C=(int)m_.context(), P=g_.idx_pool, raw_ring=(C+P-1)/P*P;
    const int M=R*g_.n_used, W=g_.kv_lora+g_.rope_dim;
    const auto& en=m_.pack().engram;
    selected_stride_=g_.idx_top_k+P;
    auto row = [&](int width) { return take<float>((size_t)R*width); };
    x_=row(4*E); other_=row(4*E); xn_=row(E); cur_=row(E); coef_=row(bk::kHcCoef);
    hcwork_=take<float>(bk::hc_plain_workspace_floats(R)); logits_=take<float>(V);
    bias_=take<float>(V); mask_=take<float>(V);
    qa_=row(Q); qan_=row(Q); q_=row(H*g_.qk_dim); kv_=row(W); qc_=row(H*W);
    olat_=row(H*g_.kv_lora); vo_=row(H*g_.v_dim); gate_=row(H*g_.v_dim); att_=row(E);
    ik_=row(D); ikn_=row(D); iv_=row(D); ig_=row(D); iq_=row(g_.idx_heads*D); iw_=row(g_.idx_heads);
    scores_=take<float>((size_t)R*(C/P+1));
    gu_=row(2*F); h_=row(F); mlp_=row(E); shared_=row(E); lat_=row(L); lat_out_=row(L);
    route_log_=row(g_.n_expert); route_weights_=row(g_.n_used);
    cpu_parts_=take<float>((size_t)M*L); gpu_parts_=take<float>((size_t)M*L);
    engrows_=row(en.row_values*en.n_cols()); engkv_=row(5*E); valid_=row(1);
    engraw_=take<uint8_t>((size_t)R*en.row_bytes*en.n_cols());
    const int max_in=std::max({F,H*g_.v_dim,Q,E,L});
    q8_=take<uint8_t>(bk::native_q8_1_bytes(max_in,R));
    xlat_q8_=take<uint8_t>(bk::native_q8_1_bytes(L,R));
    expert_work_=take<uint8_t>(bk::native_expert_scratch_bytes(M,g_.n_ff_exp));
    const size_t aw=mla_attend_work_bytes(H,std::max(g_.window,selected_stride_),R);
    attwork_=take<uint8_t>(aw); check(cudaMemsetAsync(attwork_,0,aw,st_));
    meta_=take<int32_t>(3*R); selected_=take<int32_t>((size_t)R*selected_stride_);
    ids_=take<int32_t>(M); pick_=take<int32_t>(1); penalty_=take<int32_t>(kPenaltyWindowCap); combine_map_=take<int32_t>(M);
    grp_ptr_=take<uint64_t>(M); grp_start_=take<int32_t>(M+1); grp_num_=take<int32_t>(1);
    ent_tok_=take<int32_t>(M); ent_dst_=take<int32_t>(M);
    std::vector<int32_t> map(M);
    for (int i=0;i<M;++i) map[i]=i;
    mx(combine_map_,map.data(),M*4,cudaMemcpyHostToDevice);
    uint64_t cell_bytes=0;
    cells_.resize(g_.n_layers);
    for (int l=0;l<g_.n_layers;++l) {
        Cell& c=cells_[l]; c.row_bytes=(!g_.swa[l] && m_.fp8()) ? kFp8RowBytes : (size_t)W*(m_.fp32()?4:2);
        c.latent=take<uint8_t>(c.row_bytes*C); cell_bytes+=c.row_bytes*C;
        if (!g_.swa[l]) {
            c.iv=take<float>((size_t)raw_ring*D);
            c.ig=take<float>((size_t)raw_ring*D);
            c.pool=take<uint16_t>((size_t)(C/P+1)*D);
            cell_bytes+=(size_t)raw_ring*D*8+(size_t)(C/P+1)*D*2;
        }
    }
    int dev=0; check(cudaGetDevice(&dev)); core::LoadProgress::kv(core::LoadProgress::cuda(dev),cell_bytes,C);
    const int workers=m_.flags().pool_workers>0 ? m_.flags().pool_workers :
        std::max(1,(int)bk::cpu::physical_cores(false,m_.flags().pool_affinity).size());
    pool_=std::make_unique<bk::cpu::ExpertPool>(workers,m_.flags().pool_affinity);
    host_lat_.resize((size_t)R*L); host_parts_.resize((size_t)M*L); host_ids_.resize(M);
    sync();
}
model::Result Session::prepare() {
    if (prepared_) return {};
    std::string err;
    if (!m_.prepare_experts(err)) return {model::Status::Error,err};
    prepared_=true;
    return {};
}
void Session::gemm(const DevTensor& t,const float* x,float* y,int ni,int no,int rows) {
    if (t.shape.size()!=2 || t.shape[0]!=(uint64_t)ni || t.shape[1]!=(uint64_t)no)
        throw std::runtime_error("projection shape mismatch");
    if (t.type==30) bk::bf16_gemv_fp32_mmvf_cols(x,(const uint16_t*)t.ptr,y,ni,no,rows,st_);
    else if (t.type==0) bk::f32_gemv_mmvf_cols(x,(const float*)t.ptr,y,ni,no,rows,st_);
    else {
        if (!bk::native_mmvq_supported(t.type)) throw std::runtime_error("unsupported projection type");
        bk::native_quantize_q8_1(x,q8_,ni,rows,st_);
        bk::native_mmvq(t.type,t.ptr,q8_,y,ni,no,rows,st_);
    }
}
void Session::run(const int32_t* tokens,int R,int64_t pos,bool head) {
    if (pos<0 || pos>(int64_t)history_.size() || R<=0 || R>Rmax || pos+R>m_.context() || (stale_ && pos>0))
        throw std::runtime_error("invalid token position or stale state");
    if (auto r=prepare(); !r.ok()) throw std::runtime_error(r.message);
    const int E=g_.n_embd;
    std::vector<float> emb((size_t)R*E);
    for (int t=0;t<R;++t)
        if (!m_.embedding_row(tokens[t],emb.data()+(size_t)t*E)) throw std::runtime_error("invalid embedding token");
    stale_=true; logits_valid_=false;
    history_.resize(pos); history_.insert(history_.end(),tokens,tokens+R);
    mx(cur_,emb.data(),emb.size()*4,cudaMemcpyHostToDevice);
    fill_streams(cur_,E,R,x_,st_);
    bk::HcPlainArgs hc; hc.n_embd=E; hc.rms_eps=g_.rms_eps; hc.hc_eps=g_.hc_eps; hc.magnitude=g_.hc_magnitude;
    for (int l=0;l<g_.n_layers;++l) {
        engram(l,R,(int)pos);
        if (m_.directions()) remove_directions(x_,m_.directions()+(size_t)l*8*E,R,E,st_);
        bk::hc_mixes_plain(x_,f(l,"hc_attn_fn.weight"),f(l,"hc_attn_scale.weight"),f(l,"hc_attn_base.weight"),R,8,hc,hcwork_,coef_,st_);
        bk::hc_pre(x_,coef_,bk::kHcCoef,R,E,cur_,st_);
        bk::rms_norm_rows(cur_,f(l,"attn_norm.weight"),R,E,g_.rms_eps,xn_,st_);
        attention(l,R,(int)pos);
        bk::rms_norm_rows(att_,f(l,"post_attention_norm.weight"),R,E,g_.rms_eps,cur_,st_);
        bk::hc_post(cur_,x_,coef_,bk::kHcCoef,R,E,other_,st_); std::swap(x_,other_);
        bk::hc_mixes_plain(x_,f(l,"hc_ffn_fn.weight"),f(l,"hc_ffn_scale.weight"),f(l,"hc_ffn_base.weight"),R,8,hc,hcwork_,coef_,st_);
        bk::hc_pre(x_,coef_,bk::kHcCoef,R,E,cur_,st_);
        bk::rms_norm_rows(cur_,f(l,"ffn_norm.weight"),R,E,g_.rms_eps,xn_,st_);
        ffn(l,R);
        bk::rms_norm_rows(mlp_,f(l,"post_ffw_norm.weight"),R,E,g_.rms_eps,cur_,st_);
        bk::hc_post(cur_,x_,coef_,bk::kHcCoef,R,E,other_,st_); std::swap(x_,other_);
    }
    if (head) {
        if (m_.directions()) remove_directions(x_,m_.directions()+(size_t)g_.n_layers*8*E,R,E,st_);
        const float* last=x_+(size_t)(R-1)*4*E;
        bk::hc_mixes_plain(last,f("output_hc_fn.weight"),f("output_hc_scale.weight"),f("output_hc_base.weight"),1,4,hc,hcwork_,coef_,st_);
        bk::hc_pre(last,coef_,4,1,E,cur_,st_);
        bk::rms_norm_rows(cur_,f("output_norm.weight"),1,E,g_.rms_eps,xn_,st_);
        gemm(m_.tensor("output.weight"),xn_,logits_,E,g_.n_vocab,1);
        logits_valid_=true;
    }
    check(cudaGetLastError()); sync(); stale_=false;
}
void Session::draw(const kernels::SamplerParams& sp,int32_t* out) {
    if (bk::sampler_list_len(sp.top_k,g_.n_vocab)>bk::kSamplerNarrowMax && !sp.greedy && sp.temperature>0 &&
        !bk::sampler_wide_reserve(g_.n_vocab,st_)) throw std::runtime_error("sampler allocation failed");
    bk::sample_tokens(logits_,1,g_.n_vocab,penalty_len_?penalty_:nullptr,penalty_len_,sp,pick_,st_);
    mx(out,pick_,4,cudaMemcpyDeviceToHost); sync();
}
model::Result Session::decode_window(const model::DecodeRequest& r) {
    try {
        if (r.n_tokens!=1 || !r.tokens) throw std::runtime_error("decode expects one token");
        if (r.history_len<0 || r.history_len>kPenaltyWindowCap || (r.history_len && !r.history))
            throw std::runtime_error("invalid penalty history");
        run(r.tokens,1,r.pos,true);
        sampling_=r.sampling?*r.sampling:kernels::SamplerParams{};
        if (!r.sampling) sampling_.greedy=true;
        sampling_.logit_bias=bias_on_?bias_:nullptr;
        penalty_len_=r.history_len;
        if (penalty_len_) mx(penalty_,r.history,(size_t)penalty_len_*4,cudaMemcpyHostToDevice);
        if (r.next_token || r.row_tokens) {
            int32_t id; draw(sampling_,&id);
            if (r.next_token) *r.next_token=id;
            if (r.row_tokens) *r.row_tokens=id;
        }
        if (r.logits) return copy_logits(r.logits);
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    try {
        if (r.n_tokens<0 || (r.n_tokens && !r.tokens)) throw std::runtime_error("invalid prefill request");
        const int chunk=m_.flags().prefill_chunk_limit>0?std::min(Rmax,m_.flags().prefill_chunk_limit):Rmax;
        for (int at=0;at<r.n_tokens;) {
            if (r.stop && r.stop()) break;
            const int n=std::min(chunk,r.n_tokens-at);
            run(r.tokens+at,n,r.pos+at,false);
            at+=n;
            if (r.progress) r.progress(at);
        }
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::set_logit_bias(const float* bias) {
    try { bias_on_=bias!=nullptr; if (bias) { mx(bias_,bias,(size_t)g_.n_vocab*4,cudaMemcpyHostToDevice); sync(); } return {}; }
    catch (const std::exception& e) { return failure(e); }
}
model::Result Session::resample_row(int row,const float* bias,int32_t& token) {
    try {
        if (row!=0 || !logits_valid_) throw std::runtime_error("invalid logits row");
        auto sp=sampling_;
        if (bias) { mx(mask_,bias,(size_t)g_.n_vocab*4,cudaMemcpyHostToDevice); sp.logit_bias=mask_; }
        draw(sp,&token); return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::copy_logits(float* out) {
    try { if (!out || !logits_valid_) throw std::runtime_error("no logits"); mx(out,logits_,(size_t)g_.n_vocab*4,cudaMemcpyDeviceToHost); sync(); return {}; }
    catch (const std::exception& e) { return failure(e); }
}
model::Result Session::set_history(const int32_t* tokens,int64_t n) {
    if (n<0 || n>m_.context() || (n && !tokens)) return {model::Status::Error,"invalid history"};
    if (n) history_.assign(tokens,tokens+n); else history_.clear();
    return {};
}
model::Result Session::save_running(uint8_t* host,int64_t pos) {
    if (!host || stale_ || pos<0 || pos>(int64_t)history_.size()) return {model::Status::Error,"invalid checkpoint"};
    memcpy(host,&pos,sizeof(pos)); return {};
}
model::Result Session::restore_running(const uint8_t* host,int64_t pos) {
    int64_t saved=-1;
    if (host) memcpy(&saved,host,sizeof(saved));
    if (saved!=pos || pos<0 || pos>(int64_t)history_.size()) return {model::Status::Error,"invalid checkpoint"};
    history_.resize(pos); stale_=false; logits_valid_=false; return {};
}
size_t Session::cells_bytes(int64_t positions) const {
    if (positions<0 || positions>m_.context()) return 0;
    size_t bytes=0;
    for (const auto& c:cells_) bytes+=(size_t)positions*(c.row_bytes+(c.iv?g_.idx_dim*8:0));
    return bytes;
}
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv,int64_t positions) {
    try {
        if (stale_ || positions<0 || positions>(int64_t)history_.size()) throw std::runtime_error("invalid cell checkpoint");
        sync();
        kv.clear();
        auto down=[&](core::ConversationBuffer& to,const void* src,size_t bytes) {
            to.resize_for_overwrite(bytes);
            if (!to.visit(0,bytes,[&](uint8_t* p,size_t n,size_t at) {
                return cudaMemcpy(p,(const uint8_t*)src+at,n,cudaMemcpyDeviceToHost)==cudaSuccess;
            })) throw std::runtime_error("saving positional cache failed");
        };
        for (const auto& c:cells_) {
            core::ConversationKv k;
            k.cells=positions; k.page_size=1; k.heads=1; k.head_dim=g_.kv_lora+g_.rope_dim;
            k.format=c.row_bytes==kFp8RowBytes?1:(m_.fp32()?2:3);
            down(k.k,c.latent,(size_t)positions*c.row_bytes);
            if (c.iv) {
                // Both indexer projections are positional. Their pooled keys can be recomputed after a cut.
                const size_t raw=(size_t)positions*g_.idx_dim*4;
                down(k.v,c.iv,raw); down(k.k_scale,c.ig,raw);
            }
            kv.push_back(std::move(k));
        }
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv,int64_t positions) {
    try {
        if (positions<0 || positions>m_.context() || kv.size()!=cells_.size())
            throw std::runtime_error("invalid positional checkpoint");
        stale_=true;
        auto up=[&](void* dst,const core::ConversationBuffer& from,size_t bytes) {
            if (from.size()!=bytes || !from.visit(0,bytes,[&](const uint8_t* p,size_t n,size_t at) {
                return cudaMemcpy((uint8_t*)dst+at,p,n,cudaMemcpyHostToDevice)==cudaSuccess;
            })) throw std::runtime_error("restoring positional cache failed");
        };
        const int P=g_.idx_pool,D=g_.idx_dim,ring=((int)m_.context()+P-1)/P*P;
        for (size_t l=0;l<cells_.size();++l) {
            const auto& c=cells_[l]; const auto& k=kv[l];
            const int format=c.row_bytes==kFp8RowBytes?1:(m_.fp32()?2:3);
            if (k.format!=format || k.cells!=positions || k.page_size!=1)
                throw std::runtime_error("positional checkpoint format mismatch");
            up(c.latent,k.k,(size_t)positions*c.row_bytes);
            if (c.iv) {
                const size_t raw=(size_t)positions*D*4;
                up(c.iv,k.v,raw); up(c.ig,k.k_scale,raw);
                IndexerArgs ia; ia.heads=g_.idx_heads; ia.dim=D; ia.pool=P; ia.rope_base=g_.rope_base; ia.eps=g_.rms_eps;
                idx_pool(c.iv,c.ig,f((int)l,"indexer_compressor_ape.weight"),f((int)l,"indexer_compressor_norm.weight"),
                         ia,ring,0,(int)(positions/P),c.pool,st_);
            }
        }
        sync(); history_.resize(positions); stale_=false; logits_valid_=false;
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
std::string Session::info_words() const { return "expert_slots="+std::to_string(m_.cache().slots()); }
std::unique_ptr<model::ModelSession> make_session(Hy4Model& m) {
    auto s=std::make_unique<Session>(m); s->init(); return s;
}
} // namespace basalt::models::hy4flash
