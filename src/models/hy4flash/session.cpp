#include "models/hy4flash/session.hpp"
#include "models/hy4flash/decode_experts.hpp"
#include "models/hy4flash/mtp.hpp"
#include "basalt/core/diag.hpp"
#include "models/hy4flash/session_prompt.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include "basalt/core/conversation_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace bk = basalt::kernels;
namespace {
constexpr int kPenaltyWindowCap = 4096;
constexpr int kRopeCellFormat = 4;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
model::Result failure(const std::exception& e) { return {model::Status::Error, "hy4flash: " + std::string(e.what())}; }
}
Session::Session(Hy4Model& m) : m_(m),g_(m.geo()) {}
Session::~Session() {
    if (st_) cudaStreamSynchronize(st_);
    graphs_.clear(); decode_.reset(); mtp_.reset();
    if (host_cells_) cudaFreeHost(host_cells_);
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
    const int V=g_.n_vocab,F=std::max(g_.n_ff,g_.n_ff_exp),D=g_.idx_dim,R=AttentionRows;
    const int C=(int)m_.context(), P=g_.idx_pool, raw_ring=(C+P-1)/P*P;
    const int M=Rmax*g_.n_used, W=g_.kv_lora+g_.rope_dim;
    const auto& en=m_.pack().engram;
    selected_stride_=g_.idx_top_k+P;
    auto row = [&](int width) { return take<float>((size_t)R*width); };
    const size_t small_bytes=small_.layout(g_,Rmax,nullptr);
    small_.layout(g_,Rmax,take<uint8_t>(small_bytes));
    logits_=take<float>((size_t)max_window()*V);
    bias_=take<float>(V); mask_=take<float>(V);
    qa_=row(Q); qan_=row(Q); q_=row(H*g_.qk_dim); kv_=row(W); qc_=row(H*W);
    olat_=row(H*g_.kv_lora); vo_=row(H*g_.v_dim); gate_=row(H*g_.v_dim);
    ik_=row(D); ikn_=row(D); iv_=row(D); ig_=row(D); iq_=row(g_.idx_heads*D); iw_=row(g_.idx_heads);
    scores_=take<float>((size_t)R*(C/P+1));
    gu_=row(2*F); h_=row(F);
    cpu_parts_=take<float>((size_t)M*L);
    engrows_=row(en.row_values*en.n_cols()); engkv_=row(5*E); valid_=row(1);
    engraw_=take<uint8_t>((size_t)R*en.row_bytes*en.n_cols());
    const int max_in=std::max({F,H*g_.v_dim,Q,E,L,en.n_cols()*en.row_values});
    q8_=take<uint8_t>(bk::native_q8_1_bytes(max_in,Rmax));
    xlat_q8_=take<uint8_t>(bk::native_q8_1_bytes(L,Rmax));
    expert_work_=take<uint8_t>(bk::native_expert_scratch_bytes(M,g_.n_ff_exp));
    const size_t aw=mla_attend_work_bytes(H,std::max(g_.window,selected_stride_),R);
    attwork_=take<uint8_t>(aw); check(cudaMemsetAsync(attwork_,0,aw,st_));
    meta_=take<int32_t>(6*R); selected_=take<int32_t>((size_t)R*selected_stride_);
    pick_=take<int32_t>(max_window()); penalty_=take<int32_t>(max_window()*kPenaltyWindowCap);
    grp_ptr_=take<uint64_t>(M); grp_start_=take<int32_t>(M+1); grp_num_=take<int32_t>(1);
    ent_tok_=take<int32_t>(M); ent_dst_=take<int32_t>(M);
    prefill::mmq::iota(small_.combine_map,M,st_);
    std::vector<int32_t> bounds(2*(R+1));
    if (m_.flags().prefill_chunk_limit!=Rmax && prefill::mmq::built()) {
        dense_=std::make_unique<prefill::mmq::Context>();
        dense_q8_=take<uint8_t>(prefill::mmq::q8_bytes(R,max_in));
        bounds_=take<int32_t>(bounds.size());
        for (int i=1;i<=R;++i) bounds[2*i+1]=i;
        mx(bounds_,bounds.data(),bounds.size()*4,cudaMemcpyHostToDevice);
    }
    uint64_t cell_bytes=0;
    if (m_.flags().vision) {
        rope_dev_=take<int32_t>((size_t)C*3);
        cell_bytes+=(size_t)C*3*sizeof(int32_t);
    }
    cells_.resize(g_.n_layers);
    // Keep the full rewind history, but expose only the active local window and pooled keys in VRAM.
    const int window_rows=g_.window+AttentionRows;
    uint8_t *host=nullptr, *mapped=nullptr;
    if (core::exp_flag("hy4_compact") && C>window_rows) {
        size_t bytes=0;
        for (int l=0;l<g_.n_layers;++l)
            bytes+=g_.swa[l]?(size_t)C*W*(m_.fp32()?4:2):(size_t)raw_ring*D*8;
        core::detail::HostMemory mem;
        const uint64_t reserve=std::max<uint64_t>(8ull<<30,platform::ram_reserve());
        if (!core::detail::host_available_memory(mem) || bytes>core::ram_tier_room(mem.available,reserve,true))
            throw std::runtime_error("insufficient RAM for compact KV history");
        check(cudaHostAlloc(reinterpret_cast<void**>(&host_cells_),bytes,cudaHostAllocMapped));
        check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped),host_cells_,0));
        host=host_cells_;
        log::info("basalt hy4flash","compact KV: %zu pinned bytes, %d local rows",bytes,window_rows);
    }
    for (int l=0;l<g_.n_layers;++l) {
        Cell& c=cells_[l]; c.row_bytes=(!g_.swa[l] && m_.fp8()) ? kFp8RowBytes : (size_t)W*(m_.fp32()?4:2);
        if (host && g_.swa[l]) {
            c.ring=window_rows;
            c.archive=host;
            host+=c.row_bytes*C;
        }
        const size_t bytes=c.row_bytes*(c.ring?c.ring:C);
        c.latent=take<uint8_t>(bytes); cell_bytes+=bytes;
        if (!g_.swa[l]) {
            const size_t count=(size_t)raw_ring*D;
            if (host) {
                c.iv=reinterpret_cast<float*>(host); c.ig=c.iv+count;
                c.mapped_iv=reinterpret_cast<float*>(mapped+(host-host_cells_)); c.mapped_ig=c.mapped_iv+count;
                host+=count*8;
            } else {
                c.iv=take<float>(count); c.ig=take<float>(count);
                cell_bytes+=count*8;
            }
            c.pool=take<uint16_t>((size_t)(C/P+1)*D);
            cell_bytes+=(size_t)(C/P+1)*D*2;
        }
    }
    int dev=0; check(cudaGetDevice(&dev)); core::LoadProgress::kv(core::LoadProgress::cuda(dev),cell_bytes,C);
    const int workers=m_.flags().pool_workers>0 ? m_.flags().pool_workers :
        std::max(1,(int)bk::cpu::physical_cores(false,m_.flags().pool_affinity).size());
    pool_=std::make_unique<bk::cpu::ExpertPool>(workers,m_.flags().pool_affinity);
    if (m_.flags().draft && max_window()>1) {
        previous_=take<float>(E);
        top_ids_=take<int>(max_window()*kSpecListMax);
        top_probs_=take<double>((size_t)max_window()*std::max(V,kSpecListMax));
        mtp_=std::make_unique<Mtp>(m_,st_,max_window()-1);
    }
    if (core::exp_flag("hy4_graph")) graphs_.resize(g_.n_layers);
    l2_=core::exp_flag("hy4_l2")!=0;
    profile_=core::exp_flag("hy4_profile")!=0;
    stable_decode_=m_.flags().diag_tier_frozen || core::exp_flag("hy4_fixed");
    sync();
}
model::Result Session::prepare() {
    if (prepared_) return {};
    std::string err;
    if (!m_.prepare_experts(err,mtp_?mtp_->host_expert_bytes():0)) return {model::Status::Error,err};
    try { decode_=std::make_unique<DecodeExperts>(m_,st_); }
    catch (const std::exception& e) { return failure(e); }
    prepared_=true;
    return {};
}
void Session::gemm(const DevTensor& t,const float* x,float* y,int ni,int no,int rows,int stride) {
    if (t.shape.size()!=2 || t.shape[0]!=(uint64_t)ni || t.shape[1]!=(uint64_t)no)
        throw std::runtime_error("projection shape mismatch");
    namespace mmq = prefill::mmq;
    if (dense_ && rows>Rmax && ni%512==0 && mmq::fits(t.type,no)) {
        mmq::Product p;
        p.w=t.ptr; p.type=t.type; p.w_rows=no; p.w_cols=ni;
        p.expert_bytes=mmq::matrix_bytes(t.type,no,ni); p.n=1;
        p.xq=dense_q8_; p.ld_dst=stride?stride:no;
        for (int i=0;i<rows;i+=AttentionRows) {
            const int n=std::min(AttentionRows,rows-i);
            mmq::quantize(x+(size_t)i*ni,nullptr,dense_q8_,t.type,ni,ni,n,st_);
            p.bounds=bounds_+2*n; p.total_rows=p.max_rows=n;
            p.dst=y+(size_t)i*p.ld_dst;
            dense_->run(p,st_);
        }
        return;
    }
    if (stride) throw std::runtime_error("strided projection requires MMQ");
    for (int i=0;i<rows;i+=Rmax) {
        const int n=std::min(Rmax,rows-i);
        const auto* in=x+(size_t)i*ni;
        auto* out=y+(size_t)i*no;
        if (t.type==30) bk::bf16_gemv_fp32_mmvf_cols(in,(const uint16_t*)t.ptr,out,ni,no,n,st_);
        else if (t.type==0) bk::f32_gemv_mmvf_cols(in,(const float*)t.ptr,out,ni,no,n,st_);
        else {
            if (!bk::native_mmvq_supported(t.type)) throw std::runtime_error("unsupported projection type");
            bk::native_quantize_q8_1(in,q8_,ni,n,st_);
            bk::native_mmvq(t.type,t.ptr,q8_,out,ni,no,n,st_);
        }
    }
}
void Session::rewind_rope(int64_t pos) {
    rope_.rewind(pos);
    rope_uploaded_=rope_.has_image()?std::min(rope_uploaded_,pos):0;
}
void Session::upload_rope() {
    if (!rope_.has_image()) {
        rope_uploaded_=0;
        return;
    }
    if (!rope_dev_) throw std::runtime_error("no image rotary table");
    const int64_t end=rope_.size();
    if (rope_uploaded_>=end) return;
    std::vector<int32_t> table;
    table.reserve((size_t)(end-rope_uploaded_)*3);
    for (int64_t c=rope_uploaded_;c<end;++c) {
        const auto& p=rope_.at(c);
        table.insert(table.end(),{p.t,p.h,p.w});
    }
    mx(rope_dev_+(size_t)rope_uploaded_*3,table.data(),table.size()*sizeof(int32_t),cudaMemcpyHostToDevice);
    sync();
    rope_uploaded_=end;
}
void Session::place_rope(int64_t pos,int R,const ImageRows* image) {
    if (!m_.flags().vision) return;
    if (pos>rope_.size()) throw std::runtime_error("missing rotary prefix");
    rewind_rope(pos);
    for (int t=0;t<R;++t) {
        if (image) rope_.push_row(image->rope_start,image->nx,image->offset+t);
        else rope_.push_text();
    }
    upload_rope();
}
void Session::run(const int32_t* tokens,int R,int64_t pos,bool head,const ImageRows* image,Prompt* prompt) {
    if (!cache_valid_) throw std::runtime_error("invalid expert cache after failed restore");
    Rows& b=prompt?prompt->rows:small_;
    if (pos<0 || pos>(int64_t)history_.size() || R<=0 || R>(prompt?prompt->capacity:Rmax) || pos+R>m_.context() || (stale_ && pos>0))
        throw std::runtime_error("invalid token position or stale state");
    if (m_.flags().vision && pos>rope_.size()) throw std::runtime_error("invalid rotary position");
    if (auto r=prepare(); !r.ok()) throw std::runtime_error(r.message);
    const int E=g_.n_embd;
    std::vector<float> emb;
    const float* input=nullptr;
    if (image) {
        if (!m_.flags().vision || !image->rows || head) throw std::runtime_error("invalid image rows");
        input=image->rows;
    } else {
        if (!tokens) throw std::runtime_error("missing input tokens");
        emb.resize((size_t)R*E);
        for (int t=0;t<R;++t)
            if (!m_.embedding_row(tokens[t],emb.data()+(size_t)t*E)) throw std::runtime_error("invalid embedding token");
        input=emb.data();
    }
    prefill_only_=!head;
    stale_=true; logits_valid_=false;
    if (host_cells_) {
        const int first=std::max(0,(int)pos-g_.window);
        if (first<window_floor_) {
            for (const auto& c:cells_) if (c.ring) move_window(c,first,(int)pos-first,true);
            window_floor_=first;
        }
        window_floor_=std::max(window_floor_,(int)pos+R-g_.window-AttentionRows);
    }
    place_rope(pos,R,image);
    history_.resize(pos);
    if (image) history_.insert(history_.end(),R,-1);
    else history_.insert(history_.end(),tokens,tokens+R);
    EngramBatch engram_batch(m_.engram_reader(),st_);
    engram_batch.issue(m_.pack().engram,history_,R,(int)pos);
    mx(b.cur,input,(size_t)R*E*sizeof(float),cudaMemcpyHostToDevice);
    fill_streams(b.cur,E,R,b.x,st_);
    bk::HcPlainArgs hc; hc.n_embd=E; hc.rms_eps=g_.rms_eps; hc.hc_eps=g_.hc_eps; hc.magnitude=g_.hc_magnitude;
    for (int l=0;l<g_.n_layers;++l) {
        if (prompt && l>0 && prompt->request.live)
            prompt->request.live(prompt->offset+(int)((int64_t)R*l/g_.n_layers));
        engram(l,R,engram_batch,b.x);
        const bool replay=head && R==1 && !graphs_.empty() && g_.swa[l] && !cell_rope();
        auto block=[&] {
            if (m_.directions()) remove_directions(b.x,m_.directions()+(size_t)l*8*E,R,E,st_);
            bk::hc_mixes_plain(b.x,f(l,"hc_attn_fn.weight"),f(l,"hc_attn_scale.weight"),f(l,"hc_attn_base.weight"),R,8,hc,b.hcwork,b.coef,st_);
            bk::hc_pre_rms_norm(b.x,b.coef,bk::kHcCoef,f(l,"attn_norm.weight"),R,E,g_.rms_eps,nullptr,b.xn,st_);
            for (int i=0;i<R;i+=AttentionRows)
                attention(l,std::min(AttentionRows,R-i),(int)pos+i,b.xn+(size_t)i*E,b.out+(size_t)i*E,replay);
            bk::rms_norm_rows(b.out,f(l,"post_attention_norm.weight"),R,E,g_.rms_eps,b.cur,st_);
            bk::hc_post(b.cur,b.x,b.coef,bk::kHcCoef,R,E,b.other,st_);
            bk::hc_mixes_plain(b.other,f(l,"hc_ffn_fn.weight"),f(l,"hc_ffn_scale.weight"),f(l,"hc_ffn_base.weight"),R,8,hc,b.hcwork,b.coef,st_);
            bk::hc_pre_rms_norm(b.other,b.coef,bk::kHcCoef,f(l,"ffn_norm.weight"),R,E,g_.rms_eps,nullptr,b.xn,st_);
        };
        if (replay) {
            // Only the metadata changes between text rows on sliding-window layers.
            attention_meta(l,R,(int)pos);
            auto& graph=graphs_[l];
            std::string err;
            if (!graph.valid()) {
                if (!graph.begin(st_,err)) throw std::runtime_error(err);
                try { block(); }
                catch (...) {
                    cudaGraph_t abandoned=nullptr;
                    cudaStreamEndCapture(st_,&abandoned);
                    if (abandoned) cudaGraphDestroy(abandoned);
                    throw;
                }
                if (!graph.end(st_,err)) throw std::runtime_error(err);
            }
            if (!graph.launch(st_,err)) throw std::runtime_error(err);
            if (cells_[l].ring) move_window(cells_[l],(int)pos,R,false);
        } else block();
        std::swap(b.x,b.other);
        ffn(l,R,b,prompt);
        bk::rms_norm_rows(b.out,f(l,"post_ffw_norm.weight"),R,E,g_.rms_eps,b.cur,st_);
        bk::hc_post(b.cur,b.x,b.coef,bk::kHcCoef,R,E,b.other,st_); std::swap(b.x,b.other);
    }
    decode_->finish_pending();
    if (mtp_ && image) {
        mtp_->reset();
        next_observation_=-1;
    }
    if (head || (mtp_ && !image)) {
        const int rows=std::min(R,AttentionRows);
        float* last=b.x+(size_t)(R-rows)*4*E;
        if (m_.directions()) remove_directions(last,m_.directions()+(size_t)g_.n_layers*8*E,rows,E,st_);
        bk::hc_mixes_plain(last,f("output_hc_fn.weight"),f("output_hc_scale.weight"),f("output_hc_base.weight"),rows,4,hc,b.hcwork,b.coef,st_);
        bk::hc_pre_rms_norm(last,b.coef,4,f("output_norm.weight"),rows,E,g_.rms_eps,nullptr,b.xn,st_);
        if (mtp_ && next_observation_==pos && rows==R) mtp_->observe(previous_,tokens,pos,1);
        next_observation_=-1;
        if (head) {
            gemm(m_.tensor("output.weight"),b.xn,logits_,E,g_.n_vocab,R);
            last_pos_=pos;
            last_rows_=R;
            logits_valid_=true;
        } else {
            mtp_->observe(b.xn,tokens+R-rows+1,pos+R-rows+1,rows-1);
            mx(previous_,b.xn+(size_t)(rows-1)*E,E*sizeof(float),cudaMemcpyDeviceToDevice);
            next_observation_=pos+R;
        }
    }
    check(cudaGetLastError()); sync(); stale_=false;
}
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    try {
        if (r.n_tokens<0 || (r.n_tokens && !r.tokens)) throw std::runtime_error("invalid prefill request");
        prefill(r,nullptr);
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::encode_image(const uint8_t* data,size_t bytes,std::vector<float>& rows,int& n_rows,int& nx,int& ny) {
    if (!m_.encoder().staged()) return {model::Status::NotImplemented,"hy4flash: started without --vision"};
    try {
        vision::Image img;
        ImagePlan plan;
        std::string err;
        if (!vision::decode_image(data,bytes,img,err) || !plan_image(img.w,img.h,plan,err) ||
            !m_.encoder().encode(img,plan,rows,n_rows,nx,ny,err))
            throw std::runtime_error(err);
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::prefill_embeddings(const float* rows,int n_rows,int nx,int ny,int64_t pos) {
    if (!m_.flags().vision) return {model::Status::NotImplemented,"hy4flash: started without --vision"};
    try {
        const int64_t merged=((int64_t)nx-1)*ny;
        if (!rows || nx<2 || ny<1 || n_rows<=0 || (int64_t)nx*ny!=n_rows ||
            merged<vision_geometry().min_tokens || merged>vision_geometry().max_tokens ||
            pos<0 || pos>(int64_t)history_.size() || pos>rope_.size() || pos+n_rows>m_.context() ||
            (stale_ && pos>0))
            throw std::runtime_error("invalid image block or position");
        const int32_t start=pos?rope_.at(pos-1).last()+1:0;
        model::PrefillRequest r;
        r.n_tokens=n_rows; r.pos=pos;
        const ImageRows image{rows,start,nx,0};
        prefill(r,&image);
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::set_logit_bias(const float* bias) {
    try { bias_on_=bias!=nullptr; if (bias) { mx(bias_,bias,(size_t)g_.n_vocab*4,cudaMemcpyHostToDevice); sync(); } return {}; }
    catch (const std::exception& e) { return failure(e); }
}
model::Result Session::resample_row(int row,const float* bias,int32_t& token) {
    try {
        if (row<0 || row>=last_rows_ || !logits_valid_) throw std::runtime_error("invalid logits row");
        auto sp=sampling_;
        if (bias) { mx(mask_,bias,(size_t)g_.n_vocab*4,cudaMemcpyHostToDevice); sp.logit_bias=mask_; }
        draw(sp,&token,row,1,false); return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::copy_logits(float* out) {
    try { if (!out || !logits_valid_) throw std::runtime_error("no logits"); mx(out,logits_+(size_t)(last_rows_-1)*g_.n_vocab,(size_t)g_.n_vocab*4,cudaMemcpyDeviceToHost); sync(); return {}; }
    catch (const std::exception& e) { return failure(e); }
}
model::Result Session::set_history(const int32_t* tokens,int64_t n) {
    if (n<0 || n>m_.context() || (n && !tokens)) return {model::Status::Error,"invalid history"};
    if (m_.flags().vision && rope_.size()!=n) return {model::Status::Error,"invalid rotary history"};
    proposal_count_=0;
    next_observation_=-1;
    if (mtp_) mtp_->reset();
    if (n) history_.assign(tokens,tokens+n); else history_.clear();
    if (m_.flags().vision)
        for (int64_t i=0;i<n;++i) if (rope_.image_at(i)) history_[(size_t)i]=-1;
    return {};
}
model::Result Session::save_running(uint8_t* host,int64_t pos) {
    if (!host || stale_ || pos<0 || pos>(int64_t)history_.size() || (m_.flags().vision && pos>rope_.size()))
        return {model::Status::Error,"invalid checkpoint"};
    memcpy(host,&pos,sizeof(pos)); return {};
}
model::Result Session::restore_running(const uint8_t* host,int64_t pos) {
    int64_t saved=-1;
    if (host) memcpy(&saved,host,sizeof(saved));
    if (saved!=pos || pos<0 || pos>(int64_t)history_.size() || (m_.flags().vision && pos>rope_.size()))
        return {model::Status::Error,"invalid checkpoint"};
    if (mtp_) mtp_->reset();
    proposal_count_=0;
    next_observation_=-1;
    rewind_rope(pos);
    history_.resize(pos); stale_=false; logits_valid_=false; return {};
}
size_t Session::cells_bytes(int64_t positions) const {
    if (positions<0 || positions>m_.context()) return 0;
    size_t bytes=0;
    for (const auto& c:cells_) bytes+=(size_t)positions*(c.row_bytes+(c.iv?g_.idx_dim*8:0));
    if (m_.flags().vision) bytes+=(size_t)positions*sizeof(RopePos);
    return bytes;
}
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv,int64_t positions) {
    try {
        if (stale_ || positions<0 || positions>(int64_t)history_.size() ||
            (m_.flags().vision && positions>rope_.size()))
            throw std::runtime_error("invalid cell checkpoint");
        sync();
        kv.clear();
        auto down=[&](core::ConversationBuffer& to,const void* src,size_t bytes,bool host) {
            to.resize_for_overwrite(bytes);
            if (!to.visit(0,bytes,[&](uint8_t* p,size_t n,size_t at) {
                if (host) { std::memcpy(p,(const uint8_t*)src+at,n); return true; }
                return cudaMemcpy(p,(const uint8_t*)src+at,n,cudaMemcpyDeviceToHost)==cudaSuccess;
            })) throw std::runtime_error("saving positional cache failed");
        };
        for (const auto& c:cells_) {
            core::ConversationKv k;
            k.cells=positions; k.page_size=1; k.heads=1; k.head_dim=g_.kv_lora+g_.rope_dim;
            k.format=c.row_bytes==kFp8RowBytes?1:(m_.fp32()?2:3);
            down(k.k,c.archive?c.archive:c.latent,(size_t)positions*c.row_bytes,c.archive!=nullptr);
            if (c.iv) {
                // Both indexer projections are positional. Their pooled keys can be recomputed after a cut.
                const size_t raw=(size_t)positions*g_.idx_dim*4;
                down(k.v,c.iv,raw,host_cells_!=nullptr); down(k.k_scale,c.ig,raw,host_cells_!=nullptr);
            }
            kv.push_back(std::move(k));
        }
        if (m_.flags().vision) {
            core::ConversationKv k;
            k.cells=positions; k.page_size=1; k.heads=1; k.head_dim=4; k.format=kRopeCellFormat;
            const size_t bytes=(size_t)positions*sizeof(RopePos);
            k.k.resize_for_overwrite(bytes);
            const auto* from=reinterpret_cast<const uint8_t*>(rope_.records().data());
            if (!k.k.visit(0,bytes,[&](uint8_t* p,size_t n,size_t at) {
                std::memcpy(p,from+at,n);
                return true;
            })) throw std::runtime_error("saving rotary cache failed");
            kv.push_back(std::move(k));
        }
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv,int64_t positions) {
    try {
        const size_t entries=cells_.size()+(m_.flags().vision?1:0);
        if (positions<0 || positions>m_.context() || kv.size()!=entries)
            throw std::runtime_error("invalid positional checkpoint");
        stale_=true;
        proposal_count_=0;
        next_observation_=-1;
        if (mtp_) mtp_->reset();
        if (m_.flags().vision) {
            const auto& k=kv.back();
            const size_t bytes=(size_t)positions*sizeof(RopePos);
            if (k.format!=kRopeCellFormat || k.cells!=positions || k.page_size!=1 || k.k.size()!=bytes ||
                !k.v.empty() || !k.k_scale.empty() || !k.v_scale.empty() || !k.pooled.empty())
                throw std::runtime_error("invalid rotary cache format");
            std::vector<RopePos> records((size_t)positions);
            if (!k.k.read(records.data(),0,bytes) || !rope_.restore(records))
                throw std::runtime_error("invalid rotary cache");
            rope_uploaded_=0;
            upload_rope();
        }
        sync();
        auto up=[&](void* dst,const core::ConversationBuffer& from,size_t bytes,bool host) {
            if (from.size()!=bytes || !from.visit(0,bytes,[&](const uint8_t* p,size_t n,size_t at) {
                if (host) { std::memcpy((uint8_t*)dst+at,p,n); return true; }
                return cudaMemcpy((uint8_t*)dst+at,p,n,cudaMemcpyHostToDevice)==cudaSuccess;
            })) throw std::runtime_error("restoring positional cache failed");
        };
        const int P=g_.idx_pool,D=g_.idx_dim,ring=((int)m_.context()+P-1)/P*P;
        for (size_t l=0;l<cells_.size();++l) {
            const auto& c=cells_[l]; const auto& k=kv[l];
            const int format=c.row_bytes==kFp8RowBytes?1:(m_.fp32()?2:3);
            if (k.format!=format || k.cells!=positions || k.page_size!=1)
                throw std::runtime_error("positional checkpoint format mismatch");
            up(c.archive?c.archive:c.latent,k.k,(size_t)positions*c.row_bytes,c.archive!=nullptr);
            if (c.iv) {
                const size_t raw=(size_t)positions*D*4;
                up(c.iv,k.v,raw,host_cells_!=nullptr); up(c.ig,k.k_scale,raw,host_cells_!=nullptr);
                IndexerArgs ia; ia.heads=g_.idx_heads; ia.dim=D; ia.pool=P; ia.rope_base=g_.rope_base; ia.eps=g_.rms_eps;
                ia.cell_rope=cell_rope(); ia.sec_h=kMropeH; ia.sec_w=kMropeW;
                idx_pool(c.mapped_iv?c.mapped_iv:c.iv,c.mapped_ig?c.mapped_ig:c.ig,f((int)l,"indexer_compressor_ape.weight"),f((int)l,"indexer_compressor_norm.weight"),
                         ia,ring,0,(int)(positions/P),c.pool,st_);
            }
        }
        window_floor_=(int)positions;
        sync(); history_.resize(positions); stale_=false; logits_valid_=false;
        return {};
    } catch (const std::exception& e) { return failure(e); }
}
std::string Session::info_words() const {
    std::string info="expert_slots="+std::to_string(m_.cache().slots());
    if (decode_) info+=" "+decode_->info_words();
    if (mtp_) {
        const auto draft=mtp_->info_words();
        if (!draft.empty()) info+=" "+draft;
    }
    return info;
}
std::unique_ptr<model::ModelSession> make_session(Hy4Model& m) {
    auto s=std::make_unique<Session>(m); s->init(); return s;
}
} // namespace basalt::models::hy4flash
