#include "models/hy4flash/session.hpp"
#include "models/hy4flash/engram.hpp"
#include "basalt/kernels/row_norm.hpp"
#include <algorithm>
#include <cmath>
#include <exception>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace bk = basalt::kernels;

void Session::attention(int l,int R,int pos) {
    const int H=g_.heads[l], E=g_.n_embd, V=H*g_.v_dim, Q=g_.q_lora, K=g_.kv_lora, W=K+g_.rope_dim;
    const bool swa=g_.swa[l], fp8=!swa&&m_.fp8();
    Cell& c=cells_[l];
    MlaArgs a; a.heads=H; a.nope=g_.qk_dim-g_.rope_dim; a.rope=g_.rope_dim; a.rank=K;
    a.rope_base=swa?g_.rope_base_swa:g_.rope_base; a.scale=1.0f/std::sqrt((float)g_.qk_dim); a.rms_eps=g_.rms_eps;
    a.cell_rope=cell_rope(); a.sec_h=kMropeH; a.sec_w=kMropeW;
    gemm(l,"attn_q_a.weight",xn_,qa_,E,Q,R);
    bk::rms_norm_rows(qa_,f(l,"attn_q_a_norm.weight"),R,Q,g_.rms_eps,qan_,st_);
    gemm(l,"attn_q_b.weight",qan_,q_,Q,H*g_.qk_dim,R);
    gemm(l,"attn_kv_a_mqa.weight",xn_,kv_,E,W,R);
    std::array<int32_t, Rmax*3> meta{};
    const int P=g_.idx_pool, keep=g_.idx_top_k/P-(g_.idx_select_tail?1:0);
    bool selecting=false;
    for (int t=0;t<R;++t) {
        const int at=pos+t, pools=at/P;
        meta[2*Rmax+t]=at;
        if (swa) {
            meta[t]=std::max(0,at+1-g_.window);
            meta[Rmax+t]=at+1-meta[t];
        } else {
            selecting |= pools>keep;
            meta[Rmax+t]=pools>keep?keep*P+at%P+1:at+1;
        }
    }
    mx(meta_,meta.data(),sizeof(meta),cudaMemcpyHostToDevice);
    const auto& kb=m_.tensor(l,"attn_k_b.weight");
    if (kb.type!=8) throw std::runtime_error("k_b must be Q8_0");
    const float* kvnorm=f(l,"attn_kv_a_norm.weight");
    if (fp8) mla_query(kb.ptr,q_,kv_,kvnorm,a,meta_+2*Rmax,R,0,qc_,c.latent,st_);
    else if (m_.fp32()) mla_query(kb.ptr,q_,kv_,kvnorm,a,meta_+2*Rmax,R,0,qc_,(float*)c.latent,st_);
    else mla_query(kb.ptr,q_,kv_,kvnorm,a,meta_+2*Rmax,R,0,qc_,(uint16_t*)c.latent,st_);
    if (!swa) {
        const int D=g_.idx_dim, N=g_.idx_heads, ring=((int)m_.context()+P-1)/P*P;
        IndexerArgs ia; ia.heads=N; ia.dim=D; ia.pool=P; ia.rope_base=g_.rope_base; ia.eps=g_.rms_eps;
        ia.cell_rope=cell_rope(); ia.sec_h=kMropeH; ia.sec_w=kMropeW;
        gemm(l,"indexer.attn_k.weight",xn_,ik_,E,D,R);
        bk::rms_norm_rows(ik_,f(l,"indexer.k_norm.weight"),R,D,g_.rms_eps,ikn_,st_);
        gemm(l,"indexer_compressor_value.weight",ikn_,iv_,D,D,R);
        gemm(l,"indexer_compressor_gate.weight",ikn_,ig_,D,D,R);
        mx(c.iv+(size_t)pos*D,iv_,(size_t)R*D*4,cudaMemcpyDeviceToDevice);
        mx(c.ig+(size_t)pos*D,ig_,(size_t)R*D*4,cudaMemcpyDeviceToDevice);
        // A group is complete when its last row is among the new rows.
        const int g0=pos/P, g1=(pos+R)/P;
        if (g1>g0) idx_pool(c.iv,c.ig,f(l,"indexer_compressor_ape.weight"),f(l,"indexer_compressor_norm.weight"),
                            ia,ring,g0*P,g1-g0,c.pool,st_);
        if (selecting) {
            gemm(l,"indexer.attn_q_b.weight",qan_,iq_,Q,N*D,R);
            idx_rope_heads(iq_,ia,pos,R,st_);
            f32_gemm_rows(xn_,f(l,"indexer.proj.weight"),N,E,1.0f/std::sqrt((float)(N*D)),R,iw_,st_);
            for (int t=0;t<R;++t) {
                const int at=pos+t,pools=at/P;
                if (pools<=keep) continue;
                idx_scores(iq_+(size_t)t*N*D,iw_+(size_t)t*N,c.pool,pools,ia,scores_,st_);
                idx_select(scores_,pools,keep,P,pools*P,at%P+1,selected_+(size_t)t*selected_stride_,st_);
            }
        }
    }
    const float* sinks=f(l,"attn_sinks.weight");
    for (int t=0;t<R;++t) {
        RowSpans rs; rs.firsts=meta_+t; rs.counts=meta_+Rmax+t;
        if (!swa && (pos+t)/P>keep) rs.cells=selected_+(size_t)t*selected_stride_;
        rs.cells_stride=selected_stride_;
        const float* q=qc_+(size_t)t*H*W;
        float* o=olat_+(size_t)t*H*K;
        const int max_cells=swa?g_.window:selected_stride_;
        if (fp8) mla_attend(q,c.latent,rs,1,sinks,a,0,max_cells,attwork_,o,st_);
        else if (m_.fp32()) mla_attend(q,(const float*)c.latent,rs,1,sinks,a,0,max_cells,attwork_,o,st_);
        else mla_attend(q,(const uint16_t*)c.latent,rs,1,sinks,a,0,max_cells,attwork_,o,st_);
    }
    const auto& vb=m_.tensor(l,"attn_v_b.weight");
    if (vb.type!=8) throw std::runtime_error("v_b must be Q8_0");
    q8_0_heads_gemv(vb.ptr,olat_,K,H*K,H,g_.v_dim,K,R,vo_,st_);
    gemm(l,"attn_gate.weight",xn_,gate_,E,V,R);
    mul_sigmoid(gate_,vo_,R*V,st_);
    gemm(l,"attn_output.weight",vo_,att_,V,E,R);
}
Session::EngramBatch::EngramBatch(ngram::PleReader& r,cudaStream_t st)
    : reader(r),stream(st),exceptions(std::uncaught_exceptions()) {}
Session::EngramBatch::~EngramBatch() {
    if (std::uncaught_exceptions()>exceptions) cudaStreamSynchronize(stream);
    for (auto& read:reads) {
        if (!read.pending) continue;
        try {
            std::string ignored;
            reader.collect(read.ticket,ignored);
        } catch (...) {
            // Without a completed collect, closing the reader joins its outstanding I/O.
            reader.close();
            break;
        }
    }
}
void Session::EngramBatch::issue(const EngramInfo& en,const std::vector<int32_t>& history,int R,int pos) {
    // No image embedding has an Engram contribution, and its -1 history pads subsequent text hashes.
    if (std::all_of(history.begin()+pos,history.begin()+pos+R,[](int32_t token) { return token<0; })) return;
    if (!reader.is_open()) throw std::runtime_error("Engram reader is closed");
    const int cols=en.n_cols(),W=en.row_values;
    reads.resize(en.layers.size());
    std::vector<uint32_t> ids((size_t)R*cols);
    for (size_t e=0;e<reads.size();++e) {
        auto& read=reads[e];
        read.layer=en.layers[e];
        read.valid.resize(R);
        read.raw.resize((size_t)R*cols*W);
        for (int t=0;t<R;++t) {
            const int at=pos+t;
            const int32_t p1=at>=1?history[at-1]:-1,p2=at>=2?history[at-2]:-1;
            engram_ids(en,(int)e,history[at],p1,p2,at,false,ids.data()+(size_t)t*cols,read.valid[t]);
        }
        try {
            read.ticket=reader.issue(ids.data(),ids.size(),read.raw.data());
            read.pending=true;
        } catch (...) {
            // The reader may have queued part of a ticket before throwing.
            reader.close();
            for (auto& other:reads) other.pending=false;
            throw;
        }
    }
}
Session::EngramBatch::Read* Session::EngramBatch::get(int layer) {
    const auto it=std::find_if(reads.begin(),reads.end(),[&](const Read& r) { return r.layer==layer; });
    if (it==reads.end()) return nullptr;
    if (!it->pending) throw std::runtime_error("Engram ticket already consumed");
    std::string err;
    const bool ok=reader.collect(it->ticket,err);
    it->pending=false;
    if (!ok) throw std::runtime_error("Engram read: "+err);
    return &*it;
}
void Session::engram(int l,int R,EngramBatch& batch) {
    const auto* read=batch.get(l);
    if (!read) return;
    const auto& en=m_.pack().engram;
    const int cols=en.n_cols(),W=en.row_values;
    mx(engraw_,read->raw.data(),read->raw.size(),cudaMemcpyHostToDevice);
    mx(valid_,read->valid.data(),read->valid.size()*4,cudaMemcpyHostToDevice);
    engram_norm_e4m3(engraw_,f(l,"engram_lookup_norm.weight"),valid_,R,cols,W,engrows_,st_);
    gemm(l,"engram_kv.weight",engrows_,engkv_,cols*W,5*g_.n_embd,R);
    EngramArgs a; a.n_embd=g_.n_embd;
    engram_apply(engkv_,f(l,"engram_kv_b.weight"),f(l,"engram_gate.weight"),f(l,"engram_pre_gamma.weight"),
                 f(l,"engram_hc_scale.weight"),valid_,R,a,x_,st_);
    sync();
}

} // namespace basalt::models::hy4flash
