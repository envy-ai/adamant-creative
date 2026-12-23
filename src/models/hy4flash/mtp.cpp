#include "models/hy4flash/mtp.hpp"
#include "models/hy4flash/model.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/direct_upload.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace bk = basalt::kernels;

namespace {
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("hy4flash MTP: " + why);
}
constexpr int kRows = 8;
}

struct Mtp::Impl {
    Impl(Hy4Model& model, cudaStream_t stream, int drafts)
        : m(model), g(model.geo()), st(stream), max_drafts(drafts),
          prefix("blk." + std::to_string(g.n_layers) + ".") {}
    ~Impl() {
        if (host_experts) cudaStreamSynchronize(st);
        for (auto* p : alloc) cudaFree(p);
        if (host_experts) cudaFreeHost(host_experts);
    }

    Hy4Model& m;
    const Geometry& g;
    cudaStream_t st;
    int max_drafts;
    std::string prefix;
    core::WeightTable dense;
    std::map<std::string, DevTensor> quant;
    bk::NativeExpertLayout experts_layout;
    std::vector<void*> alloc;
    MlaArgs a;
    IndexerArgs ia;
    int context = 0, raw_ring = 0, keep = 0, max_cells = 0;
    int64_t base = -1, end = -1;

    uint8_t *experts, *kv_cells, *q8, *expert_work, *attwork, *prob_work;
    float *emb, *norm, *cat, *residual, *xn, *part, *draft_hidden;
    float *qa, *qan, *q, *kv, *qc, *olat, *vo, *gate;
    float *ik, *ikn, *index_values, *index_gates, *iq, *iw, *scores;
    float *route_logits, *weights, *lat, *parts, *lat_out, *gu, *shared, *logits;
    uint16_t* pooled;
    int32_t *meta, *selected, *route_ids, *group_starts, *group_count, *entry_tok, *entry_dst, *pick;
    unsigned long long* group_ptr;
    bk::LogprobItem* logprob;
    std::vector<float> host_emb;
    std::vector<int32_t> host_ids;
    std::vector<unsigned long long> host_ptr;
    uint8_t* host_experts = nullptr;
    size_t host_expert_bytes = 0;
    std::vector<int> expert_slots, slot_experts;
    std::vector<uint64_t> slot_seen;
    std::vector<uint8_t> routed;
    uint64_t expert_hits = 0, expert_loads = 0, expert_clock = 0;

    template<class T> T* take(size_t n) {
        void* p = nullptr;
        check(cudaMalloc(&p,n*sizeof(T)));
        alloc.push_back(p);
        return static_cast<T*>(p);
    }
    void copy(void* dst,const void* src,size_t bytes,cudaMemcpyKind kind) {
        check(cudaMemcpyAsync(dst,src,bytes,kind,st));
    }
    void sync() { check(cudaStreamSynchronize(st)); }

    const float* f(const char* suffix, int n0, int n1=0) const {
        const auto* w=dense.find(prefix+suffix);
        require(w && w->resident && w->data && w->kind==core::WeightKind::F32 && w->ne0==n0 &&
                w->ne1==n1 && w->bytes==(size_t)n0*std::max(1,n1)*sizeof(float),std::string("invalid F32 tensor ")+suffix);
        return static_cast<const float*>(w->data);
    }
    const DevTensor& qweight(const char* suffix, int ni, int no, int nh=0) const {
        const auto it=quant.find(prefix+suffix);
        const std::vector<uint64_t> shape=nh?std::vector<uint64_t>{(uint64_t)ni,(uint64_t)no,(uint64_t)nh}:
                                            std::vector<uint64_t>{(uint64_t)ni,(uint64_t)no};
        require(it!=quant.end() && it->second.shape==shape && it->second.type==8,std::string("invalid Q8_0 tensor ")+suffix);
        return it->second;
    }
    void gemm(const char* suffix,const float* x,float* y,int ni,int no,int rows=1) {
        const auto& w=qweight(suffix,ni,no);
        bk::native_quantize_q8_1(x,q8,ni,rows,st);
        bk::native_mmvq(w.type,w.ptr,q8,y,ni,no,rows,st);
    }
    void norm_rows(const float* x,const char* suffix,float* y,int width,int rows=1) {
        bk::rms_norm_rows(x,f(suffix,width),rows,width,g.rms_eps,y,st);
    }
    void load_experts(core::DirectUploader& uploader) {
        const auto& pack=m.pack();
        auto range=pack.file.range("mtp/experts");
        std::vector<uint8_t> raw;
        std::string err;
        require(!range.empty() && pack.file.read("mtp/experts.layout",raw,err),"missing expert layout");
        std::istringstream in(std::string(raw.begin(),raw.end()));
        std::string line;
        int version=0, layer=-1, gu_type=-1, down_type=-1, up_type=-1;
        uint64_t offset=0, bytes=0;
        while (std::getline(in,line)) {
            if (line.rfind("# experts v",0)==0) version=std::stoi(line.substr(11));
            if (line.empty() || line[0]=='#') continue;
            require(layer<0,"expected one prediction expert layer");
            std::istringstream row(line);
            require(bool(row>>layer>>gu_type>>down_type>>offset>>bytes),"bad expert layout");
            if (version>=7) require(bool(row>>up_type),"missing expert up type");
        }
        const auto* geometry=pack.file.meta().get("geometry");
        const auto* clamps=geometry?geometry->get("swiglu_clamp_exp"):nullptr;
        const float clamp=clamps && (size_t)layer<clamps->items.size()?(float)clamps->items[layer].num():10.f;
        require(layer==g.n_layers && version>=5 &&
                bk::native_expert_supported(gu_type,down_type,g.n_latent,g.n_ff_exp,up_type),"unsupported expert layout");
        experts_layout=bk::native_expert_layout(gu_type,down_type,g.n_latent,g.n_ff_exp,clamp,up_type);
        require(bytes==experts_layout.bytes && bytes && offset<=range.bytes && bytes<=(range.bytes-offset)/g.n_expert,
                "expert layout exceeds section");
        require(bytes<=std::numeric_limits<size_t>::max()/(size_t)g.n_expert,"expert byte count too large");
        const size_t total=(size_t)bytes*g.n_expert;
        const double setting=core::exp_flag("hy4_mtp_slots",g.n_expert);
        require(std::isfinite(setting) && setting>=0 && setting<=g.n_expert && setting==std::floor(setting),
                "hy4_mtp_slots must be an integer from 0 to "+std::to_string(g.n_expert));
        const int requested=(int)setting;
        if (requested==g.n_expert) {
            experts=take<uint8_t>(total);
            if (!uploader.upload(range.path,range.offset+offset,total,experts,err)) throw std::runtime_error(err);
            return;
        }

        // Keep each expert available for DMA; the working slots hold every route of a draft at once.
        core::detail::HostMemory mem;
        const uint64_t reserve=std::max<uint64_t>(8ull<<30,platform::ram_reserve());
        require(core::detail::host_available_memory(mem),"cannot size host expert copy");
        require(total<=core::ram_tier_room(mem.available,reserve,true),"insufficient RAM for pinned prediction experts");
        require(!m.flags().resident_budget || total<=m.flags().resident_budget,
                "pinned prediction experts exceed --resident-budget-gib");
        check(cudaHostAlloc(reinterpret_cast<void**>(&host_experts),total,cudaHostAllocDefault));
        host_expert_bytes=total;
        for (size_t at=0;at<total;) {
            const size_t count=std::min(total-at,core::DirectUploader::kChunk);
            const auto* src=uploader.staged(range.path,range.offset+offset+at,count,err);
            if (!src) throw std::runtime_error(err);
            std::memcpy(host_experts+at,src,count);
            at+=count;
        }
        const int slots=std::max(requested,g.n_used);
        const size_t device_bytes=(size_t)bytes*slots;
        experts=take<uint8_t>(device_bytes);
        expert_slots.assign(g.n_expert,-1);
        slot_experts.assign(slots,-1);
        slot_seen.assign(slots,0);
        routed.resize(g.n_expert);
        log::info("basalt hy4flash","MTP expert slots %d (requested %d), device %llu bytes, pinned RAM %llu bytes",
                  slots,requested,(unsigned long long)device_bytes,(unsigned long long)host_expert_bytes);
    }

    void expert_pointers() {
        for (int e:host_ids) require(e>=0 && e<g.n_expert,"invalid route");
        if (!host_experts) {
            for (size_t j=0;j<host_ids.size();++j)
                host_ptr[j]=(unsigned long long)(experts+(size_t)host_ids[j]*experts_layout.bytes);
            return;
        }

        // Protect all experts selected for the current grouped kernel, including later hits.
        std::fill(routed.begin(),routed.end(),0);
        for (int e:host_ids) routed[e]=1;
        const size_t bytes=experts_layout.bytes;
        for (size_t j=0;j<host_ids.size();++j) {
            const int e=host_ids[j];
            int slot=expert_slots[e];
            if (slot>=0) {
                ++expert_hits;
            } else {
                for (int i=0;i<(int)slot_experts.size();++i) {
                    const int old=slot_experts[i];
                    if (old<0) { slot=i; break; }
                    if (!routed[old] && (slot<0 || slot_seen[i]<slot_seen[slot])) slot=i;
                }
                require(slot>=0,"no prediction expert working slot");
                const int old=slot_experts[slot];
                // Transfer and consumption share the session stream; a slot cannot be overwritten while in use.
                copy(experts+(size_t)slot*bytes,host_experts+(size_t)e*bytes,bytes,cudaMemcpyHostToDevice);
                if (old>=0) expert_slots[old]=-1;
                slot_experts[slot]=e;
                expert_slots[e]=slot;
                ++expert_loads;
            }
            slot_seen[slot]=++expert_clock;
            host_ptr[j]=(unsigned long long)(experts+(size_t)slot*bytes);
        }
    }

    void invalidate_experts() {
        std::fill(expert_slots.begin(),expert_slots.end(),-1);
        std::fill(slot_experts.begin(),slot_experts.end(),-1);
    }
    void init() {
        const auto& pack=m.pack();
        const int E=g.n_embd,L=g.n_latent,F=g.n_ff_exp,K=g.n_used,D=g.idx_dim,P=g.idx_pool;
        const int W=g.kv_lora+g.rope_dim;
        const auto* geometry=pack.file.meta().get("geometry");
        const auto* nextn=geometry?geometry->get("nextn_predict_layers"):nullptr;
        const auto* heads=geometry?geometry->get("attention.head_count"):nullptr;
        const auto* window=geometry?geometry->get("attention.sliding_window_pattern"):nullptr;
        require(nextn && nextn->num()==1 && heads && window && (size_t)g.n_layers<heads->items.size() &&
                (size_t)g.n_layers<window->items.size(),"missing next-token layer geometry");
        const auto& sw=window->items[g.n_layers];
        require(sw.is_number()?sw.num()==0:!sw.b,"prediction block must use indexed attention");
        a.rot_bits=m.rotation_bits();
        a.heads=(int)heads->items[g.n_layers].num();
        require(a.heads>0 && a.heads%8==0 && g.idx_heads>0 && P>0 && D==128 && K>0 && max_drafts>0,"invalid geometry");
        a.nope=g.qk_dim-g.rope_dim; a.rope=g.rope_dim; a.rank=g.kv_lora;
        a.rope_base=g.rope_base; a.scale=1.f/std::sqrt((float)g.qk_dim); a.rms_eps=g.rms_eps;
        ia.heads=g.idx_heads; ia.dim=D; ia.pool=P; ia.rope=g.rope_dim;
        ia.rope_base=g.rope_base; ia.eps=g.rms_eps;
        context=(int)m.context(); require(context>0 && context<=std::numeric_limits<int>::max()-P,"invalid context");
        raw_ring=(context+P-1)/P*P;
        keep=g.idx_top_k/P-(g.idx_select_tail?1:0);
        max_cells=g.idx_top_k+P;
        require(keep>0 && max_cells>0,"invalid indexer capacity");

        std::string err;
        core::PackFiles files;
        files.index=pack.file.range("mtp/dense.index");
        files.files[0]=pack.file.range("mtp/dense");
        std::set<std::string> skip;
        core::DirectUploader uploader;
        for (const auto& [name,t]:pack.tensors) {
            if (name.rfind(prefix,0)!=0 || t.type!=8) continue;
            require(t.shape.size()>=2 && t.shape.size()<=3 && t.shape[0] && t.shape[0]<=INT32_MAX,
                    "bad quantized matrix "+name);
            uint64_t rows=t.shape[1]*(t.shape.size()==3?t.shape[2]:1);
            require(rows && rows<=INT32_MAX && t.bytes==bk::native_mmvq_weight_bytes(t.type,(int)t.shape[0],(int)rows),
                    "bad quantized tensor bytes "+name);
            auto& dest=quant[name]; dest.type=t.type; dest.shape=t.shape; dest.ptr=take<uint8_t>(t.bytes);
            if (!uploader.upload(pack.file.path(),t.offset,t.bytes,dest.ptr,err)) throw std::runtime_error(err);
            skip.insert(name);
        }
        uint64_t dense_bytes=0;
        if (!core::WeightTable::pool_bytes(files,dense_bytes,err,&skip)) throw std::runtime_error(err);
        require(dense_bytes>0,"empty dense pool");
        auto* pool=take<uint8_t>(dense_bytes);
        if (!dense.load(files,pool,dense_bytes,err,&skip,false)) throw std::runtime_error(err);
        load_experts(uploader);

        const int H=a.heads,V=H*g.v_dim,Q=g.q_lora;
        for (auto name:{"attn_norm.weight","post_attention_norm.weight","ffn_norm.weight","post_ffw_norm.weight",
                        "nextn.enorm.weight","nextn.hnorm.weight","nextn.shared_head_norm.weight"}) f(name,E);
        f("attn_q_a_norm.weight",Q); f("attn_kv_a_norm.weight",g.kv_lora); f("attn_sinks.weight",H);
        f("indexer.k_norm.weight",D); f("indexer_compressor_norm.weight",D); f("indexer_compressor_ape.weight",D,P);
        f("indexer.proj.weight",E,g.idx_heads); f("ffn_gate_inp.weight",E,g.n_expert); f("exp_probs_b.bias",g.n_expert);
        qweight("nextn.eh_proj.weight",2*E,E); qweight("attn_kv_a_mqa.weight",E,W);
        qweight("attn_q_a.weight",E,Q); qweight("attn_q_b.weight",Q,H*g.qk_dim);
        qweight("attn_k_b.weight",a.nope,a.rank,H); qweight("attn_v_b.weight",a.rank,g.v_dim,H);
        qweight("attn_gate.weight",E,V); qweight("attn_output.weight",V,E);
        qweight("indexer.attn_k.weight",E,D); qweight("indexer.attn_q_b.weight",Q,g.idx_heads*D);
        qweight("indexer_compressor_value.weight",D,D); qweight("indexer_compressor_gate.weight",D,D);
        qweight("ffn_routed_down.weight",E,L); qweight("ffn_routed_up.weight",L,E);
        qweight("ffn_gate_shexp.weight",E,F); qweight("ffn_up_shexp.weight",E,F); qweight("ffn_down_shexp.weight",F,E);
        const auto& out=m.tensor("output.weight");
        require(out.type==30 && out.shape==std::vector<uint64_t>{(uint64_t)E,(uint64_t)g.n_vocab},
                "invalid shared vocabulary head");

        auto rows=[&](int width) { return take<float>((size_t)kRows*width); };
        emb=rows(E); norm=rows(E); cat=rows(2*E); residual=rows(E); xn=rows(E);
        part=take<float>(E); draft_hidden=take<float>(E);
        qa=take<float>(Q); qan=take<float>(Q); q=take<float>(H*g.qk_dim); kv=rows(W);
        qc=take<float>(H*W); olat=take<float>(H*g.kv_lora); vo=take<float>(V); gate=take<float>(V);
        const size_t kv_bytes=m.kv_row_bytes(false);
        kv_cells=take<uint8_t>((size_t)context*kv_bytes);
        ik=rows(D); ikn=rows(D); index_values=take<float>((size_t)raw_ring*D);
        index_gates=take<float>((size_t)raw_ring*D); pooled=take<uint16_t>((size_t)(context/P+1)*D);
        iq=take<float>(g.idx_heads*D); iw=take<float>(g.idx_heads); scores=take<float>(context/P+1);
        q8=take<uint8_t>(bk::native_q8_1_bytes(std::max({2*E,V,F,Q,L}),kRows));
        route_logits=take<float>(g.n_expert); weights=take<float>(K); route_ids=take<int32_t>(K);
        lat=take<float>(L); lat_out=take<float>(L); parts=take<float>((size_t)K*L);
        gu=take<float>(2*F); shared=take<float>(E); logits=take<float>(g.n_vocab);
        expert_work=take<uint8_t>(bk::native_expert_scratch_bytes(K,F));
        const size_t aw=mla_attend_work_bytes(H,max_cells,1);
        attwork=take<uint8_t>(aw); check(cudaMemsetAsync(attwork,0,aw,st));
        meta=take<int32_t>(3); selected=take<int32_t>(max_cells);
        group_ptr=take<unsigned long long>(K); group_starts=take<int32_t>(K+1); group_count=take<int32_t>(1);
        entry_tok=take<int32_t>(K); entry_dst=take<int32_t>(K);
        copy(group_count,&K,sizeof(int32_t),cudaMemcpyHostToDevice);
        check(cudaMemsetAsync(entry_tok,0,(size_t)K*sizeof(int32_t),st));
        prefill::mmq::iota(group_starts,K+1,st); prefill::mmq::iota(entry_dst,K,st);
        pick=take<int32_t>(1);
        prob_work=take<uint8_t>(bk::logprobs_scratch_bytes(1,g.n_vocab,0));
        logprob=take<bk::LogprobItem>(1);
        host_emb.resize((size_t)kRows*E); host_ids.resize(K); host_ptr.resize(K);
        sync();
    }

    void position(int64_t pos) {
        // A discontinuity starts a new local prefix. No uninitialized earlier cells are visible.
        if (base<0 || pos<base || pos>end) base=pos;
        end=pos;
    }
    void inputs(const float* hidden,const int32_t* tokens,int pos,int rows,bool cache_only) {
        const int E=g.n_embd,W=g.kv_lora+g.rope_dim,D=g.idx_dim,P=g.idx_pool;
        for (int r=0;r<rows;++r) require(m.embedding_row(tokens[r],host_emb.data()+(size_t)r*E),"invalid token embedding");
        copy(emb,host_emb.data(),(size_t)rows*E*4,cudaMemcpyHostToDevice);
        norm_rows(emb,"nextn.enorm.weight",norm,E,rows);
        check(cudaMemcpy2DAsync(cat,(size_t)2*E*4,norm,(size_t)E*4,(size_t)E*4,rows,cudaMemcpyDeviceToDevice,st));
        norm_rows(hidden,"nextn.hnorm.weight",norm,E,rows);
        check(cudaMemcpy2DAsync(cat+E,(size_t)2*E*4,norm,(size_t)E*4,(size_t)E*4,rows,cudaMemcpyDeviceToDevice,st));
        gemm("nextn.eh_proj.weight",cat,residual,2*E,E,rows);
        norm_rows(residual,"attn_norm.weight",xn,E,rows);
        gemm("attn_kv_a_mqa.weight",xn,kv,E,W,rows);

        // The cache-only preparation needs no query heads.
        if (cache_only) {
            MlaArgs keys=a; keys.heads=0;
            const float* kvnorm=f("attn_kv_a_norm.weight",g.kv_lora);
            if (m.packed_kv()) mla_prepare(nullptr,nullptr,kv,kvnorm,keys,pos,rows,0,nullptr,kv_cells,st);
            else if (m.fp32()) mla_prepare(nullptr,nullptr,kv,kvnorm,keys,pos,rows,0,nullptr,(float*)kv_cells,st);
            else mla_prepare(nullptr,nullptr,kv,kvnorm,keys,pos,rows,0,nullptr,(uint16_t*)kv_cells,st);
        }
        gemm("indexer.attn_k.weight",xn,ik,E,D,rows);
        norm_rows(ik,"indexer.k_norm.weight",ikn,D,rows);
        gemm("indexer_compressor_value.weight",ikn,index_values+(size_t)pos*D,D,D,rows);
        gemm("indexer_compressor_gate.weight",ikn,index_gates+(size_t)pos*D,D,D,rows);
        const int g0=pos/P,g1=(pos+rows)/P;
        if (g1>g0) idx_pool(index_values,index_gates,f("indexer_compressor_ape.weight",D,P),
                            f("indexer_compressor_norm.weight",D),ia,raw_ring,g0*P,g1-g0,pooled,st);
    }
    void attend(int pos) {
        const int E=g.n_embd,H=a.heads,Q=g.q_lora,V=H*g.v_dim,P=g.idx_pool;
        gemm("attn_q_a.weight",xn,qa,E,Q);
        norm_rows(qa,"attn_q_a_norm.weight",qan,Q);
        gemm("attn_q_b.weight",qan,q,Q,H*g.qk_dim);
        const int pools=pos/P, tail=pos%P+1;
        const bool sparse=pools>keep;
        int32_t spans[3]={0,sparse?keep*P+tail:pos+1,pos};
        copy(meta,spans,sizeof(spans),cudaMemcpyHostToDevice);
        const auto& kb=qweight("attn_k_b.weight",a.nope,a.rank,H);
        const float* kvnorm=f("attn_kv_a_norm.weight",a.rank);
        if (m.packed_kv()) mla_query(kb.ptr,q,kv,kvnorm,a,meta+2,1,0,qc,kv_cells,st);
        else if (m.fp32()) mla_query(kb.ptr,q,kv,kvnorm,a,meta+2,1,0,qc,(float*)kv_cells,st);
        else mla_query(kb.ptr,q,kv,kvnorm,a,meta+2,1,0,qc,(uint16_t*)kv_cells,st);
        if (sparse) {
            gemm("indexer.attn_q_b.weight",qan,iq,Q,g.idx_heads*g.idx_dim);
            idx_rope_heads(iq,ia,pos,1,st);
            f32_gemm_rows(xn,f("indexer.proj.weight",E,g.idx_heads),g.idx_heads,E,
                          1.f/std::sqrt((float)(g.idx_heads*g.idx_dim)),1,iw,st);
            idx_scores(iq,iw,pooled,pools,ia,scores,st);
            idx_select(scores,pools,keep,P,pools*P,tail,selected,st);
        }
        RowSpans rs; rs.firsts=meta; rs.counts=meta+1; rs.cells=sparse?selected:nullptr; rs.cells_stride=max_cells;
        const float* sinks=f("attn_sinks.weight",H);
        if (m.packed_kv()) mla_attend(qc,kv_cells,rs,1,sinks,a,0,max_cells,attwork,olat,st);
        else if (m.fp32()) mla_attend(qc,(float*)kv_cells,rs,1,sinks,a,0,max_cells,attwork,olat,st);
        else mla_attend(qc,(uint16_t*)kv_cells,rs,1,sinks,a,0,max_cells,attwork,olat,st);
        q8_0_heads_gemv(qweight("attn_v_b.weight",a.rank,g.v_dim,H).ptr,olat,a.rank,H*a.rank,H,g.v_dim,a.rank,1,vo,st);
        gemm("attn_gate.weight",xn,gate,E,V);
        mul_sigmoid(gate,vo,V,st);
        gemm("attn_output.weight",vo,part,V,E);
        norm_rows(part,"post_attention_norm.weight",norm,E);
        bk::add_inplace(residual,norm,E,st);
    }
    void ffn() {
        const int E=g.n_embd,L=g.n_latent,F=g.n_ff_exp,K=g.n_used;
        norm_rows(residual,"ffn_norm.weight",xn,E);
        bk::f32_gemv_mmvf_cols(xn,f("ffn_gate_inp.weight",E,g.n_expert),route_logits,E,g.n_expert,1,st);
        bk::router_select(route_logits,f("exp_probs_b.bias",g.n_expert),1,g.n_expert,K,g.expert_scale,route_ids,weights,st);
        gemm("ffn_routed_down.weight",xn,lat,E,L);
        copy(host_ids.data(),route_ids,(size_t)K*sizeof(int32_t),cudaMemcpyDeviceToHost);
        sync();
        expert_pointers();
        copy(group_ptr,host_ptr.data(),(size_t)K*sizeof(unsigned long long),cudaMemcpyHostToDevice);
        bk::native_quantize_q8_1(lat,q8,L,1,st);
        bk::native_expert_grouped(experts_layout,group_ptr,group_starts,group_count,entry_dst,entry_tok,
                                  K,K,q8,expert_work,parts,st,K);
        weighted_sum_tokens(parts,entry_dst,weights,1,K,L,lat_out,st);
        gemm("ffn_routed_up.weight",lat_out,part,L,E);
        gemm("ffn_gate_shexp.weight",xn,gu,E,F);
        gemm("ffn_up_shexp.weight",xn,gu+F,E,F);
        bk::native_swiglu_quantize_q8_1(gu,gu+F,q8,F,1,st);
        const auto& down=qweight("ffn_down_shexp.weight",F,E);
        bk::native_mmvq(down.type,down.ptr,q8,shared,F,E,1,st);
        bk::add_inplace(part,shared,E,st);
        norm_rows(part,"post_ffw_norm.weight",norm,E);
        bk::add_inplace(residual,norm,E,st);
        norm_rows(residual,"nextn.shared_head_norm.weight",draft_hidden,E);
    }
    int32_t predict(const Mtp::Pick& choose,int i,float& confidence) {
        const auto& head=m.tensor("output.weight");
        bk::bf16_gemv_fp32_mmvf_cols(draft_hidden,(const uint16_t*)head.ptr,logits,g.n_embd,g.n_vocab,1,st);
        int32_t token=-1;
        if (choose) {
            token=choose(logits,i);
            require(token>=0 && token<g.n_vocab,"invalid draft token");
            confidence=1.f;
            return token;
        } else {
            bk::SamplerParams greedy;
            greedy.greedy=true;
            bk::sample_tokens(logits,1,g.n_vocab,nullptr,0,greedy,pick,st);
        }
        require(bk::logprobs_extract(logits,1,g.n_vocab,pick,0,prob_work,logprob,st),"draft confidence failed");
        bk::LogprobItem result{};
        copy(&result,logprob,sizeof(result),cudaMemcpyDeviceToHost);
        sync();
        token=result.id;
        require(token>=0 && token<g.n_vocab,"invalid draft token");
        confidence=std::isfinite(result.logprob)?std::exp(result.logprob):0.f;
        return token;
    }
};

Mtp::Mtp(Hy4Model& model,cudaStream_t stream,int max_drafts)
    : impl_(std::make_unique<Impl>(model,stream,max_drafts)) {
    impl_->init();
}
Mtp::~Mtp() = default;
uint64_t Mtp::host_expert_bytes() const { return impl_->host_expert_bytes; }
std::string Mtp::info_words() const {
    const auto& d=*impl_;
    if (!d.host_experts) return {};
    return "hy4_mtp_slots="+std::to_string(d.slot_experts.size())+" hy4_mtp_hits="+std::to_string(d.expert_hits)+
           " hy4_mtp_loads="+std::to_string(d.expert_loads)+
           " hy4_mtp_bytes="+std::to_string(d.expert_loads*d.experts_layout.bytes);
}

void Mtp::reset() {
    impl_->base=impl_->end=-1;
}
void Mtp::rewind(int64_t pos) {
    if (pos<impl_->base) reset();
    else if (pos<impl_->end) impl_->end=pos;
}
void Mtp::observe(const float* hidden_rows,const int32_t* tokens,int64_t first_pos,int rows) {
    auto& d=*impl_;
    require(rows>=0 && first_pos>=0 && first_pos<=d.context && rows<=d.context-first_pos,"invalid observation range");
    for (int i=0;i<rows;) {
        if (tokens[i]<0) { reset(); ++i; continue; }
        int count=1;
        for (;count<kRows && i+count<rows && tokens[i+count]>=0;++count) {}
        d.position(first_pos+i);
        d.inputs(hidden_rows+(size_t)i*d.g.n_embd,tokens+i,(int)(first_pos+i-d.base),count,true);
        d.sync();
        d.end=first_pos+i+count;
        i+=count;
    }
}
void Mtp::propose(const float* hidden,int32_t anchor,int64_t pos,int32_t* ids,float* confidence,
                  int max_n,int& n,const Pick& choose) {
    auto& d=*impl_;
    n=0;
    require(pos>=0 && pos<d.context,"invalid proposal position");
    max_n=std::min({max_n,d.max_drafts,(int)(d.context-pos-1)});
    if (max_n<=0) return;
    d.position(pos);
    try {
        for (int i=0;i<max_n;++i) {
            const int at=(int)(pos+i-d.base);
            d.inputs(hidden,&anchor,at,1,false);
            d.attend(at);
            d.ffn();
            float p=0.f;
            anchor=d.predict(choose,i,p);
            ids[n]=anchor;
            if (confidence) confidence[n]=p;
            ++n;
            if (i==0) d.end=pos+1;
            hidden=d.draft_hidden;
        }
    } catch (...) {
        d.invalidate_experts();
        throw;
    }
}

}  // namespace basalt::models::hy4flash
