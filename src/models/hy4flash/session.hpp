#pragma once
#include "models/hy4flash/model.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <array>
#include "basalt/core/graph.hpp"
#include "models/hy4flash/spec_sampling.hpp"

namespace basalt::models::hy4flash {
class Mtp;
class DecodeExperts;
class Session final : public model::ModelSession {
public:
    explicit Session(Hy4Model& m);
    ~Session() override;
    void init();
    int max_window() const override { return m_.flags().spec>1?m_.flags().spec:1; }
    void begin_request(bool seeded,bool allow_spec_sampling) override;
    void end_request() override;
    model::Result draft_begin(int32_t anchor,int64_t pos) override;
    model::Result draft_end(int32_t* ids,float* conf,int max_n,int& n) override;
    model::Result prepare() override;
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    bool can_rewind_live() const override { return true; }
    model::Result encode_image(const uint8_t* data,size_t bytes,std::vector<float>& rows,int& n_rows,int& nx,int& ny) override;
    model::Result prefill_embeddings(const float* rows,int n_rows,int nx,int ny,int64_t pos) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    model::Result copy_logits(float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    size_t running_bytes() const override { return sizeof(int64_t); }
    model::Result save_running(uint8_t* host, int64_t pos) override;
    model::Result restore_running(const uint8_t* host, int64_t pos) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    ExpertCounts expert_counts() const override { return counts_; }
    std::string info_words() const override;
private:
    static constexpr int Rmax = 8;
    static constexpr int AttentionRows = 128;
    struct Rows {
        float *x, *other, *xn, *cur, *coef, *hcwork, *out;
        float *lat, *lat_out, *route_log, *route_weights, *parts;
        int32_t *ids, *combine_map;
        size_t layout(const Geometry& g, int rows, uint8_t* arena);
    };
    struct Prompt;
    struct Cell {
        uint8_t* latent = nullptr;
        float* iv = nullptr;
        float* ig = nullptr;
        uint16_t* pool = nullptr;
        size_t row_bytes = 0;
        KvFormat format = KvFormat::Invalid;
        uint8_t* archive = nullptr;
        int ring = 0;
        float* mapped_iv = nullptr;
        float* mapped_ig = nullptr;
    };
    void move_window(const Cell& c,int pos,int rows,bool restore);
    uint8_t* host_cells_ = nullptr;
    int window_floor_ = 0;
    struct ImageRows {
        const float* rows;
        int32_t rope_start;
        int nx;
        int offset;
    };
    void run(const int32_t* tokens, int rows, int64_t pos, bool head, const ImageRows* image = nullptr,
             Prompt* prompt = nullptr);
    void prefill(const model::PrefillRequest& r, const ImageRows* image);
    void rewind_rope(int64_t pos);
    void place_rope(int64_t pos,int rows,const ImageRows* image);
    void upload_rope();
    const int32_t* cell_rope() const { return rope_.has_image() ? rope_dev_ : nullptr; }
    void attention(int l, int rows, int pos, const float* input, float* output,bool staged=false);
    void ffn(int l, int rows, Rows& b, Prompt* prompt);
    struct EngramBatch {
        struct Read {
            int layer = -1;
            ngram::PleReader::Ticket ticket;
            std::vector<uint8_t> raw;
            std::vector<float> valid;
            bool pending = false;
        };
        EngramBatch(ngram::PleReader& reader,cudaStream_t stream);
        ~EngramBatch();
        EngramBatch(const EngramBatch&) = delete;
        EngramBatch& operator=(const EngramBatch&) = delete;
        void issue(const EngramInfo& en,const std::vector<int32_t>& history,int rows,int pos);
        Read* get(int layer);
        ngram::PleReader& reader;
        cudaStream_t stream;
        int exceptions;
        std::vector<Read> reads;
    };
    void engram(int l,int rows,EngramBatch& batch,float* streams);
    void gemm(const DevTensor& t, const float* x, float* y, int ni, int no, int rows, int stride = 0);
    void gemm(int l, const char* key, const float* x, float* y, int ni, int no, int rows) {
        gemm(m_.tensor(l,key),x,y,ni,no,rows);
    }
    const float* f(int l, const char* key);
    const float* f(const char* key);
    void mx(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind);
    void sync();
    void draw(kernels::SamplerParams sp,int32_t* out,int row,int rows,bool metadata);
    void read_distribution(SpecDistribution& dist,int row);
    int attention_meta(int l,int rows,int pos);
    template <typename T> T* take(size_t count) {
        void* p = nullptr;
        const auto rc = cudaMalloc(&p, count*sizeof(T));
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        alloc_.push_back(p);
        return static_cast<T*>(p);
    }
    Hy4Model& m_;
    const Geometry& g_;
    cudaStream_t st_ = nullptr;
    std::vector<void*> alloc_;
    std::vector<Cell> cells_;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    std::vector<int32_t> history_;
    RopeTrack rope_;
    int32_t* rope_dev_ = nullptr;
    int64_t rope_uploaded_ = 0;
    ExpertCounts counts_;
    bool prepared_ = false, stale_ = false, logits_valid_ = false, bias_on_ = false;
    int penalty_len_ = 0;
    kernels::SamplerParams sampling_;
    Rows small_{};
    bool cache_valid_ = true;
    std::unique_ptr<prefill::mmq::Context> dense_;
    uint8_t* dense_q8_ = nullptr;
    int32_t* bounds_ = nullptr;
    float *logits_, *bias_, *mask_;
    float *qa_, *qan_, *q_, *kv_, *qc_, *olat_, *vo_, *gate_;
    float *ik_, *ikn_, *iv_, *ig_, *iq_, *iw_, *scores_;
    float *gu_, *h_;
    float *cpu_parts_, *engrows_, *engkv_, *valid_;
    uint8_t *q8_, *xlat_q8_, *expert_work_, *attwork_, *engraw_;
    int32_t *meta_, *selected_, *pick_, *penalty_;
    uint64_t* grp_ptr_;
    int32_t *grp_start_, *grp_num_, *ent_tok_, *ent_dst_;
    int selected_stride_ = 0;
    std::unique_ptr<DecodeExperts> decode_;
    std::unique_ptr<Mtp> mtp_;
    std::vector<core::CapturedGraph> graphs_;
    bool stable_decode_=false, prefill_only_=false, sampled_=false, l2_=false, profile_=false;
    int last_rows_=0, proposal_count_=0;
    int64_t last_pos_=0, anchor_pos_=0, next_observation_=-1;
    int32_t anchor_=0, proposals_[Rmax]{};
    float* previous_=nullptr;
    int* top_ids_=nullptr;
    double* top_probs_=nullptr;
    SpecDistribution proposed_[Rmax];
    std::vector<double> dense_target_;
};
} // namespace basalt::models::hy4flash
