#include "models/qwen35moe/session.hpp"

#include "basalt/core/progress.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <thread>

namespace basalt::models::qwen35moe {
namespace {

using model::Result;
using model::Status;
constexpr int kBatch = 256;

template<class T>
struct CudaFree {
    void operator()(T* data) const { cudaFree(data); }
};

class Session final : public model::ModelSession {
public:
    Session(llama_model* weights, mtmd_context* vision) :
        weights_(weights), vision_(vision), width_(llama_model_n_embd_inp(weights)),
        vocab_(llama_vocab_n_tokens(llama_model_get_vocab(weights))) {}

    Result open(const model::LoadRequest& options) {
        auto params = llama_context_default_params();
        params.n_ctx = (uint32_t) options.max_context;
        params.n_batch = params.n_ubatch = kBatch;
        params.n_threads = params.n_threads_batch = options.pool_workers > 0 ? options.pool_workers :
            (int) std::max(1u, std::thread::hardware_concurrency() / 2);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.type_k = params.type_v = options.kv == "int8" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        ctx_.reset(llama_init_from_model(weights_, params));
        if (!ctx_ || llama_n_ctx(ctx_.get()) < params.n_ctx) return {Status::Error, "cannot allocate the Qwen3.5 context"};
        batch_.reset(llama_batch_ext_init(ctx_.get()));
        float *logits = nullptr, *bias = nullptr;
        int *id = nullptr, *history = nullptr;
        const auto a = cudaMalloc(&logits, vocab_ * sizeof(float));
        const auto b = cudaMalloc(&bias, vocab_ * sizeof(float));
        const auto c = cudaMalloc(&id, sizeof(int));
        const auto d = cudaMalloc(&history, 4096 * sizeof(int));
        device_logits_.reset(logits);
        device_bias_.reset(bias);
        device_id_.reset(id);
        device_history_.reset(history);
        if (!batch_ || a != cudaSuccess || b != cudaSuccess || c != cudaSuccess || d != cudaSuccess)
            return {Status::Error, "cannot allocate Qwen3.5 decode buffers"};
        return {};
    }

    Result prefill_chunk(const model::PrefillRequest& r) override {
        if (!position(r.pos)) return {Status::Error, "Qwen3.5 prompt must start at a fresh position"};
        for (int i = 0; i < r.n_tokens;) {
            if (r.stop && r.stop()) break;
            const int n = std::min(r.n_tokens - i, kBatch);
            if (!text(r.tokens + i, n, false)) return {Status::Error, "Qwen3.5 prompt decode failed"};
            i += n;
            if (r.progress) r.progress(i);
        }
        return {};
    }

    Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens != 1 || !position(r.pos) || !text(r.tokens, 1, true))
            return {Status::Error, "Qwen3.5 token decode failed"};
        const auto* logits = llama_get_logits_ith(ctx_.get(), -1);
        if (!logits) return {Status::Error, "Qwen3.5 returned no logits"};
        if (r.logits) std::copy_n(logits, vocab_, r.logits);
        if (!r.next_token && !r.row_tokens) return {};
        last_params_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling) last_params_.greedy = true;
        history_len_ = r.history_len;
        if (history_len_ < 0 || history_len_ > 4096 ||
            (history_len_ && cudaMemcpy(device_history_.get(), r.history, history_len_ * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) ||
            cudaMemcpy(device_logits_.get(), logits, vocab_ * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "cannot upload Qwen3.5 sampling inputs"};
        return sample(nullptr, *(r.next_token ? r.next_token : r.row_tokens));
    }

    Result set_logit_bias(const float* bias) override {
        base_bias_.clear();
        if (bias) base_bias_.assign(bias, bias + vocab_);
        return {};
    }

    Result resample_row(int row, const float* bias, int32_t& token) override {
        if (row != 0) return {Status::Error, "Qwen3.5 resamples one token at a time"};
        return sample(bias, token);
    }

    Result copy_logits(float* out) override {
        const auto* logits = llama_get_logits_ith(ctx_.get(), -1);
        if (!logits) return {Status::Error, "Qwen3.5 returned no logits"};
        std::copy_n(logits, vocab_, out);
        return {};
    }

    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, int& nx, int& ny) override {
        if (!vision_) return {Status::Error, "Qwen3.5 vision is off"};
        basalt::vision::Image image;
        std::string err;
        if (!basalt::vision::decode_image(data, bytes, image, err)) return {Status::Error, err};
        std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
            mtmd_bitmap_init(image.w, image.h, image.rgb.data()), mtmd_bitmap_free);
        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(mtmd_input_chunks_init(),
                                                                                  mtmd_input_chunks_free);
        const mtmd_input_part image_part{nullptr, bitmap.get()};
        const mtmd_input_part* parts[] = {&image_part};
        if (!bitmap || !chunks || mtmd_tokenize_from_parts(vision_, chunks.get(), parts, 1, false))
            return {Status::Error, "cannot preprocess the Qwen3.5 image"};
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
            const auto* chunk = mtmd_input_chunks_get(chunks.get(), i);
            const auto* grid = mtmd_input_chunk_get_tokens_image(chunk);
            if (!grid) continue;
            if (n_rows) return {Status::Error, "the Qwen3.5 projector produced multiple grids"};
            const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
            if (n == 0 || n > (size_t) std::numeric_limits<int>::max())
                return {Status::Error, "invalid Qwen3.5 image grid"};
            const auto last = mtmd_image_tokens_get_decoder_pos(grid, 0, n - 1);
            if (last.t != 0 || (uint64_t(last.x) + 1) * (uint64_t(last.y) + 1) != n)
                return {Status::Error, "expected a two-dimensional Qwen3.5 image grid"};
            if (mtmd_encode_chunk(vision_, chunk) != 0) return {Status::Error, "Qwen3.5 image encoding failed"};
            const auto* features = mtmd_get_output_embd(vision_);
            if (!features) return {Status::Error, "Qwen3.5 image returned no embeddings"};
            rows.assign(features, features + n * width_);
            n_rows = (int) n;
            nx = (int) last.x + 1;
            ny = (int) last.y + 1;
        }
        return n_rows > 0 ? Result{} : Result{Status::Error, "no Qwen3.5 image embeddings"};
    }

    Result prefill_embeddings(const float* rows, int n_rows, int nx, int ny, int64_t pos) override {
        if (!position(pos) || nx <= 0 || ny <= 0 || (int64_t) nx * ny != n_rows)
            return {Status::Error, "invalid Qwen3.5 embedding positions"};
        for (int start = 0; start < n_rows; start += kBatch) {
            llama_batch_ext_clear(batch_.get());
            const int end = std::min(start + kBatch, n_rows);
            for (int i = start; i < end; ++i) {
                const llama_embd row{rows + (size_t) i * width_, 1, (size_t) width_};
                const llama_pos ij[] = {kv_pos_, kv_pos_ + i / nx, kv_pos_ + i % nx, 0};
                const int index = llama_batch_ext_add_embd(batch_.get(), 0, row);
                if (index < 0 || !llama_batch_ext_set_pos(batch_.get(), index, ij))
                    return {Status::Error, "cannot batch Qwen3.5 image embeddings"};
            }
            if (llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get()) != 0)
                return {Status::Error, "Qwen3.5 image prefill failed"};
            core::progress_beat();
        }
        logical_pos_ += n_rows;
        kv_pos_ += std::max(nx, ny);
        return {};
    }

private:
    bool position(int64_t pos) {
        if (pos == 0) {
            llama_memory_clear(llama_get_memory(ctx_.get()), false);
            logical_pos_ = kv_pos_ = 0;
        }
        return pos == logical_pos_;
    }

    bool text(const int32_t* tokens, int n, bool logits) {
        llama_batch_ext_clear(batch_.get());
        for (int i = 0; i < n; ++i) {
            const llama_pos pos = kv_pos_ + i;
            const int index = llama_batch_ext_add_token(batch_.get(), 0, tokens[i]);
            if (index < 0 || !llama_batch_ext_set_pos(batch_.get(), index, &pos) ||
                !llama_batch_ext_set_output_logits(batch_.get(), index, logits && i == n - 1)) return false;
        }
        if (llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get()) != 0) return false;
        logical_pos_ += n;
        kv_pos_ += n;
        core::progress_beat();
        return true;
    }

    Result sample(const float* mask, int32_t& out) {
        auto p = last_params_;
        const float* bias = base_bias_.empty() ? mask : base_bias_.data();
        if (mask && !base_bias_.empty()) {
            combined_bias_.resize(vocab_);
            for (int i = 0; i < vocab_; ++i) combined_bias_[i] = mask[i] + base_bias_[i];
            bias = combined_bias_.data();
        }
        if (bias && cudaMemcpy(device_bias_.get(), bias, vocab_ * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "cannot upload Qwen3.5 logit bias"};
        p.logit_bias = bias ? device_bias_.get() : nullptr;
        if (!p.greedy && p.temperature > 0 && kernels::sampler_list_len(p.top_k, vocab_) > kernels::kSamplerNarrowMax &&
            !kernels::sampler_wide_reserve(vocab_, nullptr)) return {Status::Error, "cannot reserve Qwen3.5 sampler memory"};
        kernels::sample_tokens(device_logits_.get(), 1, vocab_, history_len_ ? device_history_.get() : nullptr,
                               history_len_, p, device_id_.get(), nullptr);
        if (cudaMemcpy(&out, device_id_.get(), sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {Status::Error, "Qwen3.5 sampling failed"};
        return {};
    }

    llama_model* weights_;
    mtmd_context* vision_;
    int width_, vocab_;
    int64_t logical_pos_ = 0;
    llama_pos kv_pos_ = 0;
    int history_len_ = 0;
    kernels::SamplerParams last_params_;
    std::vector<float> base_bias_, combined_bias_;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx_{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch_{nullptr, llama_batch_ext_free};
    std::unique_ptr<float, CudaFree<float>> device_logits_, device_bias_;
    std::unique_ptr<int, CudaFree<int>> device_id_, device_history_;
};

}  // namespace

Result make_session(llama_model* weights, mtmd_context* vision, const model::LoadRequest& options,
                    std::unique_ptr<model::ModelSession>& out) {
    auto session = std::make_unique<Session>(weights, vision);
    if (auto result = session->open(options); !result.ok()) return result;
    out = std::move(session);
    return {};
}

}
