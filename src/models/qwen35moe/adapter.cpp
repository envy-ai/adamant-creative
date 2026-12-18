#include "models/qwen35moe/adapter.hpp"
#include "models/qwen35moe/session.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/pretok_qwen35.hpp"

#include <cuda_runtime.h>
#include <ggml-backend.h>

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <mutex>
#include <random>
#include <string_view>

namespace basalt::models::qwen35moe {
namespace {

using model::Result;
using model::Status;
constexpr const char* kTag = "basalt qwen35moe";
constexpr uint64_t kMiB = 1ull << 20;

int64_t count(const GgufFile& gg, const char* name) {
    const auto* value = gg.get(name);
    return value ? (int64_t) value->u : 0;
}

model::ModelDesc describe_pack(const GgufFile& gg) {
    model::ModelDesc d;
    d.arch = "qwen35moe";
    d.n_layers = count(gg, "qwen35moe.block_count");
    d.n_embd = count(gg, "qwen35moe.embedding_length");
    d.n_expert = count(gg, "qwen35moe.expert_count");
    d.n_expert_used = count(gg, "qwen35moe.expert_used_count");
    d.n_ff_exp = count(gg, "qwen35moe.expert_feed_forward_length");
    d.n_expert_shared = d.n_expert ? 1 : 0;
    d.context_length = count(gg, "qwen35moe.context_length");
    if (const auto* tokens = gg.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) tokens->count;
    return d;
}

void runtime_log(enum ggml_log_level level, const char* msg, void*) {
    if (level != GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_ERROR) return;
    std::string line(msg);
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (line.empty()) return;
    if (level == GGML_LOG_LEVEL_ERROR) log::error(kTag, "%s", line.c_str());
    else log::warn(kTag, "%s", line.c_str());
}

std::string cpu_expert_pattern(const GgufFile& model, int n_layers, uint64_t gpu_weight_budget) {
    std::vector<uint64_t> experts((size_t) n_layers);
    uint64_t weight_bytes = 0;
    for (const auto& t : model.tensors()) {
        const uint64_t n = tensor_payload_bytes(t);
        weight_bytes += n;
        if (!t.name.starts_with("blk.") || t.name.find("_exps.") == std::string::npos) continue;
        int layer = -1;
        const auto parsed = std::from_chars(t.name.data() + 4, t.name.data() + t.name.size(), layer);
        if (parsed.ec == std::errc{} && layer >= 0 && layer < n_layers) experts[(size_t) layer] += n;
    }
    std::string groups;
    for (int l = 0; l < n_layers && weight_bytes > gpu_weight_budget; ++l) {
        if (experts[(size_t) l] == 0) continue;
        if (!groups.empty()) groups += '|';
        groups += std::to_string(l);
        weight_bytes -= experts[(size_t) l];
    }
    return groups.empty() ? std::string{} : "^blk\\.(" + groups + ")\\.ffn_.*_exps\\.";
}

struct CloseFile {
    void operator()(std::FILE* f) const { std::fclose(f); }
};
using File = std::unique_ptr<std::FILE, CloseFile>;

class ProjectorFile {
public:
    ~ProjectorFile() {
        if (!dir_.empty()) {
            std::error_code err;
            std::filesystem::remove(dir_ / "mmproj.gguf", err);
            std::filesystem::remove(dir_, err);
        }
    }

    bool write(const core::FileRange& src) {
        const auto dir = platform::temp_dir();
        auto path = std::filesystem::path(std::u8string(dir.begin(), dir.end())) /
                    ("basalt-qwen35moe-" + std::to_string(std::random_device{}()));
        std::error_code ec;
        if (!std::filesystem::create_directory(path, ec)) return false;
        dir_ = std::move(path);
        File out(platform::open_file_utf8(name(), "wb"));
        if (!out) return false;
        std::vector<uint8_t> buffer(8 * kMiB);
        std::string err;
        for (uint64_t offset = 0; offset < src.bytes;) {
            const size_t n = (size_t) std::min<uint64_t>(buffer.size(), src.bytes - offset);
            if (!core::read_range_at(src, offset, buffer.data(), n, err) ||
                std::fwrite(buffer.data(), 1, n, out.get()) != n) return false;
            offset += n;
        }
        return std::fclose(out.release()) == 0;
    }

    std::string name() const {
        const auto utf8 = (dir_ / "mmproj.gguf").u8string();
        return {utf8.begin(), utf8.end()};
    }

private:
    std::filesystem::path dir_;
};

class Loaded final : public model::LoadedModel {
public:
    Result open(const model::LoadRequest& req) {
        request_ = req;
        core::ModelFile pack;
        std::string err;
        if (!pack.open(req.paths.front(), err)) return {Status::Error, err};
        const auto data = pack.range("gguf");
        if (data.empty()) return {Status::Error, "the pack needs a complete GGUF section"};
        const GgufFile gg(data.path, data.offset, data.bytes);
        desc_ = describe_pack(gg);
        if (desc_.n_layers <= 0 || desc_.n_embd <= 0 || desc_.n_expert <= 0) return {Status::Error, "invalid Qwen3.5 MoE geometry"};
        if (req.max_context <= 0 || (desc_.context_length && req.max_context > desc_.context_length))
            return {Status::Error, "context exceeds the Qwen3.5 MoE model's limit"};
        if (req.sessions != 1 || !req.peer_devices.empty() || req.spec > 1)
            return {Status::Error, "Qwen3.5 MoE uses one slot on one GPU with plain decode"};
        std::call_once(backend_, [] {
            llama_log_set(runtime_log, nullptr);
            mtmd_log_set(runtime_log, nullptr);
            ggml_backend_load_all();
            llama_backend_init();
        });
        ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu == nullptr) return {Status::Error, "the GGUF backend did not find a CUDA GPU"};
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) return {Status::Error, "cannot read free GPU memory"};
        const uint64_t headroom = ((uint64_t) std::max(req.vram_reserve_mib, 0) + 3072) * kMiB;
        const auto cpu_pattern = cpu_expert_pattern(gg, (int) desc_.n_layers, free > headroom ? free - headroom : 0);
        const llama_model_tensor_buft_override overrides[] = {
            {cpu_pattern.c_str(), ggml_backend_cpu_buffer_type()}, {nullptr, nullptr},
        };
        ggml_backend_dev_t devices[] = {gpu, nullptr};
        auto params = llama_model_default_params();
        params.devices = devices;
        params.n_gpu_layers = -1;
        params.split_mode = LLAMA_SPLIT_MODE_NONE;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        params.tensor_buft_overrides = cpu_pattern.empty() ? nullptr : overrides;
        params.progress_callback = [](float, void*) { core::progress_beat(); return true; };
        model_file_.reset(platform::open_file_utf8(data.path, "rb"));
        if (!model_file_ || platform::fseek64(model_file_.get(), (int64_t) data.offset))
            return {Status::Error, "cannot open the pack's GGUF section"};
        weights_.reset(llama_model_load_from_file_ptr(model_file_.get(), params));
        if (!weights_) return {Status::Error, "failed to load Qwen3.5 MoE weights"};
        if (req.vision) {
            const auto image = pack.range("vision/mmproj");
            if (image.empty() || !projector_.write(image)) return {Status::Error, "cannot stage the pack's vision projector"};
            auto vision_params = mtmd_context_params_default();
            vision_params.use_gpu = true;
            vision_params.print_timings = false;
            vision_.reset(mtmd_init_from_file(projector_.name().c_str(), weights_.get(), vision_params));
            if (!vision_ || !mtmd_support_vision(vision_.get()))
                return {Status::Error, "cannot initialize the Qwen3.5 MoE vision encoder"};
        }
        log::info(kTag, "loaded GGUF, CUDA weights and RAM experts, vision %s", vision_ ? "on" : "off");
        return {};
    }

    const model::ModelDesc& desc() const override { return desc_; }
    Result make_session(std::unique_ptr<model::ModelSession>& out) override {
        return qwen35moe::make_session(weights_.get(), vision_.get(), request_, out);
    }

private:
    inline static std::once_flag backend_;
    model::ModelDesc desc_;
    model::LoadRequest request_;
    File model_file_;
    ProjectorFile projector_;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> weights_{nullptr, llama_model_free};
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision_{nullptr, mtmd_free};
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "qwen35moe"; }
    std::string validate(const GgufFile& gg) const override {
        const auto* a = gg.get("general.architecture");
        return a && a->s == arch() ? "" : "expected a qwen35moe pack";
    }
    model::ModelDesc describe(const GgufFile& gg) const override { return describe_pack(gg); }
    Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        if (req.paths.size() != 1) return {Status::Error, "expected one qwen35moe pack"};
        auto model = std::make_unique<Loaded>();
        if (auto result = model->open(req); !result.ok()) return result;
        out = std::move(model);
        return {};
    }
    int max_expert_cards() const override { return 0; }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    model::TokenNames token_names() const override {
        return {{"<|endoftext|>", "<|im_end|>"}, "<|im_start|>", "<|image_pad|>"};
    }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>\n";
        f.call_close = "\n</tool_call>";
        f.fn_open = "<function=";
        f.fn_mid = ">\n";
        f.fn_close = "</function>";
        f.param_open = "<parameter=";
        f.param_mid_text = f.param_mid_value = ">\n";
        f.param_close = "\n</parameter>\n";
        f.text_end = "</parameter>";
        f.trigger = "<tool_call>";
        return f;
    }
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (name == "--kv") o.kv = args.next("--kv");
        else if (name == "--spec") {
            const std::string_view value = args.next("--spec");
            o.spec = value == "0" ? 0 : value == "1" ? 1 : -1;
            o.spec_given = true;
        } else return false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8") {
            log::error(kTag, "--kv expects fp16 or int8");
            return 2;
        }
        if (o.spec < 0 || o.spec > 1) {
            log::error(kTag, "--spec expects 0 or 1");
            return 2;
        }
        o.prompt_cache = 0;
        return std::nullopt;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}
