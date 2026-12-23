#include "models/hy4flash/adapter.hpp"
#include "models/hy4flash/meta.hpp"
#include "models/hy4flash/model.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/log.hpp"
#include "basalt/core/diag.hpp"

namespace basalt::models::hy4flash {
namespace {
const char* kSuffix = ":6124c78e";
class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kGgufArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    model::Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        auto m = std::make_unique<Hy4Model>();
        auto r = m->open(req);
        if (r.ok()) out = std::move(m);
        return r;
    }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "hy_v4"}; }
    PreTokenizer pretokenizer() const override { return {"hy_v4", pretok_hy4}; }
    int max_expert_cards() const override { return 0; }
    const char* model_name() const override { return "Hy4-flash"; }
    model::TokenNames token_names() const override {
        return {{"<｜hy_end:6124c78e｜>"}, "<｜hy_start:6124c78e｜>", "<｜hy_image▁pad:6124c78e｜>"};
    }
    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        return {{model::SideTableSpec::Kind::Engram, "per_layer_token_embd.weight", 96, 0}};
    }
    program::grammar::ToolForm tool_form() const override {
        const std::string s = kSuffix;
        program::grammar::ToolForm f;
        f.call_open = "<tool_calls" + s + ">";
        f.call_close = "</tool_calls" + s + ">";
        f.fn_open = "<tool_call" + s + ">";
        f.fn_close = "</tool_call" + s + ">";
        f.param_open = "<arg_key" + s + ">";
        f.param_mid_text = "</arg_key" + s + "><arg_value" + s + ">";
        f.param_mid_value = f.param_mid_text;
        f.param_close = "</arg_value" + s + ">";
        f.text_end = f.param_close;
        f.calls_share_block = true;
        f.trigger = f.call_open;
        return f;
    }
    program::grammar::ReplyForm reply_form() const override {
        return {"<think:6124c78e>", "</think:6124c78e>"};
    }
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (name == "--kv") o.kv = args.next("--kv");
        else if (name == "--exp") {
            if (!core::parse_experiments(args.next("--exp"))) {
                log::error("basalt hy4flash", "--exp expects NAME=VALUE pairs");
                code=2;
            }
        }
        else if (name == "--expert-retention") o.expert_retention = true;
        else if (name == "--expert-prefetch") o.expert_prefetch = true;
        else if (name == "--prefill-chunk-limit") {
            const std::string value = args.next("--prefill-chunk-limit");
            if (value == "8" || value == "512" || value == "1024" || value == "2048" ||
                value == "4096" || value == "8192" || value == "16384") o.prefill_chunk_limit = std::stoi(value);
            else {
                log::error("basalt hy4flash", "--prefill-chunk-limit expects 8, 512, 1024, 2048, 4096, 8192 or 16384");
                code = 2;
            }
        } else if (name == "--spec") {
            std::string value = args.next("--spec");
            if (value.size() != 1 || value[0] < '0' || value[0] > '8') { log::error("basalt hy4flash", "--spec expects 0 through 8"); code = 2; }
            else o.spec = value[0] - '0';
            o.spec_given = true;
        } else return false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.kv.empty()) o.kv = "int8-convrot";
        if (parse_kv(o.kv)==KvFormat::Invalid) {
            log::error("basalt hy4flash", "--kv expects fp16, fp8, f32, int8-convrot or int4-convrot"); return 2;
        }
        if (o.batch > 1 || o.spec > 8) {
            log::error("basalt hy4flash", "one session with a maximum window of eight tokens"); return 2;
        }
        return std::nullopt;
    }
};
}
std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }
} // namespace basalt::models::hy4flash
