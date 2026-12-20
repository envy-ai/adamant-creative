#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/mistral5/meta.hpp"
#include "models/mistral5/model.hpp"
#include "pretok_cased.hpp"
#include <charconv>

namespace basalt::models::mistral5 {
namespace {

void pretok_mistral5(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    model::Result load(const model::LoadRequest& req, std::unique_ptr<model::LoadedModel>& out) const override {
        auto model = std::make_unique<Mistral5Model>();
        auto result = model->open(req);
        if (result.ok()) out = std::move(model);
        return result;
    }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "mistral5"}; }
    PreTokenizer pretokenizer() const override { return {"mistral5", pretok_mistral5, true}; }
    model::TokenNames token_names() const override { return {{"</s>"}, "[INST]", "[IMG]"}; }
    int max_expert_cards() const override { return 1; }
    const char* model_name() const override { return "Mistral 5 Nano"; }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "[TOOL_CALLS]";
        f.fn_mid = "[ARGS]";
        f.json_args = true;
        f.trigger = f.call_open;
        return f;
    }
    program::grammar::ReplyForm reply_form() const override { return {"[THINK]", "[/THINK]", true}; }
    bool parse_flag(const std::string& name, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (name == "--kv") o.kv = args.next("--kv");
        else if (name == "--exp") {
            if (!core::parse_experiments(args.next("--exp"))) {
                log::error("basalt mistral5", "--exp needs NAME=VALUE");
                code = 2;
            }
        } else if (name == "--spec") {
            const std::string_view value = args.next("--spec");
            auto r = std::from_chars(value.data(), value.data() + value.size(), o.spec);
            if (r.ec != std::errc{} || r.ptr != value.data() + value.size()) {
                log::error("basalt mistral5", "--spec expects 0..4");
                code = 2;
            }
            o.spec_given = true;
        } else return false;
        return true;
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp8" && o.kv != "int8") {
            log::error("basalt mistral5", "--kv expects fp8 or int8");
            return 2;
        }
        if (!o.spec_given) o.spec = 4;
        if (o.spec < 0 || o.spec > 4) {
            log::error("basalt mistral5", "--spec expects 0..4");
            return 2;
        }
        if (o.batch > 1 || o.conversation_cache_mib || o.conversation_cache_disk_mib) {
            log::error("basalt mistral5", "one slot; conversation parking unavailable");
            return 2;
        }
        return std::nullopt;
    }
};

} // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

} // namespace basalt::models::mistral5
