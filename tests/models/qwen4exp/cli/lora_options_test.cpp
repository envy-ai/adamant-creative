#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/cli/options.hpp"

using basalt::models::qwen4exp::Options;
namespace cli = basalt::models::qwen4exp::cli;

int main() {
    namespace qw = basalt::models::qwen4exp;
    struct ShapeRestore {
        int saved = qw::shape_index();
        ~ShapeRestore() { qw::active_shape_index_ref() = saved; }
    } restore;
    qw::active_shape_index_ref() = qw::kFlashShape;
    {
        Options o;
        o.serve = true;
        o.batch = 2;
        if (cli::prepare_input_options(o) || o.kv != "int8") return 14;
    }
    {
        Options o;
        o.serve = true;
        o.batch = 2;
        o.kv = "int8-convrot";
        if (!cli::prepare_input_options(o)) return 15;
    }
    for (int shape : {qw::kMoeShape, qw::kA3bShape}) {
        qw::active_shape_index_ref() = shape;
        Options o;
        o.serve = true;
        if (cli::prepare_input_options(o) || o.kv != "fp16") return 16;
    }
    qw::active_shape_index_ref() = qw::kFlashShape;
    for (const char* kv : {"", "int8-convrot", "int8", "fp16", "q4_0", "k8v4"}) {
        Options o;
        o.serve = true;
        o.kv = kv;
        if (cli::prepare_input_options(o)) return 12;
        if (o.kv != (std::string(kv).empty() ? "int8-convrot" : kv)) return 13;
    }
    Options options;
    if (options.pipeline_cpu || options.pair_prefill || options.lend_head || options.exclusive_merged) return 7;
    options.pair_prefill = options.lend_head = true;
    if (!cli::resolve_lora_options(options, true, false)) return 8;
    options.serve = true;
    if (cli::resolve_lora_options(options, true, false) || !cli::resolve_lora_options(options, false, false) ||
        !cli::resolve_lora_options(options, true, true)) return 9;
    options.exclusive_merged = true;
    if (!cli::resolve_lora_options(options, true, false)) return 10;
    options.expert_profile = "test.prof";
    options.lora = "test.qla";
    options.lora_merge = true;
    options.lora_scale = 1;
    if (cli::resolve_model_options(options, false) || cli::resolve_lora_options(options, true, false)) return 11;
    Options disabled;
    disabled.lora = "disabled.qla";
    disabled.lora_scale = 0;
    disabled.lora_merge = true;
    if (cli::resolve_lora_options(disabled, true, false) || !disabled.profile_adapter.empty() ||
        disabled.profile_merged || disabled.profile_scale != 0) return 6;
    for (bool merge : {false, true}) {
        for (int every : {-1, 0, 4}) {
            for (int swaps : {0, 16, 96}) {
                Options o;
                o.serve = true;
                o.expert_profile = "test.prof";
                o.lora = "test.qla";
                o.lora_merge = merge;
                o.lora_scale = 0.625f;
                if (every >= 0) {
                    o.adapt_every_given = true;
                    o.adapt_every = every;
                }
                o.adapt_swaps = swaps;
                if (cli::resolve_model_options(o, false) || cli::resolve_lora_options(o, true, false)) return 1;
                if (o.adapt_every != (every < 0 ? 1 : every) || o.adapt_swaps != swaps) return 2;
                if (o.mmap_experts == merge || o.conversation_cache_disk_mib != 0) return 3;
                if (o.profile_adapter != o.lora || o.profile_scale != o.lora_scale || o.profile_merged != merge)
                    return 5;
                if (every != 0 || swaps != 0) continue;
                o.route_prior = 0.5f;
                if (!cli::resolve_lora_options(o, true, false)) return 4;
            }
        }
    }
}
