#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/cli/options.hpp"

using basalt::models::qwen4exp::Options;
namespace cli = basalt::models::qwen4exp::cli;

int main() {
    for (bool merge : {false, true}) {
        for (int every : {-1, 0, 4}) {
            for (int swaps : {0, 16, 96}) {
                Options o;
                o.serve = true;
                o.expert_profile = "test.prof";
                o.lora = "test.qla";
                o.lora_merge = merge;
                if (every >= 0) {
                    o.adapt_every_given = true;
                    o.adapt_every = every;
                }
                o.adapt_swaps = swaps;
                if (cli::resolve_model_options(o, false) || cli::resolve_lora_options(o, true, false)) return 1;
                if (o.adapt_every != (every < 0 ? 1 : every) || o.adapt_swaps != swaps) return 2;
                if (o.mmap_experts == merge || o.conversation_cache_disk_mib != 0) return 3;
                if (every != 0 || swaps != 0) continue;
                o.route_prior = 0.5f;
                if (!cli::resolve_lora_options(o, true, false)) return 4;
            }
        }
    }
}
