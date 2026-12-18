#include "basalt/models/builtin.hpp"

#include "basalt/model/adapter.hpp"
#include "models/qwen4exp/adapter.hpp"
#ifdef BASALT_QWEN35MOE
#include "models/qwen35moe/adapter.hpp"
#endif

namespace basalt::models {

void register_builtin_models() {
    if (model::find_adapter("qwen4exp") == nullptr) model::register_adapter(qwen4exp::make_adapter());
#ifdef BASALT_QWEN35MOE
    if (model::find_adapter("qwen35moe") == nullptr) model::register_adapter(qwen35moe::make_adapter());
#endif
}

}  // namespace basalt::models
