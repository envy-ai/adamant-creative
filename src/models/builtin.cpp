#include "basalt/models/builtin.hpp"

#include "basalt/model/adapter.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "models/mistral5/adapter.hpp"
#include "models/hy4flash/adapter.hpp"
#include "models/deepseek41/adapter.hpp"
#ifdef BASALT_QWEN35MOE
#include "models/qwen35moe/adapter.hpp"
#endif

namespace basalt::models {

void register_builtin_models() {
    if (model::find_adapter("hy_v4_flash") == nullptr) model::register_adapter(hy4flash::make_adapter());
    if (model::find_adapter("deepseek41") == nullptr) model::register_adapter(deepseek41::make_adapter());
    if (model::find_adapter("mistral5") == nullptr) model::register_adapter(mistral5::make_adapter());
    if (model::find_adapter("qwen4exp") == nullptr) model::register_adapter(qwen4exp::make_adapter());
#ifdef BASALT_QWEN35MOE
    if (model::find_adapter("qwen35moe") == nullptr) model::register_adapter(qwen35moe::make_adapter());
#endif
}

}  // namespace basalt::models
