#pragma once

#include "basalt/model/adapter.hpp"

namespace basalt::models::qwen35moe {
std::unique_ptr<model::ModelAdapter> make_adapter();
}
