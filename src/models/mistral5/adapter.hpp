#pragma once
#include "basalt/model/adapter.hpp"

namespace basalt::models::mistral5 {
std::unique_ptr<model::ModelAdapter> make_adapter();
}
