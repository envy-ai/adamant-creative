#pragma once

#include "basalt/model/adapter.hpp"

#include <llama.h>
#include <mtmd.h>

namespace basalt::models::qwen35moe {

model::Result make_session(llama_model* weights, mtmd_context* vision, const model::LoadRequest& options,
                           std::unique_ptr<model::ModelSession>& out);

}
