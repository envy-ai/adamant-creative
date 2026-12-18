// Load the control-vector files selected by the CLI.
#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include <array>
#include <span>
#include <string>
#include <vector>

namespace basalt::core {
class ModelFile;
struct ModelGeometry;
}

namespace basalt::models::qwen4exp {
struct Options;
}

namespace basalt::models::qwen4exp::cli {

using ControlPrompts = std::array<std::vector<std::vector<int64_t>>, 2>;

bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary,
                          std::string& error);
bool read_control_prompts(const Options& o, const basalt::core::ModelFile& model, ControlPrompts& groups,
                          std::string& error);
bool write_control_vector(const std::string& path, int64_t width, std::span<const float> directions,
                          std::string& error);

}  // namespace basalt::models::qwen4exp::cli
