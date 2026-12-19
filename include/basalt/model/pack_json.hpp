// basalt/model/pack_json.hpp - the small readers every model's pack shares: a meta JSON array as a vector (a missing or
// non-array node reads as empty), a number with its default, a long integer array out of the meta's raw text, and the
// layer a tensor's name says.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::model::pack_json {

/// A number of the meta; `d` when the node is missing or is not one.
inline double num_or(const core::Json* j, double d) { return j && j->is_number() ? j->num() : d; }

}  // namespace basalt::model::pack_json
