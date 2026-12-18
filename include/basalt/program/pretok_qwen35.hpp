#pragma once

#include <cstddef>
#include <vector>

namespace basalt::program::tokenizer {

void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends);

}
