#pragma once
#include <cstdint>
#include <string>

namespace basalt::core { class WeightTable; class ArenaExpertSource; }

namespace basalt::qfn_lora {
struct Pair {
    const float *a = nullptr, *b = nullptr;
    int in = 0, out = 0;
    float scale = 0;
    float* tmp = nullptr;
    void add(const float* x, float* y, int n, void* stream,
             const int32_t* ids = nullptr, const int32_t* dst = nullptr,
             const int32_t* tok = nullptr, float* up = nullptr) const;
    void merge(void* bf16) const;
};

struct Layer {
    Pair q, k, v, o, gate, up, down, gu_experts, down_experts, ple_key, ple_value;
};

// One immutable set of projections for the lifetime of the engine and its graphs.
struct Adapter {
    bool merge_requested = false;
    bool merged = false;
    bool merge_dense(const core::WeightTable& wt, std::string& err);
    bool merge_head(void* weights, int type, std::string& err);
    bool merge_experts(core::ArenaExpertSource& src, std::string& err);
    Layer layers[48];
    Pair head;
    float* storage = nullptr;
    bool load(const std::string& path, float scale, const core::WeightTable& wt, std::string& err);
    ~Adapter();
};
inline Adapter* current = nullptr;
inline bool active() { return current != nullptr && !current->merged; }
}  // namespace basalt::qfn_lora
