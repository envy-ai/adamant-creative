#pragma once
#include "basalt/platform/mapped_file.hpp"
#include <cstdint>
#include <string>

namespace basalt::core { class WeightTable; class ExpertSource; class ExpertCache; }

namespace basalt::qfn_lora {
struct Pair {
    const float *a = nullptr, *b = nullptr;
    int in = 0, out = 0;
    float scale = 0;
    float* tmp = nullptr;
    void add(const float* x, float* y, int n, void* stream,
             const int32_t* ids = nullptr, const int32_t* dst = nullptr,
             const int32_t* tok = nullptr, float* up = nullptr,
             const int32_t* grp_start = nullptr, const int32_t* n_groups = nullptr) const;
    void merge(void* bf16) const;
};

struct Layer {
    Pair q, k, v, o, gate, up, down, gu_experts, down_experts, ple_key, ple_value;
    struct HostPair { const float* a = nullptr; const float* b = nullptr; };
    HostPair host_gu_experts, host_down_experts;
};

// One immutable set of projections for the lifetime of the engine and its graphs.
struct Adapter {
    bool merge_requested = false;
    bool merged = false;
    bool layerwise = false;
    bool merge_dense(const core::WeightTable& wt, std::string& err);
    bool merge_head(void* weights, int type, std::string& err);
    bool merge_experts(core::ExpertSource& src, std::string& err, core::ExpertCache* cache = nullptr);
    Layer layers[48];
    Pair head;
    float* storage = nullptr;
    platform::MappedFile host_file;
    bool load(const std::string& path, float scale, const core::WeightTable& wt, std::string& err);
    ~Adapter();
};
inline Adapter* current = nullptr;
inline bool active() { return current != nullptr && !current->merged && !(current->layerwise && !current->storage); }
}  // namespace basalt::qfn_lora
