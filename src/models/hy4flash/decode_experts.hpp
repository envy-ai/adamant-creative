#pragma once

#include "models/hy4flash/model.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <string>

namespace basalt::models::hy4flash {

class DecodeExperts {
public:
    struct DeviceBuffers {
        float* cpu_parts;
        uint64_t* pointers;
        int32_t *starts, *groups, *tokens, *destinations;
        void *quantized, *scratch;
    };
    DecodeExperts(Hy4Model& model, cudaStream_t stream);
    ~DecodeExperts();
    DecodeExperts(const DecodeExperts&) = delete;
    DecodeExperts& operator=(const DecodeExperts&) = delete;

    void run(int layer, int rows, const float* lat, const int32_t* ids, float* parts,
             kernels::cpu::ExpertPool& pool, model::ModelSession::ExpertCounts& counts,
             bool stable, DeviceBuffers dev, const std::function<void()>& shared);
    void finish_pending();
    void observe_prompt(int layer, const int32_t* ids, int rows);
    std::string info_words() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace basalt::models::hy4flash
