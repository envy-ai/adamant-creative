#pragma once

#include "models/hy4flash/model.hpp"

#include <cuda_runtime.h>
#include <memory>

namespace basalt::models::hy4flash {

class DecodeExperts;

// MMQ routed experts for a prompt chunk. Workspace is device memory, aligned to 256 bytes.
// A loaned cache slot's original bytes are in backup, starting at first_loan.
class PromptExperts {
public:
    // Zero when the pack or device does not support the MMQ path.
    static size_t bytes(const Hy4Model& m, int max_rows);
    PromptExperts(Hy4Model& m, int max_rows, uint8_t* workspace, cudaStream_t stream,
                  int first_loan, const uint8_t* backup, DecodeExperts* decode);
    ~PromptExperts();
    PromptExperts(const PromptExperts&) = delete;
    PromptExperts& operator=(const PromptExperts&) = delete;

    // lat: [rows, latent], ids: [rows, n_used], parts: [rows*n_used, latent].
    // Results are unweighted, in routing order, and ready on stream.
    void run(int layer, int rows, const float* lat, const int32_t* ids, float* parts);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::hy4flash
