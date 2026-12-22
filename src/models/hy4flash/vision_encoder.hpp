#pragma once

#include "basalt/vision/encoder_cuda.hpp"
#include "models/hy4flash/vision.hpp"

#include <memory>

namespace basalt::models::hy4flash {

/// Holds one encoder region, sized at model load before the expert cache is allocated.
class ImageEncoder {
public:
    ImageEncoder() = default;
    ~ImageEncoder() = default;
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    bool stage(const core::FileRange& section, int n_embd, std::string& err);
    bool staged() const { return enc_ != nullptr; }
    size_t device_bytes() const { return enc_ ? enc_->device_bytes() : 0; }
    bool encode(const vision::Image& img, const ImagePlan& plan, std::vector<float>& rows, int& n_rows,
                int& nx, int& ny, std::string& err);

private:
    std::unique_ptr<vision::CudaEncoder> enc_;
    int n_embd_ = 0;
};

} // namespace basalt::models::hy4flash
