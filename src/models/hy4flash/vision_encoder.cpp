#include "models/hy4flash/vision_encoder.hpp"

#include "basalt/vision/mmproj.hpp"

namespace basalt::models::hy4flash {

bool ImageEncoder::stage(const core::FileRange& section, int n_embd, std::string& err) {
    if (section.empty() || !section.bytes) {
        err = "--vision needs the pack's vision/mmproj section";
        return false;
    }
    vision::Mmproj mp;
    if (!mp.open(section, err, kProjector)) return false;
    if (mp.hp().proj != n_embd) {
        err = "vision projector width differs from the text model";
        return false;
    }
    auto encoder = std::make_unique<vision::CudaEncoder>();
    if (!encoder->init(mp, vision_geometry().max_tokens, err)) return false;
    mp.release();
    // Initialize the product library and run the encoder before the expert tier occupies the remaining VRAM.
    const vision::Image gray{64, 64, std::vector<uint8_t>(64 * 64 * 3, 128)};
    ImagePlan plan;
    std::vector<float> patches, rows;
    if (!plan_image(gray.w, gray.h, plan, err)) return false;
    image_patches(gray, plan, patches);
    if (!encoder->encode(patches, plan.canvas, rows)) {
        err = encoder->last_error();
        return false;
    }
    if (rows.size() != (size_t) plan.n_rows() * n_embd) {
        err = "the projector returned an unexpected number of warm-up rows";
        return false;
    }
    n_embd_ = n_embd;
    enc_ = std::move(encoder);
    return true;
}

bool ImageEncoder::encode(const vision::Image& img, const ImagePlan& plan, std::vector<float>& rows,
                          int& n_rows, int& nx, int& ny, std::string& err) {
    if (!enc_) {
        err = "started without --vision";
        return false;
    }
    std::vector<float> patches;
    image_patches(img, plan, patches);
    if (!enc_->encode(patches, plan.canvas, rows)) {
        err = "vision encoder failed: " + enc_->last_error();
        return false;
    }
    if (plan.n_rows() <= 0 || rows.size() != (size_t) plan.n_rows() * n_embd_) {
        err = "the projector returned an unexpected number of rows";
        return false;
    }
    n_rows = plan.n_rows();
    nx = plan.ow + 1;
    ny = plan.oh;
    return true;
}

} // namespace basalt::models::hy4flash
