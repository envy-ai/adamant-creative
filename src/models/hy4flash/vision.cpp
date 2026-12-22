// src/models/hy4flash/vision.cpp - see vision.hpp.
#include "models/hy4flash/vision.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::hy4flash {

bool plan_image(int w, int h, ImagePlan& p, std::string& err) {
    if (w <= 0 || h <= 0) { err = "an empty image"; return false; }
    if (std::max(w, h) / (double) std::min(w, h) > kMaxAspect) {
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + "; the aspect ratio must stay under " +
              std::to_string(kMaxAspect);
        return false;
    }
    const vision::Geometry g = vision_geometry();
    const int f = g.patch * g.merge;
    // The processor rounds half to even and checks the token count before enforcing a minimum side.
    const double x = (double)w / f, y = (double)h / f;
    int64_t nx = (int64_t)std::nearbyint(x), ny = (int64_t)std::nearbyint(y);
    if (nx * ny > g.max_tokens) {
        const double scale = std::sqrt((double)w * h / ((double)g.max_tokens * f * f));
        nx = (int64_t)std::floor(x / scale);
        ny = (int64_t)std::floor(y / scale);
    } else if (nx * ny < g.min_tokens) {
        const double scale = std::sqrt((double)g.min_tokens * f * f / ((double)w * h));
        nx = (int64_t)std::ceil(x * scale);
        ny = (int64_t)std::ceil(y * scale);
    }
    if (nx <= 0 || ny <= 0 || nx * ny > g.max_tokens) {
        err = "invalid Hy4 image grid";
        return false;
    }
    p.canvas = {(int)nx * f, (int)ny * f};
    p.gx = p.canvas.w / g.patch;
    p.gy = p.canvas.h / g.patch;
    p.ow = p.canvas.w / f;
    p.oh = p.canvas.h / f;
    return true;
}

void image_patches(const vision::Image& src, const ImagePlan& plan, std::vector<float>& patches) {
    std::vector<float> planar;
    vision::normalize_planar(vision::resize_bicubic_to(src, plan.canvas.w, plan.canvas.h), planar);
    vision::patchify(planar, plan.canvas, vision_geometry(), patches);
}

bool RopeTrack::restore(const std::vector<RopePos>& cells) {
    int64_t first = -1;
    for (size_t i = 0; i < cells.size(); ++i) {
        const RopePos& p = cells[i];
        const RopePos prev = i ? cells[i - 1] : RopePos{};
        const int64_t next = i ? (int64_t) prev.last() + 1 : 0;
        if (p.image != 0 && p.image != 1) return false;
        if (p.t < 0 || p.h < p.t || p.w < p.t || p.last() > (int64_t) i) return false;
        if (!p.image) {
            if (p.t != next || p.h != p.t || p.w != p.t) return false;
        } else {
            if (first < 0) first = (int64_t) i;
            if (!i || !prev.image || p.t != prev.t) {
                if (p.t != next || p.h != p.t || p.w != p.t) return false;
            } else {
                const bool column = p.h == prev.h && p.w == prev.w + 1;
                const bool row = p.h == prev.h + 1 && p.w == p.t;
                if (!column && !row) return false;
            }
        }
    }
    cells_ = cells;
    first_image_ = first;
    return true;
}

}  // namespace basalt::models::hy4flash
