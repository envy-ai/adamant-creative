#pragma once

#include "basalt/prefill/moe_mmq.hpp"

namespace basalt::models::mistral5 {

// A single dense matrix applied to contiguous prompt rows, without an expert permutation.
inline void prompt_product(prefill::mmq::Context& ctx, int type, const void* weights, int64_t width, int64_t height,
                           const float* x, int rows, void* xq, float* y, void* stream) {
    namespace mmq = basalt::prefill::mmq;
    mmq::quantize(x, nullptr, xq, type, width, width, rows, stream);
    mmq::Product p;
    p.w = weights;
    p.type = type;
    p.w_rows = height;
    p.w_cols = width;
    p.expert_bytes = mmq::matrix_bytes(type, height, width);
    p.n = 1;
    p.xq = xq;
    p.total_rows = p.max_rows = rows;
    p.dst = y;
    p.ld_dst = height;
    ctx.run(p, stream);
}

}  // namespace basalt::models::mistral5
