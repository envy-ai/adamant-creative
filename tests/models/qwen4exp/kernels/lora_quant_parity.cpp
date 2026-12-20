#include "basalt/models/qwen4exp/lora_quant.hpp"
#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using basalt::qfn_lora::merge_quant_lora_row;
using basalt::qfn_lora::quant_lora_supported;
using basalt::qfn_lora::QuantLoraStats;

namespace {

bool close(double actual, double expected) {
    return std::abs(actual - expected) <= 2e-5 * std::max(std::abs(expected), 1e-20);
}

int check_type(ggml_type type, std::mt19937& rng) {
    if (!quant_lora_supported(type)) {
        std::fprintf(stderr, "%s unsupported\n", ggml_type_name(type));
        return 1;
    }
    const auto* traits = ggml_get_type_traits(type);
    const int n = int(traits->blck_size);
    const size_t nb = traits->type_size;
    constexpr int blocks = 24;
    const int cols = blocks * n;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> base(cols), delta(cols), actual(cols);
    std::vector<uint8_t> original(blocks * nb), row;
    if (traits->from_float_ref) {
        for (float& v : base) v = 0.04f * normal(rng);
        traits->from_float_ref(base.data(), original.data(), cols);
    } else {
        // Every index, sign and scale code is valid in these IQ formats.
        // Supply native packed bytes directly, using finite fp16 block scales.
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.00390625f);
        for (uint8_t& v : original) v = uint8_t(rng());
        for (int b = 0; b < blocks; ++b)
            std::memcpy(original.data() + b * nb, &d, sizeof(d));
    }
    traits->to_float(original.data(), base.data(), cols);
    const char* name = traits->type_name;
    int failures = 0;
    auto require = [&](bool ok, const char* msg) {
        if (!ok) {
            std::fprintf(stderr, "%s: %s\n", name, msg);
            ++failures;
        }
    };

    row = original;
    QuantLoraStats zero;
    merge_quant_lora_row(type, row.data(), cols, delta.data(), &zero);
    require(row == original, "zero update changed native bytes");
    require(zero.requested_sq == 0 && zero.applied_sq == 0 && zero.residual_sq == 0,
            "zero update changed statistics");

    // Leave the first block at zero, test small and strong random updates on
    // other blocks, and independently recompute all three statistics with the
    // production ggml decoder.
    for (int j = n; j < cols; ++j) {
        const float relative = j < cols / 2 ? 0.03f : 0.35f;
        delta[j] = relative * std::abs(base[j]) * normal(rng);
    }
    QuantLoraStats stats;
    merge_quant_lora_row(type, row.data(), cols, delta.data(), &stats);
    require(std::equal(row.begin(), row.begin() + nb, original.begin()), "untouched block changed");
    traits->to_float(row.data(), actual.data(), cols);
    double requested = 0, applied = 0, residual = 0;
    for (int b = 0; b < blocks; ++b) {
        double block_requested = 0, block_residual = 0;
        for (int i = 0; i < n; ++i) {
            const int j = b * n + i;
            const double movement = double(actual[j]) - base[j];
            const double r = double(delta[j]) - movement;
            block_requested += double(delta[j]) * delta[j];
            block_residual += r * r;
            applied += movement * movement;
        }
        requested += block_requested;
        residual += block_residual;
        require(block_residual <= block_requested * (1.0 + 2e-6), "reconstruction error exceeded original block");
    }
    require(close(stats.requested_sq, requested), "requested norm does not match reference");
    require(close(stats.applied_sq, applied), "applied norm does not match reference");
    require(close(stats.residual_sq, residual), "residual norm does not match reference");
    require(applied > 0 && residual < requested, "random update did not improve reconstruction");

    // Refit a pure multiplicative update: codes can stay fixed and the block
    // scale alone should represent nearly the entire requested delta.
    row = original;
    for (int j = 0; j < cols; ++j) delta[j] = 0.125f * base[j];
    QuantLoraStats fit;
    merge_quant_lora_row(type, row.data(), cols, delta.data(), &fit);
    require(fit.requested_sq > 0 && fit.residual_sq < 1e-3 * fit.requested_sq,
            "block scale refit did not recover a proportional update");
    auto second = original;
    merge_quant_lora_row(type, second.data(), cols, delta.data(), &fit);
    require(second == row, "identical update is not deterministic");
    require(fit.residual_sq < 1e-3 * fit.requested_sq, "statistics failed to accumulate");
    std::printf("%s residual/requested %.6f (random), scale refit %.6g\n", name,
                residual / requested, fit.residual_sq / fit.requested_sq);
    return failures;
}

} // namespace

int main() {
    std::mt19937 rng(771);
    int failures = 0;
    for (ggml_type t : {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                        GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q2_0,
                        GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q5_0})
        failures += check_type(t, rng);
    if (quant_lora_supported(GGML_TYPE_COUNT)) ++failures;
    return failures ? 1 : 0;
}
