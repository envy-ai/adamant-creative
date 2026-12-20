#include "basalt/models/qwen4exp/lora_quant.hpp"
#include "basalt/ggml/ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>

namespace basalt::qfn_lora {
namespace {

constexpr size_t max_block = 292; // size of block_q8_K (largest ggml block)
using Bytes = std::array<uint8_t, max_block>;
using Values = std::array<float, QK_K>;

// A codebook is sparse within a small Cartesian grid. For each rounded point,
// store its four nearest valid codewords. Looking up the closest independent
// levels is exact when that point belongs to the codebook. Else evaluate its
// neighbours and the original code against the continuous target.
template <int Dim, int Levels, int Count, int Cells, typename Word>
class GridLookup {
public:
    GridLookup(const Word* words, const std::array<int, Levels>& levels) : levels_(levels) {
        for (int i = 0; i < Count; ++i)
            for (int j = 0; j < Dim; ++j)
                grids_[i][j] = uint8_t(words[i] >> (8 * j));
        for (int k = 0; k < Cells; ++k) {
            std::array<int, Dim> point{};
            int key = k;
            for (int& v : point) {
                v = levels_[key % Levels];
                key /= Levels;
            }
            std::array<int, 4> distances;
            distances.fill(std::numeric_limits<int>::max());
            for (int i = 0; i < Count; ++i) {
                int distance = 0;
                for (int j = 0; j < Dim; ++j) {
                    const int d = grids_[i][j] - point[j];
                    distance += d * d;
                }
                for (int n = 0; n < 4; ++n) {
                    if (distance < distances[n]) {
                        for (int m = 3; m > n; --m) {
                            distances[m] = distances[m - 1];
                            cells_[k][m] = cells_[k][m - 1];
                        }
                        distances[n] = distance;
                        cells_[k][n] = uint16_t(i);
                        break;
                    }
                }
            }
            exact_[k] = distances[0] == 0;
        }
    }

    int nearest(const float* x, int old) const {
        int key = 0, stride = 1;
        for (int j = 0; j < Dim; ++j) {
            int digit;
            if constexpr (Levels == 3) {
                digit = (x[j] > 16.5f) + (x[j] > 34.f);
            } else if (levels_[0] == 1) {
                digit = int(std::min(x[j] * 0.5f, 7.f));
            } else {
                digit = x[j] >= 57.f ? 7 : int(std::min(x[j] * 0.125f, 6.f));
            }
            key += stride * digit;
            stride *= Levels;
        }
        if (exact_[key]) return cells_[key][0];
        int best = old;
        float best_error = distance(x, old);
        for (int code : cells_[key]) {
            const float e = distance(x, code);
            if (e < best_error) {
                best = code;
                best_error = e;
            }
        }
        return best;
    }

    int value(int code, int j) const { return grids_[code][j]; }

private:
    float distance(const float* x, int code) const {
        float e = 0;
        for (int j = 0; j < Dim; ++j) {
            const float d = x[j] - grids_[code][j];
            e += d * d;
        }
        return e;
    }

    std::array<int, Levels> levels_;
    std::array<std::array<uint8_t, Dim>, Count> grids_{};
    std::array<std::array<uint16_t, 4>, Cells> cells_{};
    std::array<bool, Cells> exact_{};
};

const auto& iq2_lookup() {
    static const GridLookup<8, 3, 1024, 6561, uint64_t> t(iq2s_grid, {8, 25, 43});
    return t;
}
const auto& iq3s_lookup() {
    static const GridLookup<4, 8, 512, 4096, uint32_t> t(iq3s_grid, {1, 3, 5, 7, 9, 11, 13, 15});
    return t;
}
const auto& iq3xxs_lookup() {
    static const GridLookup<4, 8, 256, 4096, uint32_t> t(iq3xxs_grid, {4, 12, 20, 28, 36, 44, 52, 62});
    return t;
}

// Convert target to an absolute codebook vector and independent sign mask at
// a given (possibly negative) effective scale.
template <int Dim>
uint8_t magnitudes(const float* target, float scale, float (&mag)[Dim]) {
    const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
    uint8_t signs = 0;
    for (int j = 0; j < Dim; ++j) {
        const float v = target[j] * inverse;
        signs |= uint8_t(v < 0.f) << j;
        mag[j] = std::abs(v);
    }
    return signs;
}

// Given the original block orientation and the new block d, update only a
// subgroup's scale code by fitting its unchanged codeword to the target.
float ideal_multiplier(const float* base, const float* target, int n, float old_mult,
                       float old_d, float new_d) {
    float dot = 0, norm = 0;
    for (int j = 0; j < n; ++j) {
        dot += base[j] * target[j];
        norm += base[j] * base[j];
    }
    if (!norm || !new_d) return old_mult;
    return (old_mult * old_d / new_d) * (dot / norm);
}

// Every original component remains in its own independent decision cell
// when this conservative margin test succeeds. Its old codeword is then
// already the exact nearest valid grid point at the updated subgroup scale.
bool keep_codes(const float* base, const float* target, int n, float old_scale,
                float new_scale, float half_gap) {
    if (old_scale == 0.f || new_scale == 0.f) return false;
    const float ratio = new_scale / old_scale;
    const float margin = std::abs(new_scale) * half_gap;
    for (int j = 0; j < n; ++j)
        if (std::abs(target[j] - base[j] * ratio) >= margin) return false;
    return true;
}

int round_clamp(float value, int lo, int hi) {
    value = std::clamp(value, float(lo), float(hi));
    return int(std::floor(value + 0.5f));
}

void set_nibble(uint8_t& dest, int group, int code) {
    const int shift = 4 * (group & 1);
    dest = uint8_t((dest & ~(15 << shift)) | (code << shift));
}

// IQ2_S uses independent signs, eight magnitudes, and one scale nibble per 16
// elements. Reuse original grid indices as candidates in the sparse lookup.
void recode_iq2_s(block_iq2_s& b, const float* base, const float* x, float old_d) {
    const float d = ggml_fp16_to_fp32(b.d);
    const auto& grid = iq2_lookup();
    for (int g = 0; g < 16; ++g) {
        const int old = (b.scales[g / 2] >> (4 * (g & 1))) & 15;
        const float ideal = ideal_multiplier(base + g * 16, x + g * 16, 16, old + 0.5f, old_d, d);
        const int sc = round_clamp(ideal - 0.5f, 0, 15);
        set_nibble(b.scales[g / 2], g, sc);
        const float scale = d * (sc + 0.5f) * 0.25f;
        if (keep_codes(base + g * 16, x + g * 16, 16, old_d * (old + 0.5f) * 0.25f, scale, 8.f)) continue;
        for (int p = 2 * g; p < 2 * g + 2; ++p) {
            const int shift = 2 * (p & 3);
            const int orig = b.qs[p] | ((b.qh[p / 4] >> shift & 3) << 8);
            float mag[8];
            const uint8_t signs = magnitudes(x + 8 * p, scale, mag);
            const int code = grid.nearest(mag, orig);
            b.qs[p] = uint8_t(code);
            b.qh[p / 4] = uint8_t((b.qh[p / 4] & ~(3 << shift)) | ((code >> 8) << shift));
            b.qs[32 + p] = signs;
        }
    }
}

void recode_iq3_s(block_iq3_s& b, const float* base, const float* x, float old_d) {
    const float d = ggml_fp16_to_fp32(b.d);
    const auto& grid = iq3s_lookup();
    for (int g = 0; g < 8; ++g) {
        const int old = (b.scales[g / 2] >> (4 * (g & 1))) & 15;
        const float ideal = ideal_multiplier(base + g * 32, x + g * 32, 32, 2 * old + 1, old_d, d);
        const int sc = round_clamp((ideal - 1) * 0.5f, 0, 15);
        set_nibble(b.scales[g / 2], g, sc);
        const float scale = d * (2 * sc + 1);
        if (keep_codes(base + g * 32, x + g * 32, 32, old_d * (2 * old + 1), scale, 1.f)) continue;
        for (int p = 0; p < 8; ++p) {
            const int idx = 8 * g + p;
            const int orig = b.qs[idx] | (b.qh[g] >> p & 1) << 8;
            float mag[4];
            const uint8_t signs = magnitudes(x + 4 * idx, scale, mag);
            const int code = grid.nearest(mag, orig);
            b.qs[idx] = uint8_t(code);
            b.qh[g] = uint8_t((b.qh[g] & ~(1 << p)) | ((code >> 8) << p));
            const int shift = (p & 1) * 4;
            b.signs[idx / 2] = uint8_t((b.signs[idx / 2] & ~(15 << shift)) | (signs << shift));
        }
    }
}

void recode_iq3_xxs(block_iq3_xxs& b, const float* base, const float* x, float old_d) {
    const float d = ggml_fp16_to_fp32(b.d);
    const auto& grid = iq3xxs_lookup();
    for (int g = 0; g < 8; ++g) {
        uint32_t aux;
        std::memcpy(&aux, b.qs + 64 + 4 * g, 4);
        const int old = aux >> 28;
        const float ideal = ideal_multiplier(base + g * 32, x + g * 32, 32, old + 0.5f, old_d, d);
        const int sc = round_clamp(ideal - 0.5f, 0, 15);
        uint32_t packed = uint32_t(sc) << 28;
        const float scale = d * (sc + 0.5f) * 0.5f;
        if (keep_codes(base + g * 32, x + g * 32, 32, old_d * (old + 0.5f) * 0.5f, scale, 4.f)) {
            packed |= aux & 0x0fffffff;
            std::memcpy(b.qs + 64 + 4 * g, &packed, 4);
            continue;
        }
        for (int p = 0; p < 4; ++p) {
            const int idx = 8 * g + 2 * p;
            float mag[8];
            uint8_t signs = magnitudes(x + 4 * idx, scale, mag);
            int codes[2] = {grid.nearest(mag, b.qs[idx]), grid.nearest(mag + 4, b.qs[idx + 1])};
            // Sign patterns are restricted to even parity. Find the least
            // expensive sign to flip if the independent optimum is odd.
            if (ksigns_iq2xs[signs & 127] != signs) {
                int flip = 0;
                float cost = std::numeric_limits<float>::infinity();
                for (int j = 0; j < 8; ++j) {
                    const float v = mag[j] * grid.value(codes[j / 4], j & 3);
                    if (v < cost) {
                        cost = v;
                        flip = j;
                    }
                }
                signs ^= uint8_t(1 << flip);
            }
            b.qs[idx] = uint8_t(codes[0]);
            b.qs[idx + 1] = uint8_t(codes[1]);
            packed |= uint32_t(signs & 127) << (7 * p);
        }
        std::memcpy(b.qs + 64 + 4 * g, &packed, 4);
    }
}

// IQ4_NL's codebook is monotone with integer values. A lookup at half-unit
// resolution chooses the closest code exactly (up to equivalent midpoint ties).
int iq4_code(float x) {
    static const auto table = [] {
        std::array<uint8_t, 481> a{};
        int code = 0;
        for (int j = 0; j < int(a.size()); ++j) {
            const int doubled = j - 254;
            if (code < 15 && doubled >= kvalues_iq4nl[code] + kvalues_iq4nl[code + 1]) ++code;
            a[j] = uint8_t(code);
        }
        return a;
    }();
    const int idx = int(std::clamp(2.f * x + 254.f, 0.f, 480.f));
    return table[idx];
}

void recode_iq4(uint8_t* qs, const float* x, float scale) {
    const float inv = scale != 0.f ? 1.f / scale : 0.f;
    for (int p = 0; p < 16; ++p)
        qs[p] = uint8_t(iq4_code(x[p] * inv) | (iq4_code(x[p + 16] * inv) << 4));
}

void recode_iq4_xs(block_iq4_xs& b, const float* base, const float* x, float old_d) {
    const float d = ggml_fp16_to_fp32(b.d);
    for (int g = 0; g < 8; ++g) {
        const int old = ((b.scales_l[g / 2] >> (4 * (g & 1))) & 15) | ((b.scales_h >> (2 * g) & 3) << 4);
        const float ideal = ideal_multiplier(base + g * 32, x + g * 32, 32, old - 32, old_d, d);
        const int sc = round_clamp(ideal + 32, 0, 63);
        set_nibble(b.scales_l[g / 2], g, sc & 15);
        b.scales_h = uint16_t((b.scales_h & ~(3 << (2 * g))) | ((sc >> 4) << (2 * g)));
        const float scale = d * (sc - 32);
        if (!keep_codes(base + g * 32, x + g * 32, 32, old_d * (old - 32), scale, 5.f))
            recode_iq4(b.qs + 16 * g, x + 32 * g, scale);
    }
}

void recode_q2_0(block_q2_0& b, const float* x) {
    const float d = ggml_fp16_to_fp32(b.d);
    const float inv = d != 0.f ? 1.f / d : 0.f;
    for (int i = 0; i < 16; ++i) {
        uint8_t codes = 0;
        for (int j = 0; j < 4; ++j)
            codes |= uint8_t(round_clamp(x[4 * i + j] * inv, -1, 2) + 1) << (2 * j);
        b.qs[i] = codes;
    }
}

// The global fp16 scale can adapt to even the smallest update while leaving
// all other bits untouched. Only types whose decoded values are linear in
// the fp16 scale field enter this path.
int fitted_scale_offset(ggml_type type) {
    switch (type) {
    case GGML_TYPE_Q2_0: case GGML_TYPE_Q5_0: case GGML_TYPE_Q8_0:
    case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
        return 0;
    case GGML_TYPE_Q3_K: return offsetof(block_q3_K, d);
    case GGML_TYPE_Q6_K: return offsetof(block_q6_K, d);
    default:
        return -1;
    }
}

// Estimate a scale for an all-zero original block, where least squares on its
// old codewords cannot recover a scale from the decoded vector.
float seed_scale(ggml_type type, float max_abs) {
    switch (type) {
    case GGML_TYPE_IQ2_S: return max_abs / 40;
    case GGML_TYPE_IQ3_XXS: return max_abs / 80;
    case GGML_TYPE_IQ3_S: return max_abs / 40;
    case GGML_TYPE_IQ4_XS: return max_abs / 1600;
    case GGML_TYPE_IQ4_NL: case GGML_TYPE_Q8_0: return max_abs / 127;
    case GGML_TYPE_Q5_0: return max_abs / 16;
    default: return max_abs;
    }
}

// Candidate modifications are copied to an aligned local block before
// casting, so the source itself never needs stronger native alignment.
void recode(ggml_type type, Bytes& b, const float* base, const float* x, float old_d) {
    switch (type) {
    case GGML_TYPE_IQ2_S:
        recode_iq2_s(*reinterpret_cast<block_iq2_s*>(b.data()), base, x, old_d); break;
    case GGML_TYPE_IQ3_S:
        recode_iq3_s(*reinterpret_cast<block_iq3_s*>(b.data()), base, x, old_d); break;
    case GGML_TYPE_IQ3_XXS:
        recode_iq3_xxs(*reinterpret_cast<block_iq3_xxs*>(b.data()), base, x, old_d); break;
    case GGML_TYPE_IQ4_XS:
        recode_iq4_xs(*reinterpret_cast<block_iq4_xs*>(b.data()), base, x, old_d); break;
    case GGML_TYPE_IQ4_NL: {
        auto& q = *reinterpret_cast<block_iq4_nl*>(b.data());
        const float scale = ggml_fp16_to_fp32(q.d);
        if (!keep_codes(base, x, 32, old_d, scale, 5.f)) recode_iq4(q.qs, x, scale);
        break;
    }
    case GGML_TYPE_Q2_0: {
        auto& q = *reinterpret_cast<block_q2_0*>(b.data());
        if (!keep_codes(base, x, 64, old_d, ggml_fp16_to_fp32(q.d), 0.5f)) recode_q2_0(q, x);
        break;
    }
    default: break;
    }
}

bool has_native_recoder(ggml_type type) {
    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S ||
           type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q2_0;
}

float error(const float* base, const float* delta, const float* actual, int n) {
    float sum = 0;
    for (int j = 0; j < n; ++j) {
        const float r = delta[j] - (actual[j] - base[j]);
        sum += r * r;
    }
    return sum;
}

} // namespace

bool quant_lora_supported(uint32_t type) {
    const auto t = static_cast<ggml_type>(type);
    const auto* traits = basalt_ggml_get_type_traits(t);
    return traits && traits->to_float && (traits->from_float_ref || has_native_recoder(t));
}

void merge_quant_lora_row(uint32_t type, void* row, size_t cols, const float* delta, QuantLoraStats* stats) {
    const auto t = static_cast<ggml_type>(type);
    const auto* traits = basalt_ggml_get_type_traits(t);
    assert(quant_lora_supported(type));
    const int n = int(traits->blck_size);
    const size_t bytes = traits->type_size;
    assert(n <= QK_K && bytes <= max_block && cols % n == 0);
    auto* dst = static_cast<uint8_t*>(row);
    alignas(32) Bytes quant, fitted;
    Values base, target, actual, best_values;
    const bool native = has_native_recoder(t);
    const int scale_offset = fitted_scale_offset(t);
    for (size_t col = 0; col < cols; col += n, dst += bytes, delta += n) {
        float requested = 0;
        bool nonzero = false;
        for (int j = 0; j < n; ++j) {
            requested += delta[j] * delta[j];
            nonzero |= delta[j] != 0.f;
        }
        if (!nonzero) continue;
        traits->to_float(dst, base.data(), n);
        float dot = 0, norm = 0, max_abs = 0;
        for (int j = 0; j < n; ++j) {
            target[j] = base[j] + delta[j];
            dot += base[j] * delta[j];
            norm += base[j] * base[j];
            max_abs = std::max(max_abs, std::abs(target[j]));
        }
        float best = requested;
        bool changed = false;
        auto select = [&](const Bytes& candidate) {
            traits->to_float(candidate.data(), actual.data(), n);
            const float err = error(base.data(), delta, actual.data(), n);
            if (err < best) {
                best = err;
                changed = true;
                std::memcpy(dst, candidate.data(), bytes);
                std::copy_n(actual.data(), n, best_values.data());
            }
        };
        if (scale_offset >= 0) {
            std::memcpy(fitted.data(), dst, bytes);
            ggml_fp16_t scale;
            std::memcpy(&scale, fitted.data() + scale_offset, sizeof(scale));
            const float old_d = ggml_fp16_to_fp32(scale);
            const float desired = norm ? old_d * (1.f + dot / norm) : seed_scale(t, max_abs);
            const ggml_fp16_t updated = ggml_fp32_to_fp16(desired);
            if (scale != updated && std::isfinite(ggml_fp16_to_fp32(updated))) {
                std::memcpy(fitted.data() + scale_offset, &updated, sizeof(updated));
                select(fitted);
            }
            if (native) {
                // Search from the fitted original codewords. Retain the
                // fitted candidate if modifying local codes makes it worse.
                std::memcpy(quant.data(), fitted.data(), bytes);
                recode(t, quant, base.data(), target.data(), old_d);
                if (std::memcmp(quant.data(), fitted.data(), bytes) != 0) select(quant);
            }
        }
        // Q2_0's historical reference encoder chooses d=max_abs, which can
        // cause appreciable drift. Compare against the fitted-code candidate.
        if (traits->from_float_ref && (!native || (t == GGML_TYPE_Q2_0 && requested > norm * 0.04f))) {
            traits->from_float_ref(target.data(), quant.data(), n);
            select(quant);
        }
        if (stats) {
            stats->requested_sq += requested;
            stats->residual_sq += best;
            if (changed) {
                float applied = 0;
                for (int j = 0; j < n; ++j) {
                    const float v = best_values[j] - base[j];
                    applied += v * v;
                }
                stats->applied_sq += applied;
            }
        }
    }
}

} // namespace basalt::qfn_lora
