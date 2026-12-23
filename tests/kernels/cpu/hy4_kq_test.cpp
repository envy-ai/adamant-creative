// Q3_K/Q4_K expert rows at the model geometry; --bench prints per-call timing.
#include "basalt/ggml/ggml.h"
#include "basalt/core/diag.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace {
constexpr int N = 1536, T = 9;
constexpr float limit = 7.f, sentinel = -99999.f;

// Q8_K blocks contain a float scale followed by 256 signed quants and 16 sums.
void dequant_act(const uint8_t* p, float* out) {
    const size_t bs = ggml_type_size(GGML_TYPE_Q8_K);
    for (int b = 0; b < N / 256; ++b) {
        float d; std::memcpy(&d, p + b * bs, sizeof d);
        for (int i = 0; i < 256; ++i) {
            int8_t q; std::memcpy(&q, p + b * bs + 4 + i, 1);
            out[b * 256 + i] = d * q;
        }
    }
}
float swiglu(float g, float u) {
    g = std::min(g, limit); u = std::max(-limit, std::min(u, limit));
    return (g / (1.f + std::exp(-g))) * u;
}
int check(int type, bool bench) {
    cpu::NativeFmt f; std::string err;
    if (!cpu::native_fmt(type, GGML_TYPE_Q4_K, N, N, f, err, limit)) {
        std::printf("native_fmt: %s\n", err.c_str()); return 1;
    }
    std::mt19937 rng(1234 + type);
    std::normal_distribution<float> dist(0.f, 0.25f);
    std::vector<uint8_t> blob(f.bytes);
    std::vector<float> row(N);
    auto quant = [&](int ty, size_t off, size_t rb) {
        const auto* tr = ggml_get_type_traits((ggml_type) ty);
        for (int r = 0; r < N; ++r) {
            for (float& x : row) x = dist(rng);
            tr->from_float_ref(row.data(), blob.data() + off + r * rb, N);
        }
    };
    quant(type, 0, f.gu_row); quant(type, f.up_off, f.gu_row);
    quant(GGML_TYPE_Q4_K, f.down_off, f.d_row);
    std::vector<std::vector<uint8_t>> act(T, std::vector<uint8_t>(cpu::kNativeActBytes));
    std::vector<std::vector<float>> af(T, std::vector<float>(N));
    const void* ap[T];
    for (int t = 0; t < T; ++t) {
        for (float& x : row) x = dist(rng) * 4.f;
        cpu::native_quant_act(f, row.data(), act[t].data()); ap[t] = act[t].data();
        dequant_act(act[t].data(), af[t].data());
    }
    const auto* tc = ggml_get_type_traits_cpu_avx2((ggml_type) type);
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    std::vector<std::vector<float>> gate(T, std::vector<float>(N)), up = gate, ref = gate, got = gate;
    float* out[T];
    double max_abs = 0, max_rel = 0;
    for (int t = 0; t < T; ++t) out[t] = got[t].data();
    for (int r = 0; r < N; ++r) {
        tr->to_float(blob.data() + r * f.gu_row, row.data(), N);
        for (int t = 0; t < T; ++t) {
            tc->vec_dot(N, &gate[t][r], 0, blob.data() + r * f.gu_row, 0, ap[t], 0, 1);
            tc->vec_dot(N, &up[t][r], 0, blob.data() + f.up_off + r * f.gu_row, 0, ap[t], 0, 1);
            double d = 0; for (int i = 0; i < N; ++i) d += (double) row[i] * af[t][i];
            const double e = std::abs(d - gate[t][r]);
            max_abs = std::max(max_abs, e); max_rel = std::max(max_rel, e / std::max(1e-4, std::abs(d)));
            ref[t][r] = swiglu(gate[t][r], up[t][r]);
        }
    }
    int bad = 0;
    for (int nt : {1, 2, 3, 4, 8, 9}) {
        for (auto& v : got) std::fill(v.begin(), v.end(), sentinel);
        cpu::kq256_rows(type, blob.data(), f.gu_row, N, ap, nt, out, 17, N - 11);
        for (int t = 0; t < nt; ++t) for (int r = 0; r < N; ++r)
            if (r < 17 || r >= N - 11) bad += got[t][r] != sentinel;
            else bad += std::memcmp(&got[t][r], &gate[t][r], sizeof(float)) != 0;
        for (auto& v : got) std::fill(v.begin(), v.end(), sentinel);
        cpu::kq256_gu_rows(type, blob.data(), f.gu_row, f.up_off, N, ap, nt, out, 17, N - 11, limit);
        for (int t = 0; t < nt; ++t) for (int r = 0; r < N; ++r)
            if (r < 17 || r >= N - 11) bad += got[t][r] != sentinel;
            else bad += std::memcmp(&got[t][r], &ref[t][r], sizeof(float)) != 0;
    }
    // Exercise the native dispatch and its dot-only entry point too.
    for (int nt : {1, 2, 3, 4, 8, 9}) {
        std::vector<std::vector<float>> dg(T, std::vector<float>(N)), du = dg;
        float *dgp[T], *dup[T];
        for (int t = 0; t < T; ++t) { dgp[t] = dg[t].data(); dup[t] = du[t].data(); }
        cpu::native_gu_dot_rows(f, blob.data(), ap, nt, dgp, dup, 17, N - 11);
        cpu::native_gu_rows(f, blob.data(), ap, nt, out, 17, N - 11);
        for (int t = 0; t < nt; ++t) for (int r = 17; r < N - 11; ++r) {
            bad += std::abs(dg[t][r] - gate[t][r]) > 0.0001f;
            bad += std::abs(du[t][r] - up[t][r]) > 0.0001f;
            bad += std::abs(got[t][r] - ref[t][r]) > 0.001f;
        }
    }
    // Quantize the reference intermediate and compare composed down rows with ggml.
    std::vector<std::vector<uint8_t>> hq(T, std::vector<uint8_t>(cpu::kNativeHBytes));
    const void* hp[T];
    const auto* down = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q4_K);
    for (int t = 0; t < T; ++t) { cpu::native_quant_h(f, ref[t].data(), hq[t].data()); hp[t] = hq[t].data(); }
    for (int nt : {1, 2, 3, 4, 8, 9}) {
        for (auto& v : got) std::fill(v.begin(), v.end(), sentinel);
        cpu::kq256_rows(GGML_TYPE_Q4_K, blob.data() + f.down_off, f.d_row, N, hp, nt, out, 19, N - 13);
        for (int t = 0; t < nt; ++t) for (int r = 0; r < N; ++r) {
            if (r < 19 || r >= N - 13) { bad += got[t][r] != sentinel; continue; }
            float v; down->vec_dot(N, &v, 0, blob.data() + f.down_off + r * f.d_row, 0, hp[t], 0, 1);
            bad += std::memcmp(&got[t][r], &v, sizeof v) != 0;
        }
    }
    double down_abs = 0, down_rel = 0;
    std::vector<float> hf(N);
    const auto* dt = ggml_get_type_traits(GGML_TYPE_Q4_K);
    for (int t = 0; t < T; ++t) {
        dequant_act(hq[t].data(), hf.data());
        for (int r = 0; r < N; ++r) {
            dt->to_float(blob.data() + f.down_off + r * f.d_row, row.data(), N);
            double d = 0; for (int i = 0; i < N; ++i) d += (double) row[i] * hf[i];
            float v; down->vec_dot(N, &v, 0, blob.data() + f.down_off + r * f.d_row, 0, hp[t], 0, 1);
            const double e = std::abs(d - v);
            down_abs = std::max(down_abs, e); down_rel = std::max(down_rel, e / std::max(1e-4, std::abs(d)));
        }
    }
    std::printf("Q4_K down vs double: max abs %.8g max rel %.8g\n", down_abs, down_rel);
    if (down_abs > 0.001) ++bad;
    for (int nt : {1, 2, 3, 4, 8, 9}) {
        cpu::native_down_rows(f, blob.data(), hp, nt, out, 19, N - 13);
        for (int t = 0; t < nt; ++t) for (int r = 19; r < N - 13; ++r) {
            float v; down->vec_dot(N, &v, 0, blob.data() + f.down_off + r * f.d_row, 0, hp[t], 0, 1);
            bad += std::abs(got[t][r] - v) > 0.0001f;
        }
    }
    std::printf("%s dot vs double: max abs %.8g max rel %.8g; bit mismatches %d\n", ggml_type_name((ggml_type) type), max_abs, max_rel, bad);
    if (max_abs > 0.001) ++bad;
    if (bench) {
        constexpr int reps = 20, nt = 4;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) cpu::kq256_gu_rows(type, blob.data(), f.gu_row, f.up_off, N, ap, nt, out, 0, N, limit);
        auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) cpu::kq256_rows(GGML_TYPE_Q4_K, blob.data() + f.down_off, f.d_row, N, hp, nt, out, 0, N);
        auto t2 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) for (int r = 0; r < N; ++r) for (int t = 0; t < nt; ++t) {
            float g, u;
            tc->vec_dot(N, &g, 0, blob.data() + r * f.gu_row, 0, ap[t], 0, 1);
            tc->vec_dot(N, &u, 0, blob.data() + f.up_off + r * f.gu_row, 0, ap[t], 0, 1);
            out[t][r] = swiglu(g, u);
        }
        auto t3 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) for (int r = 0; r < N; ++r) for (int t = 0; t < nt; ++t)
            down->vec_dot(N, &out[t][r], 0, blob.data() + f.down_off + r * f.d_row, 0, hp[t], 0, 1);
        auto t4 = std::chrono::steady_clock::now();
        double gu = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
        double dn = std::chrono::duration<double, std::micro>(t2 - t1).count() / reps;
        std::printf("%s clamped G/U: %.1f us %.2f GB/s; Q4_K down: %.1f us %.2f GB/s (4 tokens)\n", ggml_type_name((ggml_type) type), gu, 2.0 * f.up_off / gu / 1000, dn, double(f.d_row) * N / dn / 1000);
        std::printf("ggml AVX2 G/U %.1f us; down %.1f us (4 tokens)\n", std::chrono::duration<double, std::micro>(t3 - t2).count() / reps, std::chrono::duration<double, std::micro>(t4 - t3).count() / reps);
    }
    return bad != 0;
}
}
int main(int argc, char** argv) {
    if (!cpu::cpu_avx2_ok()) { std::printf("AVX2 unavailable\n"); return 77; }
    basalt::core::diagnostics().exp["hy4_cpu"] = 1;
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    return check(GGML_TYPE_Q3_K, bench) + check(GGML_TYPE_Q4_K, bench) ? 1 : 0;
}
