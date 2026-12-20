// src/models/mistral5/kernels/kernels_parity.cpp - GPU parity of the Mistral 5 kernels (basalt/models/mistral5/kernels.hpp)
// against FP64 host references, the row-independence every kernel promises (a row's bits the same whether it runs alone,
// in a window or in a chunk), and one microbench line each for the kernels a prompt chunk spends its time in:
//   1. the wide residual: read_norm, write_streams; the glue: relu2, latent_combine, mtp_concat
//   2. the DeltaProduct: gdp_conv, gdp_scan (one call against row by row, bitwise), gdp_gate_norm
//   3. the sparse MQA: kv_store (FP8, int8) and sdsa_attend over the stored rows; idx_prepare, idx_scores, idx_topk
//   4. the vision glue: v_qkv_rope, v_softmax_bf16, v_unfold2, v_swiglu
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "../prompt_product.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/mxfp4_experts.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The largest |got - ref| / (|ref| + floor) over the values.
double rel_err(const std::vector<float>& got, const std::vector<double>& ref, double floor) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) m = std::max(m, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + floor));
    return m;
}

double sig(double x) { return 1.0 / (1.0 + std::exp(-x)); }

float e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}
float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class F>
double time_us(F&& f, int reps = 20) {
    f();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

// ---- 1. the wide residual and the glue -------------------------------------------------------------------------------
void test_residual() {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = rnd((size_t) R * kStreams * W, -2, 2, 1), lg = rnd(kStreams, -2, 2, 2), w = rnd(W, 0.5f, 1.5f, 3);
    auto up = rnd((size_t) R * W, -1, 1, 4), wl = rnd(kStreams, -1, 1, 5), rl = rnd(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    float* d_out = zeros<float>((size_t) R * W);
    read_norm(d_st, d_lg, d_w, eps, R, W, d_out, nullptr);
    std::vector<double> ref((size_t) R * W);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < W; ++i) {
            double v = 0;
            for (int s = 0; s < kStreams; ++s) v += sig(lg[s]) * st[((size_t) r * kStreams + s) * W + i];
            ref[(size_t) r * W + i] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / W + eps);
        for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * w[i];
    }
    expect(rel_err(host(d_out, ref.size()), ref, 1e-2) < 1e-4, "read_norm");
    write_streams(d_st, d_up, d_wl, d_rl, mf, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * up[(size_t) r * W + i];
            }
    expect(rel_err(host(d_st, rs.size()), rs, 1e-2) < 1e-5, "write_streams");

    // The GGUF carries the actual read/write coefficients and a full stream-mixing matrix.
    auto mix = rnd(kStreams * kStreams, -1, 1, 61);
    float* d_mix = dev(mix);
    cudaMemcpy(d_st, st.data(), st.size() * sizeof(float), cudaMemcpyHostToDevice);
    read_norm(d_st, d_lg, d_w, eps, R, W, d_out, nullptr, true);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < W; ++i) {
            double v = 0;
            for (int s = 0; s < kStreams; ++s) v += (double) lg[s] * st[((size_t) r * kStreams + s) * W + i];
            ref[(size_t) r * W + i] = v;
            ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / W + eps);
        for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * w[i];
    }
    expect(rel_err(host(d_out, ref.size()), ref, 1e-2) < 1e-4, "GGUF read_norm");
    write_streams(d_st, d_up, d_wl, d_mix, mf, R, W, nullptr, true);
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                double v = (double) wl[s] * up[(size_t) r * W + i];
                for (int j = 0; j < kStreams; ++j)
                    v += (double) mix[s * kStreams + j] * st[((size_t) r * kStreams + j) * W + i];
                rs[((size_t) r * kStreams + s) * W + i] = v;
            }
    expect(rel_err(host(d_st, rs.size()), rs, 1e-2) < 1e-4, "GGUF write_streams");
    std::printf("bench GGUF residual read %dx%d: %.2f us (power limit: supply at run)\n", R, W,
                time_us([&] { read_norm(d_st, d_lg, d_w, eps, R, W, d_out, nullptr, true); }));
    std::printf("bench GGUF residual write %dx%d: %.2f us (power limit: supply at run)\n", R, W,
                time_us([&] { write_streams(d_st, d_up, d_wl, d_mix, mf, R, W, nullptr, true); }));
    cudaFree(d_mix);

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    relu2(d_x, d_y, (int64_t) x.size(), 16.f, nullptr);
    std::vector<double> r2(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        r2[i] = v * v;
    }
    expect(rel_err(host(d_y, r2.size()), r2, 1e-3) < 1e-5, "relu2");

    // latent_combine over k = 10 slots of 768
    const int K = 10, L = 768;
    auto e = rnd((size_t) R * K * L, -1, 1, 8), wr = rnd((size_t) R * K, 0, 1, 9), nm = rnd(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm), *d_lc = zeros<float>((size_t) R * L);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    expect(rel_err(host(d_lc, lc.size()), lc, 1e-2) < 1e-4, "latent_combine");

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_e, (void*) d_wr, (void*) d_nm, (void*) d_lc, (void*) d_he,
                    (void*) d_hh, (void*) d_cat})
        cudaFree(p);
}

// ---- 2. the DeltaProduct --------------------------------------------------------------------------------------------
void test_gdp() {
    GdpShape s;
    s.heads = 4;   // the release's 24 heads are 24 of these; fewer keep the host reference short
    const int R = 37, C = s.conv_cols(), H = s.heads, N = s.n, ABW = H * (1 + N);
    const int64_t ld = C + 64;
    auto proj = rnd((size_t) R * ld, -1, 1, 21), w = rnd((size_t) C * s.conv, -0.5f, 0.5f, 22);
    auto st0 = rnd((size_t) (s.conv - 1) * C, -1, 1, 23);
    auto ab = rnd((size_t) R * ABW, -2, 2, 24), alog = rnd(H, -1, 1, 25), dtb = rnd(H, -1, 1, 26);
    auto S0 = rnd((size_t) H * kGdpV * kGdpK, -0.2f, 0.2f, 27);
    float *d_proj = dev(proj), *d_w = dev(w), *d_st0 = dev(st0), *d_ab = dev(ab), *d_al = dev(alog), *d_dt = dev(dtb);
    float* d_conv = zeros<float>((size_t) R * C);
    gdp_conv(d_proj, ld, d_w, d_st0, R, s, d_conv, nullptr);
    const auto conv = host(d_conv, (size_t) R * C);
    std::vector<double> cref((size_t) R * C);
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < s.conv; ++j) {
                const int t = r - (s.conv - 1) + j;
                a += (double) w[(size_t) c * s.conv + j] * (t >= 0 ? proj[(size_t) t * ld + c] : st0[(size_t) (s.conv - 1 + t) * C + c]);
            }
            cref[(size_t) r * C + c] = a * sig(a);
        }
    expect(rel_err(conv, cref, 1e-2) < 1e-5, "gdp_conv");

    // the scan: FP64 reference from the GPU's conv rows
    std::vector<double> S(S0.begin(), S0.end()), oref((size_t) R * H * kGdpV);
    const int qc = H * kGdpK, kc = H * N * kGdpK;
    for (int r = 0; r < R; ++r) {
        const float* cr = conv.data() + (size_t) r * C;
        for (int h = 0; h < H; ++h) {
            const double sp = std::log1p(std::exp((double) ab[(size_t) r * ABW + h] + dtb[h]));
            const double decay = std::exp(-std::exp((double) alog[h]) * sp);
            double* Sh = S.data() + (size_t) h * kGdpV * kGdpK;
            for (int i = 0; i < kGdpV * kGdpK; ++i) Sh[i] *= decay;
            for (int j = 0; j < N; ++j) {
                const float* kr = cr + qc + ((size_t) h * N + j) * kGdpK;
                double kk = 0;
                for (int i = 0; i < kGdpK; ++i) kk += (double) kr[i] * kr[i];
                const double kinv = 1.0 / std::sqrt(kk + 1e-6);
                const double beta = sig(ab[(size_t) r * ABW + H + h * N + j]);
                for (int v = 0; v < kGdpV; ++v) {
                    double sk = 0;
                    for (int i = 0; i < kGdpK; ++i) sk += Sh[v * kGdpK + i] * kr[i] * kinv;
                    const double d = beta * (cr[qc + kc + ((size_t) h * N + j) * kGdpV + v] - sk);
                    for (int i = 0; i < kGdpK; ++i) Sh[v * kGdpK + i] += d * kr[i] * kinv;
                }
            }
            const float* qr = cr + (size_t) h * kGdpK;
            double qq = 0;
            for (int i = 0; i < kGdpK; ++i) qq += (double) qr[i] * qr[i];
            const double qinv = 1.0 / std::sqrt(qq + 1e-6);
            for (int v = 0; v < kGdpV; ++v) {
                double o = 0;
                for (int i = 0; i < kGdpK; ++i) o += Sh[v * kGdpK + i] * qr[i] * qinv;
                oref[((size_t) r * H + h) * kGdpV + v] = o / std::sqrt((double) kGdpK);
            }
        }
    }
    float* d_S = dev(S0);
    float* d_out = zeros<float>((size_t) R * H * kGdpV);
    gdp_scan(d_conv, d_ab, ABW, d_al, d_dt, d_S, d_S, R, s, d_out, nullptr);
    const auto out = host(d_out, oref.size());
    expect(rel_err(out, oref, 1e-2) < 1e-3, "gdp_scan output");
    expect(rel_err(host(d_S, S.size()), S, 1e-2) < 1e-3, "gdp_scan state");
    // row by row from the same state: the same bits
    float* d_S1 = dev(S0);
    float* d_o1 = zeros<float>(oref.size());
    for (int r = 0; r < R; ++r)
        gdp_scan(d_conv + (size_t) r * C, d_ab + (size_t) r * ABW, ABW, d_al, d_dt, d_S1, d_S1, 1, s,
                 d_o1 + (size_t) r * H * kGdpV, nullptr);
    expect(host(d_o1, oref.size()) == out, "gdp_scan row by row is bitwise the call");
    expect(host(d_S1, S.size()) == host(d_S, S.size()), "gdp_scan state row by row is bitwise the call");

    // The same recurrence with the GGUF's signed A and step-major K/V/beta, compared with the host oracle above.
    auto step_conv = conv, step_ab = ab, signed_a = alog;
    for (float& a : signed_a) a = -std::exp(a);
    for (int r = 0; r < R; ++r) {
        const size_t base = (size_t) r * C, ab_base = (size_t) r * ABW;
        for (int h = 0; h < H; ++h)
            for (int j = 0; j < N; ++j) {
                const int src = h * N + j, dst = j * H + h;
                std::copy_n(conv.data() + base + qc + src * kGdpK, kGdpK,
                            step_conv.data() + base + qc + dst * kGdpK);
                std::copy_n(conv.data() + base + qc + kc + src * kGdpV, kGdpV,
                            step_conv.data() + base + qc + kc + dst * kGdpV);
                step_ab[ab_base + H + dst] = ab[ab_base + H + src];
            }
    }
    auto* d_step_conv = dev(step_conv);
    auto* d_step_ab = dev(step_ab);
    auto* d_signed_a = dev(signed_a);
    cudaMemcpy(d_S1, S0.data(), S0.size() * sizeof(float), cudaMemcpyHostToDevice);
    s.step_major = true;
    gdp_scan(d_step_conv, d_step_ab, ABW, d_signed_a, d_dt, d_S1, d_S1, R, s, d_o1, nullptr);
    expect(rel_err(host(d_o1, oref.size()), oref, 1e-2) < 1e-3, "GGUF gdp_scan output");
    expect(rel_err(host(d_S1, S.size()), S, 1e-2) < 1e-3, "GGUF gdp_scan state");
    s.step_major = false;
    cudaFree(d_step_conv);
    cudaFree(d_step_ab);
    cudaFree(d_signed_a);

    // the gated group norm
    auto gate = rnd((size_t) R * ld, -2, 2, 28), gw = rnd((size_t) H * kGdpV, 0.5f, 1.5f, 29);
    float *d_g = dev(gate), *d_gw = dev(gw), *d_y = zeros<float>(oref.size());
    gdp_gate_norm(d_out, d_g, ld, d_gw, 1e-5f, R, s, d_y, nullptr);
    std::vector<double> yref(oref.size());
    for (int r = 0; r < R; ++r)
        for (int h = 0; h < H; ++h) {
            double t[kGdpV], ss = 0;
            for (int v = 0; v < kGdpV; ++v) {
                const double g = gate[(size_t) r * ld + h * kGdpV + v];
                t[v] = out[((size_t) r * H + h) * kGdpV + v] * g * sig(g);
                ss += t[v] * t[v];
            }
            for (int v = 0; v < kGdpV; ++v) yref[((size_t) r * H + h) * kGdpV + v] = t[v] / std::sqrt(ss / kGdpV + 1e-5) * gw[h * kGdpV + v];
        }
    expect(rel_err(host(d_y, yref.size()), yref, 1e-2) < 1e-4, "gdp_gate_norm");

    // microbench: a 2,048-row chunk of the release's 24 heads
    GdpShape full;
    const int RB = 2048, CB = full.conv_cols(), AB = full.heads * (1 + full.n);
    float *b_conv = dev(rnd((size_t) RB * CB, -1, 1, 30)), *b_ab = dev(rnd((size_t) RB * AB, -2, 2, 31));
    float *b_al = dev(rnd(full.heads, -1, 1, 32)), *b_dt = dev(rnd(full.heads, -1, 1, 33));
    float *b_S = zeros<float>((size_t) full.heads * kGdpV * kGdpK), *b_o = zeros<float>((size_t) RB * full.heads * kGdpV);
    std::printf("bench gdp_scan 2048 rows x 24 heads: %.0f us\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_al, b_dt, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    full.step_major = true;
    auto signed_full = rnd(full.heads, -2, -0.1f, 34);
    cudaMemcpy(b_al, signed_full.data(), signed_full.size() * sizeof(float), cudaMemcpyHostToDevice);
    std::printf("bench GGUF gdp_scan 2048 rows x 24 heads: %.0f us (power limit: supply at run)\n",
                time_us([&] { gdp_scan(b_conv, b_ab, AB, b_al, b_dt, b_S, b_S, RB, full, b_o, nullptr); }, 5));
    for (void* p : {(void*) d_proj, (void*) d_w, (void*) d_st0, (void*) d_ab, (void*) d_al, (void*) d_dt, (void*) d_conv,
                    (void*) d_S, (void*) d_out, (void*) d_S1, (void*) d_o1, (void*) d_g, (void*) d_gw, (void*) d_y,
                    (void*) b_conv, (void*) b_ab, (void*) b_al, (void*) b_dt, (void*) b_S, (void*) b_o})
        cudaFree(p);
}

// ---- 3. the sparse MQA ------------------------------------------------------------------------------------------------
// The value of element i of part (0 key, 1 value) of a host copy of a cache row.
double kv_host(const uint8_t* row, int part, int i, KvFmt f) {
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? e4m3(c) : (float) (int8_t) c) * (double) s;
}

void test_sdsa(KvFmt fmt) {
    const char* tag = fmt == KvFmt::Fp8 ? "fp8" : "int8";
    const int P = 300, heads = 16, D = kSdsaHeadDim, topk = 64, R = 6;
    const int64_t ld = 2 * D + 32;
    auto kv = rnd((size_t) P * ld, -3, 3, 41);
    std::vector<int32_t> pos(P);
    std::iota(pos.begin(), pos.end(), 0);
    SdsaCache c;
    c.fmt = fmt;
    c.kv = zeros<uint8_t>((size_t) P * kv_row_bytes(fmt));
    c.idx = zeros<uint8_t>((size_t) P * kIdxRowBytes);
    float* d_kv = dev(kv);
    int32_t* d_pos = dev(pos);
    kv_store(d_kv, d_kv + D, ld, d_pos, P, c, nullptr);
    const auto rows = host(c.kv, (size_t) P * kv_row_bytes(fmt));
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part)
            for (int i = 0; i < D; ++i) {
                const double ref = kv[(size_t) p * ld + part * D + i];
                qerr = std::max(qerr, std::fabs(kv_host(rows.data() + (size_t) p * kv_row_bytes(fmt), part, i, fmt) - ref));
            }
    std::printf("kv_store %s: max |stored - value| %.4f\n", tag, qerr);
    expect(qerr < (fmt == KvFmt::Fp8 ? 0.26 : 0.013), "kv_store rounding");

    // rows at the last positions, a selection of every other key for the rows past top_k
    std::vector<int32_t> qpos = {3, 63, 64, 150, 298, 299};
    auto q = rnd((size_t) R * heads * D, -1, 1, 42);
    std::vector<int32_t> sel((size_t) R * topk, 0);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < topk; ++j) sel[(size_t) r * topk + j] = std::min(j * 2, qpos[r]);
    float* d_q = dev(q);
    int32_t *d_qp = dev(qpos), *d_sel = dev(sel);
    const float scale = 1.0f / 16.0f;
    void* scr = zeros<uint8_t>(attn_scratch_bytes(R, heads, P));
    float* d_o = zeros<float>((size_t) R * heads * D);
    sdsa_attend(d_q, (int64_t) heads * D, d_qp, d_sel, R, heads, topk, scale, c, P, scr, d_o, nullptr);
    const auto o = host(d_o, (size_t) R * heads * D);
    std::vector<double> oref(o.size());
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += q[((size_t) r * heads + h) * D + i] * kv_host(row, 0, i, fmt);
                sc[j] = d * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt);
                oref[((size_t) r * heads + h) * D + i] = a / sum;
            }
        }
    }
    expect(rel_err(o, oref, 1e-1) < 1e-4, fmt == KvFmt::Fp8 ? "sdsa_attend fp8" : "sdsa_attend int8");
    // each row alone: the same bits
    bool same = true;
    for (int r = 0; r < R; ++r) {
        sdsa_attend(d_q + (size_t) r * heads * D, (int64_t) heads * D, d_qp + r, d_sel + (size_t) r * topk, 1, heads, topk,
                    scale, c, P, scr, d_o, nullptr);
        const auto one = host(d_o, (size_t) heads * D);
        same = same && std::equal(one.begin(), one.end(), o.begin() + (size_t) r * heads * D);
    }
    expect(same, "sdsa_attend row alone is bitwise the window");

    // the indexer: keys and queries prepared, scores against FP64 over the stored codes, the top-k of those scores
    if (fmt == KvFmt::Fp8) {
        const int ih = 4, itop = 32;
        auto kw = rnd((size_t) P * (kIdxDim + ih), -2, 2, 43), kn = rnd(kIdxDim, 0.5f, 1.5f, 44), kb = rnd(kIdxDim, -0.1f, 0.1f, 45);
        auto iq = rnd((size_t) P * ih * kIdxDim, -2, 2, 46);
        float *d_kw = dev(kw), *d_kn = dev(kn), *d_kb = dev(kb), *d_iq = dev(iq);
        float *d_qf = zeros<float>((size_t) P * ih * kIdxDim), *d_qw = zeros<float>((size_t) P * ih);
        idx_prepare(d_iq, d_kw, kIdxDim + ih, d_kn, d_kb, 1e-6f, d_pos, P, ih, 0.125f, c, d_qf, d_qw, nullptr);
        const auto irow = host(c.idx, (size_t) P * kIdxRowBytes);
        const auto qf = host(d_qf, (size_t) P * ih * kIdxDim), qw = host(d_qw, (size_t) P * ih);
        const int64_t lds = P;
        float* d_sc = zeros<float>((size_t) P * lds);
        idx_scores(d_qf, d_qw, d_pos, P, ih, itop, c, P, d_sc, lds, nullptr);
        const auto sc = host(d_sc, (size_t) P * lds);
        std::vector<double> sref, sgot;
        for (int r = itop; r < P; r += 17)
            for (int k = 0; k <= r; ++k) {
                const uint8_t* row = irow.data() + (size_t) k * kIdxRowBytes;
                float ks;
                std::memcpy(&ks, row + kIdxDim, 4);
                double s = 0;
                for (int h = 0; h < ih; ++h) {
                    double d = 0;
                    for (int i = 0; i < kIdxDim; ++i) d += (double) qf[((size_t) r * ih + h) * kIdxDim + i] * e4m3(row[i]);
                    s += qw[(size_t) r * ih + h] * std::max(d, 0.0) * ks;
                }
                sref.push_back(s);
                sgot.push_back(sc[(size_t) r * lds + k]);
            }
        expect(rel_err(std::vector<float>(sgot.begin(), sgot.end()), sref, 1e-1) < 1e-4, "idx_scores");
        int32_t* d_isel = zeros<int32_t>((size_t) P * itop);
        idx_topk(d_sc, lds, d_pos, P, itop, P, d_isel, nullptr);
        const auto isel = host(d_isel, (size_t) P * itop);
        bool ok = true;
        for (int r = itop; r < P; ++r) {   // the larger score first, the lower position on a tie, in position order
            std::vector<int> k(r + 1);
            std::iota(k.begin(), k.end(), 0);
            std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return sc[(size_t) r * lds + a] > sc[(size_t) r * lds + b]; });
            k.resize(itop);
            std::sort(k.begin(), k.end());
            ok = ok && std::equal(k.begin(), k.end(), isel.begin() + (size_t) r * itop);
        }
        expect(ok, "idx_topk");
        // microbench: 2,048 rows at the end of 16,384 keys
        const int64_t BK = 16384;
        const int BR = 2048;
        SdsaCache bc;
        bc.kv = zeros<uint8_t>((size_t) BK * kv_row_bytes(KvFmt::Fp8));
        bc.idx = zeros<uint8_t>((size_t) BK * kIdxRowBytes);
        std::vector<int32_t> bp(BR);
        for (int r = 0; r < BR; ++r) bp[r] = (int32_t) (BK - BR + r);
        int32_t* d_bp = dev(bp);
        float *b_qf = dev(rnd((size_t) BR * ih * kIdxDim, -1, 1, 47)), *b_qw = dev(rnd((size_t) BR * ih, 0, 1, 48));
        float* b_sc = zeros<float>((size_t) BR * BK);
        int32_t* b_sel = zeros<int32_t>((size_t) BR * 2048);
        float *b_q = dev(rnd((size_t) BR * heads * D, -1, 1, 49)), *b_o = zeros<float>((size_t) BR * heads * D);
        void* b_scr = zeros<uint8_t>(attn_scratch_bytes(BR, heads, BK));
        std::printf("bench idx_scores 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_scores(b_qf, b_qw, d_bp, BR, ih, 2048, bc, BK, b_sc, BK, nullptr); }, 3));
        std::printf("bench idx_topk 2048 rows x 16384 keys: %.0f us\n",
                    time_us([&] { idx_topk(b_sc, BK, d_bp, BR, 2048, BK, b_sel, nullptr); }, 3));
        std::printf("bench sdsa_attend 2048 rows x 2048 keys x 16 heads: %.0f us\n",
                    time_us([&] { sdsa_attend(b_q, (int64_t) heads * D, d_bp, b_sel, BR, heads, 2048, scale, bc, BK, b_scr, b_o, nullptr); }, 3));
        for (void* p : {(void*) d_kw, (void*) d_kn, (void*) d_kb, (void*) d_iq, (void*) d_qf, (void*) d_qw, (void*) d_sc,
                        (void*) d_isel, (void*) bc.kv, (void*) bc.idx, (void*) d_bp, (void*) b_qf, (void*) b_qw,
                        (void*) b_sc, (void*) b_sel, (void*) b_q, (void*) b_o, b_scr})
            cudaFree(p);
    }
    for (void* p : {(void*) c.kv, (void*) c.idx, (void*) d_kv, (void*) d_pos, (void*) d_q, (void*) d_qp, (void*) d_sel, scr,
                    (void*) d_o})
        cudaFree(p);
}

// ---- 4. the vision glue ---------------------------------------------------------------------------------------------
void test_unfold_f32(int gx, int gy, int w) {
    auto x = rnd((size_t) gx * gy * w, -2, 2, 67);
    std::vector<float> ref(x.size());
    for (int y = 0; y < gy / 2; ++y)
        for (int col = 0; col < gx / 2; ++col)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ref[((size_t) y * (gx / 2) + col) * 4 * w + c * 4 + dy * 2 + dx] =
                            x[((size_t) (2 * y + dy) * gx + 2 * col + dx) * w + c];
    float* d_x = dev(x);
    float* d_out = zeros<float>(x.size());
    auto run = [&] { v_unfold2_f32(d_x, gx, gy, w, d_out, nullptr); };
    run();
    expect(host(d_out, x.size()) == ref, "FP32 unfold2 CPU parity");
    std::vector<uint16_t> b(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &x[i], sizeof(bits));
        b[i] = (uint16_t) (bits >> 16);
        x[i] = bf16(b[i]);
    }
    uint16_t* d_b = dev(b);
    uint16_t* d_bout = zeros<uint16_t>(b.size());
    cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    run();
    v_unfold2(d_b, gx, gy, w, d_bout, nullptr);
    const auto got = host(d_out, x.size());
    const auto old = host(d_bout, b.size());
    bool equal = true;
    for (size_t i = 0; i < got.size(); ++i) equal = equal && got[i] == bf16(old[i]);
    expect(equal, "FP32 unfold2 widened BF16 parity");
    std::printf("bench FP32 unfold2 %dx%d, width %d: %.2f us (power limit: supply at run)\n", gx, gy, w, time_us(run));
    cudaFree(d_x); cudaFree(d_out); cudaFree(d_b); cudaFree(d_bout);
}

void test_vision() {
    const int gx = 6, gy = 4, rows = gx * gy, heads = 2, hd = 64;
    const float theta = 10000.f;
    auto qkv = rnd((size_t) rows * 3 * heads * hd, -2, 2, 61);
    float* d_qkv = dev(qkv);
    uint16_t *d_q = zeros<uint16_t>((size_t) rows * heads * hd), *d_k = zeros<uint16_t>((size_t) rows * heads * hd),
             *d_v = zeros<uint16_t>((size_t) rows * heads * hd);
    v_qkv_rope(d_qkv, rows, gx, heads, hd, theta, d_q, d_k, d_v, nullptr);
    const auto q = host(d_q, (size_t) rows * heads * hd), v = host(d_v, (size_t) rows * heads * hd);
    // pair i of a head: (2i, 2i + 1); the first half of the pairs turn by the row, the second by the column, frequency
    // theta^(-2m / hd) with m = 2i (first half) or 2(i - half) + 1 (second half)
    double qerr = 0, verr = 0;
    const int half = hd / 4;
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < hd / 2; ++i) {
                const int m = i < half ? 2 * i : 2 * (i - half) + 1;
                const double f = std::pow((double) theta, -2.0 * m / hd), a = (i < half ? r / gx : r % gx) * f;
                const double x0 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i], x1 = qkv[(size_t) r * 3 * heads * hd + h * hd + 2 * i + 1];
                const double y0 = x0 * std::cos(a) - x1 * std::sin(a), y1 = x0 * std::sin(a) + x1 * std::cos(a);
                const size_t at = ((size_t) r * heads + h) * hd + 2 * i;
                qerr = std::max({qerr, std::fabs(bf16(q[at]) - y0), std::fabs(bf16(q[at + 1]) - y1)});
                verr = std::max(verr, (double) std::fabs(bf16(v[at]) - qkv[(size_t) r * 3 * heads * hd + 2 * heads * hd + h * hd + 2 * i]));
            }
    expect(qerr < 0.02 && verr < 0.01, "v_qkv_rope");

    auto s = rnd(5 * 77, -8, 8, 62);
    float* d_s = dev(s);
    uint16_t* d_p = zeros<uint16_t>(s.size());
    v_softmax_bf16(d_s, 5, 77, d_p, nullptr);
    const auto p = host(d_p, s.size());
    double perr = 0;
    for (int r = 0; r < 5; ++r) {
        double mx = -1e300, sum = 0;
        for (int i = 0; i < 77; ++i) mx = std::max(mx, (double) s[r * 77 + i]);
        for (int i = 0; i < 77; ++i) sum += std::exp(s[r * 77 + i] - mx);
        for (int i = 0; i < 77; ++i) perr = std::max(perr, std::fabs(bf16(p[r * 77 + i]) - std::exp(s[r * 77 + i] - mx) / sum));
    }
    expect(perr < 4e-3, "v_softmax_bf16");

    // unfold: merged row (y, x) holds, for each channel c, the patches (2y + dy, 2x + dx) at c * 4 + dy * 2 + dx
    const int w = 8;
    std::vector<uint16_t> xin((size_t) rows * w);
    for (size_t i = 0; i < xin.size(); ++i) xin[i] = (uint16_t) i;
    uint16_t* d_x = dev(xin);
    uint16_t* d_u = zeros<uint16_t>(xin.size());
    v_unfold2(d_x, gx, gy, w, d_u, nullptr);
    const auto u = host(d_u, xin.size());
    bool ok = true;
    for (int y = 0; y < gy / 2; ++y)
        for (int x = 0; x < gx / 2; ++x)
            for (int c = 0; c < w; ++c)
                for (int dy = 0; dy < 2; ++dy)
                    for (int dx = 0; dx < 2; ++dx)
                        ok = ok && u[((size_t) y * (gx / 2) + x) * 4 * w + c * 4 + dy * 2 + dx] ==
                                       xin[((size_t) (2 * y + dy) * gx + 2 * x + dx) * w + c];
    expect(ok, "v_unfold2");

    auto gu = rnd(3 * 2 * 40, -4, 4, 63);
    float* d_gu = dev(gu);
    uint16_t* d_h = zeros<uint16_t>(3 * 40);
    v_swiglu(d_gu, 3, 40, d_h, nullptr);
    const auto hh = host(d_h, 3 * 40);
    double herr = 0;
    for (int r = 0; r < 3; ++r)
        for (int i = 0; i < 40; ++i) {
            const double g = gu[r * 80 + i], ref = g * sig(g) * gu[r * 80 + 40 + i];
            herr = std::max(herr, std::fabs(bf16(hh[r * 40 + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
    expect(herr < 8e-3, "v_swiglu");
    for (void* x : {(void*) d_qkv, (void*) d_q, (void*) d_k, (void*) d_v, (void*) d_s, (void*) d_p, (void*) d_x, (void*) d_u,
                    (void*) d_gu, (void*) d_h})
        cudaFree(x);
}

// Both new products are compared with a scalar double-accumulation reference using the actual quantized inputs.
float q8_value(const std::vector<uint8_t>& raw, size_t i) {
    const uint8_t* b = raw.data() + (i / 32) * 36;
    uint16_t scale;
    std::memcpy(&scale, b, 2);
    return basalt::kernels::f32_from_f16(scale) * (int8_t) b[4 + i % 32];
}

// Exact power-of-two scales isolate the row layout and integer products from scale rounding.
void test_prompt_product(int type, int height) {
    namespace mmq = basalt::prefill::mmq;
    namespace k = basalt::kernels;
    constexpr int width = 3072, rows = 187;
    if (!mmq::fits(type, height)) return;
    std::mt19937 rng(127);
    std::vector<float> x(rows * width);
    for (size_t i = 0; i < x.size(); ++i) x[i] = i % 32 ? (int) (rng() % 127) - 63 : 127;
    std::vector<uint8_t> weights(mmq::matrix_bytes(type, height, width));
    std::vector<int8_t> codes((size_t) width * height);
    const uint16_t scale = k::f16_from_f32(1.f / 1024);
    for (size_t i = 0; i < codes.size(); ++i) {
        const int v = (int) (rng() % 64) - 32;
        codes[i] = (int8_t) v;
        if (type == 8) {
            auto* b = weights.data() + i / 32 * 34;
            if (i % 32 == 0) std::memcpy(b, &scale, 2);
            b[2 + i % 32] = (uint8_t) v;
        } else {
            auto* b = weights.data() + i / 256 * 210;
            if (i % 256 == 0) {
                std::fill_n(b + 192, 16, 1);
                std::memcpy(b + 208, &scale, 2);
            }
            const int half = (i / 128) % 2, part = (i / 32) % 4;
            b[half * 64 + i % 64] |= ((v + 32) & 15) << (part / 2 * 4);
            b[128 + half * 32 + i % 32] |= ((v + 32) >> 4) << (part * 2);
        }
    }
    auto* w = dev(weights);
    auto* in = dev(x);
    auto* q = zeros<uint8_t>(mmq::q8_bytes(rows, width));
    auto* y = zeros<float>((size_t) rows * height);
    mmq::Context ctx;
    auto run = [&] { prompt_product(ctx, type, w, width, height, in, rows, q, y, nullptr); };
    run();
    const auto got = host(y, (size_t) rows * height);
    k::quantize_q8_1_rows(in, rows, width, q, nullptr);
    for (int i = 0; i < rows; i += 8)
        k::native_mmvq(type, w, q + (size_t) i * width / 32 * 36, y + i * height, width, height, std::min(8, rows - i), nullptr);
    expect(got == host(y, got.size()), "prompt MMQ and window MMVQ with exact scales");
    for (int r : {0, 16, 127, rows - 1}) {
        for (int h : {0, 33, height - 1}) {
            int sum = 0;
            for (int i = 0; i < width; ++i) sum += codes[h * width + i] * (int) x[r * width + i];
            expect(got[r * height + h] == sum / 1024.f, "prompt MMQ scalar product");
        }
    }
    std::printf("prompt MMQ type %d %dx%d x %d: %.0f us\n", type, width, height, rows, time_us(run, 5));
    cudaFree(w); cudaFree(in); cudaFree(q); cudaFree(y);
}

void test_fp32_projection(int width, int height, int rows) {
    namespace k = basalt::kernels;
    auto w = rnd((size_t) width * height, -1, 1, 101);
    auto x = rnd((size_t) width * rows, -1, 1, 102);
    float *d_w = dev(w), *d_x = dev(x), *d_y = zeros<float>((size_t) rows * height);
    std::vector<double> ref((size_t) rows * height);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < height; ++h)
            for (int i = 0; i < width; ++i)
                ref[(size_t) r * height + h] += (double) w[(size_t) h * width + i] * x[(size_t) r * width + i];
    auto run = [&] { k::f32_gemv_mmvf_cols(d_x, d_w, d_y, width, height, rows, nullptr); };
    run();
    const auto got = host(d_y, ref.size());
    expect(rel_err(got, ref, 1.0) < 2e-4, "FP32 projection CPU parity");
    for (int r = 0; r < rows; ++r)
        k::f32_gemv_mmvf_cols(d_x + (size_t) r * width, d_w, d_y + (size_t) r * height, width, height, 1, nullptr);
    expect(host(d_y, ref.size()) == got, "FP32 projection window identity");
    std::vector<uint16_t> bf(w.size());
    for (size_t i = 0; i < w.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, &w[i], sizeof(bits));
        bf[i] = (uint16_t) (bits >> 16);
        w[i] = bf16(bf[i]);
    }
    auto* d_bf = dev(bf);
    cudaMemcpy(d_w, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice);
    run();
    const auto widened = host(d_y, ref.size());
    cudaMemset(d_y, 0xff, ref.size() * sizeof(float));
    k::bf16_gemv_fp32_mmvf_cols(d_x, d_bf, d_y, width, height, rows, nullptr);
    expect(host(d_y, ref.size()) == widened, "FP32 projection exactly widened BF16 parity");
    for (int r = 0; r < rows; ++r)
        k::bf16_gemv_fp32_mmvf(d_x + (size_t) r * width, d_bf, d_y + (size_t) r * height, width, height, nullptr);
    expect(host(d_y, ref.size()) == widened, "BF16 projection window identity");
    std::printf("bench FP32 projection %dx%d, %d rows: %.2f us (power limit: supply at run)\n",
                height, width, rows, time_us(run));
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_bf);
}

void test_mx8(int width, int height) {
    namespace k = basalt::kernels;
    std::mt19937 rng(41);
    const int rows = 2;
    const size_t rb = (size_t) width / 128 * 132;
    std::vector<uint8_t> w((size_t) height * rb);
    for (size_t at = 0; at < w.size(); at += 132) {
        for (int j = 0; j < 4; ++j) w[at + j] = 119 + rng() % 4;
        for (int j = 4; j < 132; ++j) w[at + j] = (rng() % 112) | ((rng() & 1) << 7);
    }
    const auto x = rnd((size_t) rows * width, -1, 1, 123);
    auto* w_d = dev(w); auto* x_d = dev(x);
    const size_t qb = (size_t) rows * width / 32 * 36;
    auto* q = zeros<uint8_t>(qb); auto* y = zeros<float>((size_t) rows * height);
    k::quantize_q8_1_rows(x_d, rows, width, q, nullptr);
    const auto xq = host(q, qb);
    std::vector<double> ref((size_t) rows * height);
    for (int t = 0; t < rows; ++t) for (int r = 0; r < height; ++r) {
        double sum = 0;
        for (int i = 0; i < width; ++i) {
            const uint8_t* b = w.data() + (size_t) r * rb + (i / 128) * 132;
            sum += std::ldexp((double) e4m3(b[4 + i % 128]), (int) b[(i % 128) / 32] - 127) * q8_value(xq, (size_t) t * width + i);
        }
        ref[(size_t) t * height + r] = sum;
    }
    auto run = [&] { k::native_mxfp8_mmvq(w_d, q, y, width, height, rows, nullptr); };
    run();
    const auto got = host(y, ref.size());
    double abs = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) abs = std::max(abs, std::fabs(got[i] - ref[i]));
    const double us = time_us(run);
    std::printf("MXFP8 %dx%d: max abs %.6g, relative %.6g, %.2f us, %.2f GB/s (power limit: supply at run)\n",
                height, width, abs, rel_err(got, ref, 1.0), us, w.size() / (us * 1000));
    expect(rel_err(got, ref, 1.0) < 2e-4, "MXFP8 CPU parity");
    k::native_mxfp8_mmvq(w_d, q + qb / 2, y, width, height, 1, nullptr);
    const auto single = host(y, height);
    expect(std::equal(single.begin(), single.end(), got.begin() + height), "MXFP8 window position identity");
    cudaFree(w_d); cudaFree(x_d); cudaFree(q); cudaFree(y);
}

void test_mx4(int width, int hidden, int top_k) {
    namespace k = basalt::kernels;
    const size_t up_bytes = (size_t) hidden * (width / 32) * 17;
    const size_t blob_bytes = 2 * up_bytes;
    std::mt19937 rng(43);
    std::vector<uint8_t> blob(blob_bytes);
    for (size_t at = 0; at < blob.size(); at += 17) {
        blob[at] = 119 + rng() % 4;
        for (int j = 1; j < 17; ++j) blob[at + j] = rng();
    }
    auto dot = [](const uint8_t* w, int n, const std::vector<uint8_t>& x, size_t at) {
        constexpr double values[] = {0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};
        double sum = 0;
        for (int i = 0; i < n; ++i) {
            const uint8_t* b = w + (i / 32) * 17;
            const uint8_t code = (b[1 + i % 16] >> ((i % 32) >= 16 ? 4 : 0)) & 15;
            sum += std::ldexp(values[code], (int) b[0] - 127) * q8_value(x, at + i);
        }
        return sum;
    };
    const auto x = rnd(width, -1, 1, 124);
    auto* x_d = dev(x); auto* blob_d = dev(blob);
    std::vector<const uint8_t*> ptrs(top_k, blob_d);
    auto** ptr_d = dev(ptrs);
    const size_t qb = (size_t) width / 32 * 36, hb = (size_t) top_k * hidden / 32 * 36;
    auto* q = zeros<uint8_t>(qb); auto* hq = zeros<uint8_t>(hb);
    auto* h = zeros<float>((size_t) top_k * hidden); auto* y = zeros<float>((size_t) top_k * width);
    k::quantize_q8_1_rows(x_d, 1, width, q, nullptr);
    auto run = [&] { k::mxfp4_experts(ptr_d, q, top_k, top_k, width, hidden, 16.f, h, hq, y, nullptr); };
    run();
    const auto xq = host(q, qb); const auto hidden_q = host(hq, hb);
    const auto got_h = host(h, (size_t) top_k * hidden); const auto got = host(y, (size_t) top_k * width);
    std::vector<double> ref_h(hidden), ref(width);
    for (int r = 0; r < hidden; ++r) {
        const double v = std::max(0.0, 16 * std::tanh(dot(blob.data() + (size_t) r * (width / 32) * 17, width, xq, 0) / 16));
        ref_h[r] = v * v;
    }
    for (int r = 0; r < width; ++r)
        ref[r] = dot(blob.data() + up_bytes + (size_t) r * (hidden / 32) * 17, hidden, hidden_q, 0);
    double abs = 0;
    for (int i = 0; i < width; ++i) abs = std::max(abs, std::fabs(got[i] - ref[i]));
    const double us = time_us(run);
    std::printf("MXFP4 %dx%d top-%d: max abs %.6g, relative %.6g, %.2f us, %.2f GB/s (power limit: supply at run)\n",
                width, hidden, top_k, abs, rel_err(got, ref, 1.0), us, blob.size() * top_k / (us * 1000));
    expect(rel_err(got_h, ref_h, 1.0) < 2e-4, "MXFP4 up and gate CPU parity");
    expect(rel_err(got, ref, 1.0) < 2e-4, "MXFP4 down CPU parity");
    for (int p = 1; p < top_k; ++p) expect(std::equal(got.begin(), got.begin() + width, got.begin() + p * width), "MXFP4 slot identity");
    // Interleaved experts and a partial last group exercise the output permutation and activation strides.
    constexpr int rows = 37;
    const int pairs = rows * top_k;
    auto other = blob;
    for (size_t at = 1; at < other.size(); at += 17) other[at] ^= 0x5a;
    auto* alt = dev(other);
    std::vector<const uint8_t*> all(pairs);
    std::vector<int32_t> ids(pairs);
    std::vector<k::Mxfp4Group> groups(pairs);
    for (int i = 0; i < pairs; ++i) {
        ids[i] = (i + i / top_k) % (top_k + 3);
        all[i] = ids[i] % 2 ? alt : blob_d;
    }
    ids.back() = 511;
    all.back() = alt;
    const int count = k::group_mxfp4(ids.data(), all.data(), pairs, groups.data());
    groups.resize(count);
    std::vector<int> seen(pairs);
    for (const auto& group : groups) {
        for (int i : group.pair) {
            if (i < 0) continue;
            expect(i < pairs && group.blob == all[i], "MXFP4 group weight");
            if (i < pairs) ++seen[i];
        }
    }
    expect(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }), "MXFP4 group coverage");
    auto* dg = dev(groups);
    auto** dp = dev(all);
    auto inputs = rnd((size_t) width * rows, -1, 1, 125);
    std::copy(x.begin(), x.end(), inputs.begin());
    auto* dx = dev(inputs);
    auto* dq = zeros<uint8_t>(qb * rows);
    auto* dh = zeros<float>((size_t) pairs * hidden);
    auto* dhq = zeros<uint8_t>(hb * rows);
    auto* dy = zeros<float>((size_t) pairs * width);
    k::quantize_q8_1_rows(dx, rows, width, dq, nullptr);
    auto grouped = [&] { k::mxfp4_prompt(dg, count, dq, pairs, top_k, width, hidden, 16.f, dh, dhq, dy, nullptr); };
    grouped();
    const auto gh = host(dh, (size_t) pairs * hidden), gy = host(dy, (size_t) pairs * width);
    const auto ghq = host(dhq, hb * rows);
    expect(rel_err(gh, ref_h, 1.0) < 2e-4 && rel_err(gy, ref, 1.0) < 2e-4, "MXFP4 group CPU parity");
    auto individual = [&] { k::mxfp4_experts(dp, dq, pairs, top_k, width, hidden, 16.f, dh, dhq, dy, nullptr); };
    individual();
    expect(host(dhq, ghq.size()) == ghq, "MXFP4 grouped Q8_1 bytes");
    expect(host(dh, gh.size()) == gh && host(dy, gy.size()) == gy, "MXFP4 grouped and individual pairs agree");
    std::printf("MXFP4 prompt %dx%d top-%d x %d: individual %.2f us, grouped %.2f us\n",
                width, hidden, top_k, rows, time_us(individual, 3), time_us(grouped, 3));
    cudaFree(alt); cudaFree(dg); cudaFree(dp); cudaFree(dx); cudaFree(dq); cudaFree(dh); cudaFree(dhq); cudaFree(dy);
    cudaFree(x_d); cudaFree(blob_d); cudaFree(ptr_d); cudaFree(q); cudaFree(hq); cudaFree(h); cudaFree(y);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mistral5_kernels_parity: no GPU\n");
        return 1;
    }
    try {
        test_fp32_projection(256, 48, 3);
        test_fp32_projection(3072, 512, 9);
        test_fp32_projection(3072, 144, 187);
        test_fp32_projection(256, 48, 2048);
        test_fp32_projection(256, 48, 4096);
        test_prompt_product(8, 4096);
        test_prompt_product(14, 4608);
        test_mx8(128, 16);
        test_mx8(3072, 4608);
        test_mx4(256, 256, 2);
        test_mx4(768, 4096, 10);
        test_residual();
        test_gdp();
        test_sdsa(KvFmt::Fp8);
        test_sdsa(KvFmt::Int8);
        test_vision();
        test_unfold_f32(6, 4, 8);
        test_unfold_f32(110, 110, 2048);
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_kernels_parity: %d failed\n" : "mistral5_kernels_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
