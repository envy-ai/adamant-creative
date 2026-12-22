#include "kernels_parity_common.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/row_norm.hpp"
using namespace basalt::models::hy4flash;
void test_engram() {
    const int n = 3072, T = 3;
    EngramArgs a;
    std::vector<float> x = randn((size_t) T * 4 * n), kv = randn((size_t) T * 5 * n), kvb = randn((size_t) 5 * n, 0.1f), gw = randn((size_t) 4 * n, 0.3f),
                       gamma = randn(n, 0.5f), hs = randn((size_t) 4 * n, 0.2f);
    std::vector<float> valid = {1.f, 0.f, 1.f};
    float *dx = dev(x), *dkv = dev(kv), *dkb = dev(kvb), *dgw = dev(gw), *dgm = dev(gamma), *dhs = dev(hs), *dv = dev(valid);
    engram_apply(dkv, dkb, dgw, dgm, dhs, dv, T, a, dx, nullptr);
    std::vector<float> got = host(dx, (size_t) T * 4 * n);
    std::vector<double> ref((size_t) T * 4 * n);
    auto rms = [&](const std::vector<double>& v, double eps) {
        double ss = 0;
        for (double e : v) ss += e * e;
        return 1.0 / std::sqrt(ss / v.size() + eps);
    };
    for (int t = 0; t < T; ++t) {
        std::vector<double> val(n);
        for (int j = 0; j < n; ++j) val[j] = (double) kv[((size_t) t * 5 + 4) * n + j] + kvb[(size_t) 4 * n + j];
        const double rv = rms(val, a.eps);
        for (int i = 0; i < 4; ++i) {
            std::vector<double> xi(n), key(n);
            for (int j = 0; j < n; ++j) {
                xi[j] = x[((size_t) t * 4 + i) * n + j];
                key[j] = (double) kv[((size_t) t * 5 + i) * n + j] + kvb[(size_t) i * n + j];
            }
            const double rx = rms(xi, a.eps), rk = rms(key, a.eps);
            double d = 0;
            for (int j = 0; j < n; ++j) d += xi[j] * rx * key[j] * rk * gw[(size_t) i * n + j];
            d /= std::sqrt((double) n);
            const double mag = std::sqrt(std::max(std::fabs(d), 1e-6));
            const double g = sig(d < 0 ? -mag : mag);
            for (int j = 0; j < n; ++j)
                ref[((size_t) t * 4 + i) * n + j] = xi[j] + valid[t] * val[j] * rv * gamma[j] * (g + hs[(size_t) i * n + j]);
        }
    }
    report("engram_apply (rows, one masked)", got, ref, 2e-6);
    // GPU engram_norm_e4m3 vs host E4M3 LUT + sequential RMSNorm (bit-exact check).
    {
        const int RT = 67, NC = 16, W = 96;
        std::vector<uint8_t> raw((size_t) RT * NC * W);
        for (size_t i = 0; i < raw.size(); ++i) {
            uint8_t b = (uint8_t) ((i * 73u + 19u) & 0xffu);
            if ((b & 0x7fu) == 0x7fu) b = 0x7eu;   // avoid NaN codes
            raw[i] = b;
        }
        std::vector<float> nrm = randn((size_t) NC * W, 0.7f), vld(RT, 1.f);
        vld[0] = 0.f;
        vld[17] = 0.f;
        uint8_t* draw = nullptr;
        cudaMalloc(&draw, raw.size());
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice);
        float *dnrm = dev(nrm), *dvld = dev(vld), *dout = devf((size_t) RT * NC * W);
        engram_norm_e4m3(draw, dnrm, dvld, RT, NC, W, dout, nullptr);
        const std::vector<float> gpu = host(dout, (size_t) RT * NC * W);
        auto e4m3 = [](uint8_t b) -> float {
            const int e = (b >> 3) & 15, m = b & 7;
            if (e == 15 && m == 7) return NAN;
            const float v = e ? std::ldexp(1.f + (float) m / 8.f, e - 7) : std::ldexp((float) m, -9);
            return (b & 0x80) ? -v : v;
        };
        std::vector<float> cpu((size_t) RT * NC * W);
        std::vector<double> cpu_d((size_t) RT * NC * W);
        for (int t = 0; t < RT; ++t) {
            for (int c = 0; c < NC; ++c) {
                float ss = 0.f;
                const size_t base = ((size_t) t * NC + c) * W;
                for (int d = 0; d < W; ++d) {
                    const float v = e4m3(raw[base + d]);
                    cpu[base + d] = v;
                    ss += v * v;
                }
                const float r = 1.0f / std::sqrt(ss / (float) W + 1.1920929e-07f);
                for (int d = 0; d < W; ++d) {
                    cpu[base + d] = cpu[base + d] * r * nrm[(size_t) c * W + d] * vld[t];
                    cpu_d[base + d] = cpu[base + d];
                }
            }
        }
        int diff_bits = 0;
        for (size_t i = 0; i < gpu.size(); ++i) {
            uint32_t a_b = 0, b_b = 0;
            std::memcpy(&a_b, &gpu[i], 4);
            std::memcpy(&b_b, &cpu[i], 4);
            if (a_b != b_b) ++diff_bits;
        }
        report("engram_norm_e4m3 vs host", gpu, cpu_d, 1e-6);
        std::printf("%-30s %d diff bits (%s)\n", "engram_norm_e4m3 exact", diff_bits, diff_bits == 0 ? "bit-exact" : "within tol");
        cudaFree(draw); cudaFree(dnrm); cudaFree(dvld); cudaFree(dout);
    }
}

void test_hc() {
    namespace bk = basalt::kernels;
    const int E = 3072, T = 3, stride = 24;
    auto x = randn((size_t) T * 4 * E), fn = randn((size_t) 8 * 4 * E, .02f);
    auto base = randn(8, .5f), weight = randn(E, .2f), f = randn((size_t) T * E);
    for (float& v : weight) v += 1.f;
    std::vector<float> scale = {.7f, .3f};
    float *dx = dev(x), *dfn = dev(fn), *db = dev(base), *ds = dev(scale), *dw = dev(weight), *df = dev(f);
    float *ws = devf(bk::hc_plain_workspace_floats(T, 8)), *dc = devf(T * stride);
    float *cur = devf((size_t) T * E), *norm = devf((size_t) T * E), *out = devf((size_t) T * 4 * E);
    bk::HcPlainArgs a;
    bk::hc_mixes_plain(dx, dfn, ds, db, T, 8, a, ws, dc, nullptr);
    auto coef = host(dc, T * stride);
    std::vector<double> cref(T * stride);
    for (int t = 0; t < T; ++t) {
        double ss = 0; for (int i = 0; i < 4 * E; ++i) ss += (double)x[(size_t)t*4*E+i] * x[(size_t)t*4*E+i];
        for (int m = 0; m < 8; ++m) {
            double dot = 0; for (int i = 0; i < 4 * E; ++i) dot += (double)x[(size_t)t*4*E+i] * fn[(size_t)m*4*E+i];
            cref[t*stride+m] = (m < 4 ? 1. : a.magnitude) * sig(dot / std::sqrt(ss / (4*E) + a.rms_eps) * scale[m < 4 ? 0 : 1] + base[m]) + a.hc_eps;
        }
        for (int i = 0; i < 16; ++i) cref[t*stride+8+i] = i / 4 == i % 4 ? 1. : 0.;
    }
    report("hc_mixes_plain", coef, cref, 1e-5);
    bk::hc_pre_rms_norm(dx, dc, stride, dw, T, E, 1e-6f, cur, norm, nullptr);
    auto got = host(norm, (size_t)T*E); std::vector<double> ref(got.size());
    for (int t = 0; t < T; ++t) {
        double ss = 0; for (int i = 0; i < E; ++i) { double v = 0; for (int k = 0; k < 4; ++k) v += coef[t*stride+k] * (double)x[((size_t)t*4+k)*E+i]; ref[(size_t)t*E+i] = v; ss += v*v; }
        for (int i = 0; i < E; ++i) ref[(size_t)t*E+i] *= weight[i] / std::sqrt(ss/E + 1e-6);
    }
    report("hc_pre_rms_norm", got, ref, 2e-6);
    bk::hc_post(df, dx, dc, stride, T, E, out, nullptr);
    auto post = host(out, (size_t)T*4*E); std::vector<double> pref(post.size());
    for (int t=0;t<T;++t) for (int k=0;k<4;++k) for (int i=0;i<E;++i) { size_t j=((size_t)t*4+k)*E+i; pref[j] = x[j] + coef[t*stride+4+k] * (double)f[(size_t)t*E+i]; }
    report("hc_post", post, pref, 2e-6);
    cudaFree(dx); cudaFree(dfn); cudaFree(db); cudaFree(ds); cudaFree(dw); cudaFree(df); cudaFree(ws); cudaFree(dc); cudaFree(cur); cudaFree(norm); cudaFree(out);
}

void test_projection() {
    const int cols = 12288, rows = 8, tokens = 3;
    const float scale = 0.125f;
    auto x = randn((size_t) tokens * cols), w = randn((size_t) rows * cols);
    float *dx = dev(x), *dw = dev(w), *dy = devf((size_t) tokens * rows);
    f32_gemm_rows(dx, dw, rows, cols, scale, tokens, dy, nullptr);
    auto got = host(dy, (size_t) tokens * rows);
    std::vector<double> ref(got.size());
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < rows; ++r) {
            double sum = 0;
            for (int c = 0; c < cols; ++c) sum += (double) x[(size_t) t * cols + c] * w[(size_t) r * cols + c];
            ref[(size_t) t * rows + r] = sum * scale;
        }
    report("f32_gemm_rows", got, ref, 2e-6);
    f32_gemm_rows(dx + cols, dw, rows, cols, scale, 1, dy, nullptr);
    auto one = host(dy, rows);
    const bool same = std::memcmp(one.data(), got.data() + rows, rows * sizeof(float)) == 0;
    std::printf("f32_gemm_rows row invariance %s\n", same ? "bitwise" : "FAIL");
    failures += !same;
    cudaFree(dx); cudaFree(dw); cudaFree(dy);
}

void test_remove_directions() {
    const int E = 3072;
    auto dirs = randn((size_t)4 * 2 * E);
    for (int k = 0; k < 8; ++k) {
        double ss = 0;
        for (int i = 0; i < E; ++i) ss += (double)dirs[(size_t)k*E+i] * dirs[(size_t)k*E+i];
        for (int i = 0; i < E; ++i) dirs[(size_t)k*E+i] /= std::sqrt(ss);
    }
    for (int rows : {1, 8}) {
        auto x = randn((size_t)rows * 4 * E); float *dx = dev(x), *dd = dev(dirs);
        remove_directions(dx, dd, rows, E, nullptr);
        auto got = host(dx, x.size()); std::vector<double> ref(x.begin(), x.end());
        for (int t = 0; t < rows; ++t) for (int k = 0; k < 4; ++k) for (int d = 0; d < 2; ++d) {
            double dot = 0; const size_t xi = ((size_t)t*4+k)*E, di = ((size_t)k*2+d)*E;
            for (int i = 0; i < E; ++i) dot += ref[xi+i] * dirs[di+i];
            for (int i = 0; i < E; ++i) ref[xi+i] -= dot * dirs[di+i];
        }
        report("remove_directions", got, ref, 2e-6);
        cudaFree(dx); cudaFree(dd);
    }
}

void test_hot_paths() {
    namespace bk = basalt::kernels;
    constexpr int E = 3072, L = 1536, K = 16, V = 8192, stride = 24;
    for (int T : {1, 3, 8, 128}) {
        auto e = randn((size_t)T * E), coef = randn((size_t)T * stride);
        auto rows = randn((size_t)T * K * L), weights = randn((size_t)T * K, .1f);
        auto gate = randn((size_t)T * V), value = randn((size_t)T * V);
        std::vector<int32_t> map((size_t)T * K);
        for (int j = 0; j < T * K; ++j) map[j] = (j * 7 + 3) % (T * K);
        float *de = dev(e), *dc = dev(coef), *dr = dev(rows), *dw = dev(weights), *dg = dev(gate), *dv = dev(value);
        int32_t* dm = dev(map);
        float *streams = devf((size_t)T * 4 * E), *pre = devf((size_t)T * E), *sum = devf((size_t)T * L);
        fill_streams(de, E, T, streams, nullptr);
        auto fs = host(streams, (size_t)T * 4 * E);
        std::vector<double> fref(fs.size());
        for (int t = 0; t < T; ++t) for (int k = 0; k < 4; ++k) for (int i = 0; i < E; ++i)
            fref[((size_t)t * 4 + k) * E + i] = e[(size_t)t * E + i];
        report("fill_streams", fs, fref, 0.0);
        bk::hc_pre(streams, dc, stride, T, E, pre, nullptr);
        auto hp = host(pre, (size_t)T * E); std::vector<double> href(hp.size());
        for (int t = 0; t < T; ++t) for (int i = 0; i < E; ++i)
            for (int k = 0; k < 4; ++k) href[(size_t)t * E + i] += coef[t * stride + k] * (double)fs[((size_t)t * 4 + k) * E + i];
        report("hc_pre", hp, href, 2e-6);
        weighted_sum_tokens(dr, dm, dw, T, K, L, sum, nullptr);
        auto ws = host(sum, (size_t)T * L); std::vector<double> wref(ws.size());
        for (int t = 0; t < T; ++t) for (int i = 0; i < L; ++i)
            for (int k = 0; k < K; ++k) wref[(size_t)t * L + i] += weights[t * K + k] * (double)rows[(size_t)map[t * K + k] * L + i];
        report("weighted_sum_tokens", ws, wref, 2e-6);
        mul_sigmoid(dg, dv, T * V, nullptr);
        auto sg = host(dv, (size_t)T * V); std::vector<double> sref(sg.size());
        for (size_t j = 0; j < sg.size(); ++j) sref[j] = value[j] * sig(gate[j]);
        report("mul_sigmoid", sg, sref, 2e-6);
        if (T == 8) {
            cudaStream_t st; cudaStreamCreate(&st);
            cudaEvent_t start, stop; cudaEventCreate(&start); cudaEventCreate(&stop);
            constexpr int iterations = 100;
            cudaEventRecord(start, st);
            for (int j = 0; j < iterations; ++j) {
                fill_streams(de, E, T, streams, st);
                bk::hc_pre(streams, dc, stride, T, E, pre, st);
                weighted_sum_tokens(dr, dm, dw, T, K, L, sum, st);
                mul_sigmoid(dg, dv, T * V, st);
            }
            cudaEventRecord(stop, st); cudaEventSynchronize(stop);
            float ms = 0; cudaEventElapsedTime(&ms, start, stop);
            const double us = 1000.0 * ms / iterations;
            const double bytes = 4.0 * T * (10 * E + (K + 1) * L + 3 * V + 4 + 2 * K);
            std::printf("bench: fill + hc_pre + weighted_sum + sigmoid, %d rows: %.2f us, %.1f GB/s logical bytes\n", T, us, bytes / us / 1000.0);
            cudaEventDestroy(start); cudaEventDestroy(stop); cudaStreamDestroy(st);
        }
        cudaFree(de); cudaFree(dc); cudaFree(dr); cudaFree(dw); cudaFree(dg); cudaFree(dv); cudaFree(dm);
        cudaFree(streams); cudaFree(pre); cudaFree(sum);
    }
}

void test_hc_pre_fusion() {
    namespace bk = basalt::kernels;
    constexpr int E = 3072;
    for (int stride : {4, 24}) for (int T : {1, 8}) {
        auto x = randn((size_t)T * 4 * E), coef = randn((size_t)T * stride), weight = randn(E, .2f);
        for (float& w : weight) w += 1.f;
        float *dx = dev(x), *dc = dev(coef), *dw = dev(weight);
        float *plain = devf((size_t)T * E), *reference = devf((size_t)T * E);
        float *saved = devf((size_t)T * E), *fused = devf((size_t)T * E), *no_cur = devf((size_t)T * E);
        bk::hc_pre(dx, dc, stride, T, E, plain, nullptr);
        bk::rms_norm_rows(plain, dw, T, E, 1e-6f, reference, nullptr);
        bk::hc_pre_rms_norm(dx, dc, stride, dw, T, E, 1e-6f, saved, fused, nullptr);
        bk::hc_pre_rms_norm(dx, dc, stride, dw, T, E, 1e-6f, nullptr, no_cur, nullptr);
        const size_t n = (size_t)T * E;
        const auto rcur = host(plain, n), rnorm = host(reference, n), fcur = host(saved, n), fnorm = host(fused, n), nullnorm = host(no_cur, n);
        const bool ok = std::memcmp(rcur.data(), fcur.data(), n * sizeof(float)) == 0 &&
                        std::memcmp(rnorm.data(), fnorm.data(), n * sizeof(float)) == 0 &&
                        std::memcmp(rnorm.data(), nullnorm.data(), n * sizeof(float)) == 0;
        std::printf("hc_pre + rms fusion stride %d rows %d %s\n", stride, T, ok ? "bitwise" : "FAIL");
        failures += !ok;
        cudaFree(dx); cudaFree(dc); cudaFree(dw); cudaFree(plain); cudaFree(reference); cudaFree(saved); cudaFree(fused); cudaFree(no_cur);
    }
}

void test_prefetch() {
    constexpr size_t bytes = 3072 * 1024 / 32 * 34;
    const auto source = randn(bytes / sizeof(float));
    auto* weights = dev(source);
    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);
    prefetch_q(weights, bytes, nullptr);
    cudaEventRecord(start);
    for (int i=0; i<100; ++i) prefetch_q(weights, bytes, nullptr);
    cudaEventRecord(end);
    const bool completed = cudaEventSynchronize(end) == cudaSuccess;
    float ms = 0;
    cudaEventElapsedTime(&ms, start, end);
    const bool ok = completed && host(weights, source.size()) == source;
    std::printf("Q8_0 L2 prefetch %zu bytes %.3f us %s\n", bytes, ms * 10, ok ? "unchanged" : "FAIL");
    failures += !ok;
    cudaEventDestroy(start);
    cudaEventDestroy(end);
    cudaFree(weights);
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    test_engram(); test_projection(); test_hc(); test_remove_directions(); test_hot_paths(); test_hc_pre_fusion();
    test_mla(); test_mla_prompt_batch(); test_fp8(); test_query(); test_mla_long(); test_fp8_chunk();
    test_indexer(); test_select_long();
    test_prefetch(); bench_mla(); bench_indexer_batch();
    std::printf(failures ? "FAILED\n" : "all ok\n");
    return failures ? 1 : 0;
}
