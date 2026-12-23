#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace p = basalt::prefill;
static void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
template <class T> static T* alloc(size_t n) {
    T* p;
    ck(cudaMalloc(&p, n * sizeof(T)));
    ck(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}
template <class T> static void up(T* d, const std::vector<T>& v) {
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
}
template <class T> static std::vector<T> down(T* d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static float uniform(k::KvNoise n, int pos, int h, bool v, int d) {
    uint32_t x = uint32_t(pos) * 0x85ebca6bu ^ n.key;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x += (h * 512u + uint32_t(v) * 256u + d) * 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x21f0aaadu;
    x = (x ^ (x >> 15)) * 0x735a2d97u;
    x ^= x >> 15;
    return float(int(x >> 9) * 2 + 1 - 8388608) * 0x1p-23f;
}
struct Pools {
    int8_t *kq, *vq;
    uint16_t *ks, *vs;
    Pools(size_t rows, int d)
        : kq(alloc<int8_t>(rows * d)), vq(alloc<int8_t>(rows * d)), ks(alloc<uint16_t>(rows * d / 64)),
          vs(alloc<uint16_t>(rows * d / 64)) {}
};
int main() {
    auto s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = int(s.n_head_kv), D = int(s.head_dim), P = int(s.page_size), T = 75, start = 13, pages = 2;
    if (H != 2 || D != 256) {
        std::fprintf(stderr, "unexpected Flash geometry\n");
        return 2;
    }
    const size_t rows = size_t(pages) * H * P, count = size_t(T) * H * D;
    std::mt19937 rng(91);
    std::vector<float> a(count), b(count);
    for (size_t i = 0; i < count; ++i) {
        a[i] = (int(rng() % 257) - 128) / 32.f;
        b[i] = (int(rng() % 257) - 128) / 32.f;
    }
    std::fill(a.begin(), a.begin() + 64, 0.f);
    std::fill(b.begin() + 64, b.begin() + 128, 0.f);
    float *da = alloc<float>(count), *db = alloc<float>(count);
    up(da, a);
    up(db, b);
    int32_t *table = alloc<int32_t>(pages), *step = alloc<int32_t>(k::kStepCount);
    up(table, std::vector<int32_t>{1, 0});
    Pools step_pool(rows, D), prompt(rows, D), split(rows, D);
    int failures = 0, changed = 0, clipped = 0;
    std::vector<int8_t> first;
    for (k::KvNoise noise : {k::KvNoise{}, k::KvNoise{0.1f, 17u}, k::KvNoise{1.f, 17u}, k::KvNoise{1.f, 18u}}) {
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> st(k::kStepCount);
            st[k::kStepPos] = start + t;
            up(step, st);
            k::kv_append_q8_step(step_pool.kq, step_pool.vq, step_pool.ks, step_pool.vs, table, step, da + t * H * D,
                                 db + t * H * D, s, nullptr, nullptr, noise);
        }
        auto append = [&](Pools& z, int off, int n) {
            p::kv_append(da + off * H * D, db + off * H * D, n, start + off, table, P, nullptr, nullptr, z.kq, z.vq,
                         z.ks, z.vs, nullptr, nullptr, nullptr, noise);
        };
        append(prompt, 0, T);
        append(split, 0, 19);
        append(split, 19, 31);
        append(split, 50, T - 50);
        ck(cudaDeviceSynchronize());
        auto ak = down(step_pool.kq, rows * D), av = down(step_pool.vq, rows * D);
        auto sk = down(step_pool.ks, rows * D / 64), sv = down(step_pool.vs, rows * D / 64);
        if (ak != down(prompt.kq, rows * D) || av != down(prompt.vq, rows * D) ||
            sk != down(prompt.ks, rows * D / 64) || sv != down(prompt.vs, rows * D / 64) ||
            ak != down(split.kq, rows * D) || av != down(split.vq, rows * D) || sk != down(split.ks, rows * D / 64) ||
            sv != down(split.vs, rows * D / 64))
            ++failures;
        if (noise.peak == 0)
            first = ak;
        else if (noise.peak == 1.f && noise.key == 17u) {
            for (size_t i = 0; i < ak.size(); ++i)
                changed += ak[i] != first[i];
            first = ak;
        } else if (noise.peak == 1.f) {
            int diff = 0;
            for (size_t i = 0; i < ak.size(); ++i)
                diff += ak[i] != first[i];
            if (!diff)
                ++failures;
        }
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < H; ++h)
                for (int v = 0; v < 2; ++v)
                    for (int g = 0; g < D / 64; ++g) {
                        const float* x = (v ? b : a).data() + size_t(t) * H * D + h * D + g * 64;
                        float mx = 0, sum = 0;
                        for (int j = 0; j < 64; ++j) {
                            mx = std::max(mx, std::fabs(x[j]));
                            sum += std::fabs(x[j]);
                        }
                        uint16_t sb = k::f16_from_f32(mx / 127.f);
                        float sf = k::f32_from_f16(sb);
                        size_t row = (size_t((start + t) / P ? 0 : 1) * H + h) * P + (start + t) % P;
                        if ((v ? sv : sk)[row * (D / 64) + g] != sb)
                            ++failures;
                        for (int j = 0; j < 64; ++j) {
                            float units = sf > 0 ? x[j] / sf : 0;
                            if (sf > 0 && noise.peak != 0)
                                units = std::fma(uniform(noise, start + t, h, v, g * 64 + j),
                                                 (noise.peak * (sum / 64.f)) / sf, units);
                            int raw = int(std::nearbyint(units));
                            if (raw < -127 || raw > 127)
                                ++clipped;
                            int want = std::clamp(raw, -127, 127);
                            if ((v ? av : ak)[row * D + g * 64 + j] != want)
                                ++failures;
                        }
                    }
    }
    if (!changed || !clipped)
        ++failures;
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0));
    ck(cudaEventCreate(&e1));
    for (float peak : {0.f, 0.1f}) {
        ck(cudaEventRecord(e0));
        for (int i = 0; i < 100; ++i)
            p::kv_append(da, db, T, start, table, P, nullptr, nullptr, prompt.kq, prompt.vq, prompt.ks, prompt.vs,
                         nullptr, nullptr, nullptr, {peak, 17});
        ck(cudaEventRecord(e1));
        ck(cudaEventSynchronize(e1));
        float ms;
        ck(cudaEventElapsedTime(&ms, e0, e1));
        std::printf("kv noise prompt peak %.1f: %.2f us/append\n", peak, ms * 10.f);
    }
    std::printf("kv_noise_parity: %s (changed %d, clipped %d)\n", failures ? "FAIL" : "OK", changed, clipped);
    return failures ? 1 : 0;
}
