#include "basalt/ggml/ggml.h"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace mmq = basalt::prefill::mmq;
namespace bk = basalt::kernels;

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
struct Device {
    void* p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n)); }
    ~Device() { cudaFree(p); }
};

static bool run(ggml_type type) {
    constexpr int N = 1536, R = 128, E = 2;
    const auto* traits = ggml_get_type_traits(type);
    const size_t row_bytes = ggml_row_size(type, N), matrix_bytes = row_bytes * N;
    std::mt19937 rng(321 + (int)type);
    std::normal_distribution<float> dist(0.f, 0.12f);
    std::vector<float> x((size_t)R * N), source(N), decoded(N);
    for (auto& v : x) v = dist(rng);
    std::vector<uint8_t> weights(E * matrix_bytes);
    for (int e = 0; e < E; ++e) for (int row = 0; row < N; ++row) {
        for (auto& v : source) v = dist(rng);
        traits->from_float_ref(source.data(), weights.data() + e * matrix_bytes + row * row_bytes, N);
    }
    // Unequal groups, shuffled output destinations, and a zero-sized expert.
    std::vector<int32_t> bounds{0, 77, 77, R}, ids(R);
    for (int i = 0; i < R; ++i) ids[i] = (i * 7 + 3) % R;
    // The empty middle expert still occupies a weight slot.
    std::vector<uint8_t> grouped(3 * matrix_bytes);
    std::copy(weights.begin(), weights.begin() + matrix_bytes, grouped.begin());
    std::copy(weights.begin() + matrix_bytes, weights.end(), grouped.begin() + 2 * matrix_bytes);
    Device dw(grouped.size()), dx(x.size() * 4), dq(mmq::q8_bytes(R, N)), db(bounds.size() * 4), di((ids.size() + 128) * 4), dy((size_t)R * N * 4);
    check(cudaMemcpy(dw.p, grouped.data(), grouped.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db.p, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
    check(cudaMemcpy(di.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    check(cudaMemset(dy.p, 0, (size_t)R * N * 4));
    mmq::quantize((float*)dx.p, nullptr, dq.p, type, N, N, R, nullptr);
    mmq::Product p;
    p.w = dw.p; p.type = type; p.w_rows = N; p.w_cols = N; p.expert_bytes = matrix_bytes;
    p.n = 3; p.xq = dq.p; p.bounds = (int32_t*)db.p; p.ids = (int32_t*)di.p;
    p.total_rows = R; p.max_rows = 77; p.dst = (float*)dy.p; p.ld_dst = N;
    mmq::Context ctx;
    ctx.run(p, nullptr);
    check(cudaDeviceSynchronize());
    std::vector<float> y((size_t)R * N);
    check(cudaMemcpy(y.data(), dy.p, y.size() * 4, cudaMemcpyDeviceToHost));
    Device q1(bk::native_q8_1_bytes(N, 1)), native(N * 4);
    cudaStream_t stream; check(cudaStreamCreate(&stream));
    double cpu_num = 0, cpu_den = 0, gpu_num = 0, gpu_den = 0;
    for (int r : {0, 76, 77, 127}) {
        int expert = r < 77 ? 0 : 1;
        bk::native_quantize_q8_1((float*)dx.p + (size_t)r * N, q1.p, N, 1, stream);
        bk::native_mmvq(type, (uint8_t*)dw.p + (expert ? 2 : 0) * matrix_bytes, q1.p, (float*)native.p, N, N, 1, stream);
        check(cudaStreamSynchronize(stream));
        std::vector<float> ref_gpu(N);
        check(cudaMemcpy(ref_gpu.data(), native.p, N * 4, cudaMemcpyDeviceToHost));
        for (int o = 0; o < N; ++o) {
            traits->to_float(weights.data() + expert * matrix_bytes + o * row_bytes, decoded.data(), N);
            double ref = 0;
            for (int k = 0; k < N; ++k) ref += (double)decoded[k] * x[(size_t)r * N + k];
            const double got = y[(size_t)ids[r] * N + o];
            const double dc = got - ref, dg = got - ref_gpu[o];
            cpu_num += dc * dc; cpu_den += ref * ref;
            gpu_num += dg * dg; gpu_den += (double)ref_gpu[o] * ref_gpu[o];
        }
    }
    check(cudaStreamDestroy(stream));
    const double cpu = std::sqrt(cpu_num / cpu_den), gpu = std::sqrt(gpu_num / gpu_den);
    const bool ok = std::isfinite(cpu) && std::isfinite(gpu) && cpu < 0.02 && gpu < 0.02;
    std::printf("%s Hy4 grouped 128 rows: CPU rel RMS %.4g, native rel RMS %.4g %s\n", ggml_type_name(type), cpu, gpu, ok ? "ok" : "FAIL");
    cudaEvent_t start, end; check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
    check(cudaEventRecord(start));
    for (int i = 0; i < 20; ++i) ctx.run(p, nullptr);
    check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
    float ms; check(cudaEventElapsedTime(&ms, start, end));
    std::printf("bench: %s grouped 128 rows %.1f us\n", ggml_type_name(type), ms * 50.f);
    cudaEventDestroy(start); cudaEventDestroy(end);
    return ok;
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count || !mmq::built()) return 77;
    if (!mmq::supported(GGML_TYPE_Q3_K) || !mmq::supported(GGML_TYPE_Q4_K) ||
        !mmq::fits(GGML_TYPE_Q3_K, 1536) || !mmq::fits(GGML_TYPE_Q4_K, 1536)) return 77;
    try {
        bool q3 = run(GGML_TYPE_Q3_K), q4 = run(GGML_TYPE_Q4_K);
        return q3 && q4 ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("MMQ test: %s\n", e.what());
        return 1;
    }
}
