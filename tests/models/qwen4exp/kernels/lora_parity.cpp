// Full-width projections, grouped entry order, split gate/up, down scatter and BF16 merge.
#include "basalt/models/qwen4exp/lora.hpp"
#include "../../../../src/models/qwen4exp/prefill/lora.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::printf("%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}
template<class T> struct Buffer {
    T* d = nullptr;
    std::vector<T> h;
    explicit Buffer(int n) : h(n) { check(cudaMalloc(&d, h.size() * sizeof(T))); }
    ~Buffer() { cudaFree(d); }
    T* upload() {
        check(cudaMemcpy(d, h.data(), h.size()*sizeof(T), cudaMemcpyHostToDevice));
        return d;
    }
    void read() { check(cudaMemcpy(h.data(), d, h.size()*sizeof(T), cudaMemcpyDeviceToHost)); }
};

template<class Fn> void bench(const char* tag, size_t bytes, Fn call) {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    call();
    check(cudaEventRecord(start));
    for (int i = 0; i < 100; ++i) call();
    check(cudaEventRecord(end));
    check(cudaEventSynchronize(end));
    float ms;
    check(cudaEventElapsedTime(&ms, start, end));
    std::printf("%s %.3f us %.2f GB/s\n", tag, ms*10, bytes/(ms*1e4));
    cudaEventDestroy(start);
    cudaEventDestroy(end);
}

bool test(int in, int out, bool grouped, bool split, bool timing, int active = -1, int begin = 0) {
    const int n = grouped ? 10 : 2, experts = grouped ? 10 : 1;
    const int count = active < 0 ? n : active;
    Buffer<float> a(8*in*experts), b(out*8*experts), x(n*in), y(n*out), tmp(n*8);
    Buffer<int32_t> ids(n), dst(n), tok(n), starts(2), groups(1);
    starts.h[0] = begin; starts.h[1] = count; groups.h[0] = begin == count ? 0 : 1;
    starts.upload(); groups.upload();
    std::mt19937 gen(144);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    for (auto buf : {&a, &b, &x}) for (auto& f : buf->h) f = dist(gen);
    for (int i = 0; i < n; ++i) {
        ids.h[i] = (i + 3) % n;
        dst.h[i] = n - 1 - i;
        tok.h[i] = 0;
    }
    std::fill(y.h.begin(), y.h.end(), 0.125f);
    ids.upload(); dst.upload(); tok.upload(); x.upload(); y.upload();
    basalt::qfn_lora::Pair p{a.upload(), b.upload(), in, out, -2.0f, tmp.d};
    auto apply = [&] {
        p.add(x.d, y.d, n, nullptr, grouped ? ids.d : nullptr, grouped ? dst.d : nullptr,
              split ? tok.d : nullptr, split ? y.d+n*out/2 : nullptr,
              active < 0 ? nullptr : starts.d, active < 0 ? nullptr : groups.d);
    };
    apply();
    y.read();
    double worst = 0;
    for (int t = begin; t < count; ++t) {
        int e = grouped ? ids.h[dst.h[t]] : 0;
        double z[8]{};
        for (int r = 0; r < 8; ++r)
            for (int j = 0; j < in; ++j)
                z[r] += double(x.h[(split ? 0 : t)*in + j]) * a.h[(e*8+r)*in+j];
        for (int i = 0; i < out; ++i) {
            int k = (grouped ? dst.h[t] : t)*out+i;
            if (split) k = t*(out/2) + i%(out/2) + (i >= out/2 ? n*out/2 : 0);
            double ref = 0.125;
            for (int r = 0; r < 8; ++r) ref += p.scale*z[r]*b.h[(e*out+i)*8+r];
            if (!std::isfinite(y.h[k])) return false;
            worst = std::max(worst, std::abs(ref-y.h[k]));
        }
    }
    if (grouped && !split) {
        for (int t = 0; t < n; ++t)
            if (t < begin || t >= count)
                for (int i = 0; i < out; ++i)
                    if (y.h[dst.h[t]*out+i] != 0.125f) return false;
    }
    if (grouped && split) {
        for (int t = 0; t < n; ++t)
            if (t < begin || t >= count)
                for (int i = 0; i < out; ++i) {
                    const int k = t*(out/2) + i%(out/2) + (i >= out/2 ? n*out/2 : 0);
                    if (y.h[k] != 0.125f) return false;
                }
    }
    std::printf("%d x %d, %d rows max error %.3g\n", in, out, count, worst);
    if (timing) bench("project + accumulate", 4ull*(a.h.size()+b.h.size()+x.h.size()+2*y.h.size()), apply);
    if (out == 48) {
        Buffer<uint16_t> w(in*out);
        std::fill(w.h.begin(), w.h.end(), 0x3f80);
        p.merge(w.upload());
        w.read();
        for (int i = 0; i < out; ++i) for (int j = 0; j < in; ++j) {
            double ref = 1;
            for (int r = 0; r < 8; ++r) ref += double(p.scale)*a.h[r*in+j]*b.h[i*8+r];
            uint32_t bits = uint32_t(w.h[i*in+j]) << 16;
            float f;
            std::memcpy(&f, &bits, 4);
            if (!(std::abs(f - ref) <= (ref >= 1 ? 0.003907 : 0.001954))) return false;
        }
        if (timing) bench("merge", 4ull*(w.h.size()+a.h.size()+b.h.size()), [&] { p.merge(w.d); });
    }
    return worst < 2e-5;
}
bool test_prefill(int in, int out, bool routed, bool gather) {
    constexpr int rows = 19, token_count = 7;
    const int expert_count = routed ? 512 : 1;
    Buffer<float> a(expert_count*8*in), b(expert_count*out*8);
    Buffer<float> x((gather ? token_count : rows)*in), y(rows*out), tmp(rows*8);
    Buffer<int32_t> ids(rows), slots(rows), grouped(rows), tokens(rows);
    std::mt19937 gen(175 + in + out + routed + gather);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    for (auto buf : {&a, &b, &x, &y}) for (auto& f : buf->h) f = dist(gen);
    const auto initial = y.h;
    for (int i = 0; i < rows; ++i) {
        ids.h[i] = (i * 71 + 13) % expert_count;
        slots.h[i] = rows - 1 - i;
        tokens.h[i] = (i * 3 + 1) % token_count;
    }
    ids.upload(); slots.upload(); tokens.upload();
    basalt::prefill::detail::lora_group_ids(ids.d, slots.d, grouped.d, rows, nullptr);
    grouped.read();
    for (int i = 0; i < rows; ++i) {
        if (grouped.h[slots.h[i]] != ids.h[i]) {
            std::printf("grouped expert ID mismatch at %d\n", i);
            return false;
        }
    }
    basalt::qfn_lora::Pair p{a.upload(), b.upload(), in, out, 2.0f, nullptr};
    x.upload(); y.upload();
    basalt::prefill::detail::lora_add(p, x.d, y.d, rows, tmp.d, nullptr,
                                     routed ? grouped.d : nullptr, gather ? tokens.d : nullptr);
    y.read();
    double worst = 0;
    for (int t = 0; t < rows; ++t) {
        const int e = routed ? grouped.h[t] : 0;
        const int token = gather ? tokens.h[t] : t;
        double z[8]{};
        for (int r = 0; r < 8; ++r)
            for (int j = 0; j < in; ++j)
                z[r] += double(x.h[token*in+j]) * a.h[(e*8+r)*in+j];
        for (int i = 0; i < out; ++i) {
            double ref = initial[t*out+i];
            for (int r = 0; r < 8; ++r) ref += p.scale*z[r]*b.h[(e*out+i)*8+r];
            const float actual = y.h[t*out+i];
            if (!std::isfinite(actual)) return false;
            worst = std::max(worst, std::abs(ref-actual));
        }
    }
    std::printf("prefill %d x %d routed=%d gather=%d max error %.3g\n",
                in, out, routed, gather, worst);
    return worst < 2e-5;
}
bool test_prefill_activations() {
    constexpr int rows = 3, width = 512, n = rows*width;
    Buffer<float> gate(n), up(n), q(rows*2*width);
    Buffer<uint16_t> out(n);
    std::mt19937 gen(271);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (auto buf : {&gate, &up, &q}) for (auto& f : buf->h) f = dist(gen);
    auto original = gate.h;
    gate.upload(); q.upload();
    basalt::prefill::detail::lora_gate_attn(gate.d, q.d, out.d, rows, width, nullptr);
    gate.read(); out.read();
    for (int t = 0; t < rows; ++t) for (int i = 0; i < width; ++i) {
        const int k = t*width+i;
        const float ref = original[k] / (1.0f + std::exp(-q.h[t*2*width+(i/256)*512+256+i%256]));
        __half_raw bits; bits.x = out.h[k];
        if (std::abs(gate.h[k]-ref) > 2e-6f ||
            std::abs(__half2float(__half(bits))-ref) > 0.002f) {
            std::printf("prefill gate mismatch at %d\n", k); return false;
        }
    }
    for (auto& f : gate.h) f = dist(gen);
    original = gate.h;
    gate.upload(); up.upload();
    basalt::prefill::detail::lora_swiglu_pair(gate.d, up.d, out.d, n, nullptr);
    gate.read(); out.read();
    for (int i = 0; i < n; ++i) {
        const float ref = original[i] / (1.0f + std::exp(-original[i])) * up.h[i];
        __half_raw bits; bits.x = out.h[i];
        if (std::abs(gate.h[i]-ref) > 3e-6f ||
            std::abs(__half2float(__half(bits))-ref) > 0.004f) {
            std::printf("prefill swiglu mismatch at %d\n", i); return false;
        }
    }
    std::printf("prefill gate and swiglu parity passed\n");
    return true;
}
void bench_prefill_projection(int in, int out, bool routed, bool gather, const char* tag) {
    constexpr int rows = 193;
    const int expert_count = routed ? 512 : 1;
    Buffer<float> a(expert_count*8*in), b(expert_count*out*8);
    Buffer<float> x(rows*in), y(rows*out), tmp(rows*8);
    Buffer<int32_t> ids(rows), tokens(rows);
    std::fill(a.h.begin(), a.h.end(), 0.01f);
    std::fill(b.h.begin(), b.h.end(), 0.01f);
    std::fill(x.h.begin(), x.h.end(), 0.01f);
    std::fill(y.h.begin(), y.h.end(), 0.01f);
    for (int i = 0; i < rows; ++i) {
        ids.h[i] = (i*71 + 13) % expert_count;
        tokens.h[i] = (i*3) % rows;
    }
    basalt::qfn_lora::Pair p{a.upload(), b.upload(), in, out, 2.0f, nullptr};
    x.upload(); y.upload(); ids.upload(); tokens.upload();
    const size_t bytes = 4ull*rows*(8ull*in + 8ull*out + in + 2ull*out + 16);
    bench(tag, bytes, [&] {
        basalt::prefill::detail::lora_add(p, x.d, y.d, rows, tmp.d, nullptr,
                                         routed ? ids.d : nullptr, gather ? tokens.d : nullptr);
    });
}

void bench_prefill() {
    constexpr int rows = 193, width = 512, n = rows*width;
    bench_prefill_projection(2560, 48, false, false, "prefill plain 193 rows");
    bench_prefill_projection(2560, 1280, true, true, "prefill routed gather 193 rows");
    bench_prefill_projection(640, 2560, true, false, "prefill routed 193 rows");
    Buffer<float> gate(n), up(n), q(2*n);
    Buffer<uint16_t> out(n);
    Buffer<int32_t> ids(rows), slot(rows), grouped(rows);
    std::fill(gate.h.begin(), gate.h.end(), 0.01f);
    std::fill(up.h.begin(), up.h.end(), 0.01f);
    std::fill(q.h.begin(), q.h.end(), 0.01f);
    for (int i = 0; i < rows; ++i) { ids.h[i] = i; slot.h[i] = rows-1-i; }
    gate.upload(); up.upload(); q.upload(); ids.upload(); slot.upload();
    bench("prefill group IDs 193 rows", 12ull*rows, [&] {
        basalt::prefill::detail::lora_group_ids(ids.d, slot.d, grouped.d, rows, nullptr);
    });
    bench("prefill gate 193 rows", 14ull*n, [&] {
        basalt::prefill::detail::lora_gate_attn(gate.d, q.d, out.d, rows, width, nullptr);
    });
    bench("prefill swiglu 193 rows", 14ull*n, [&] {
        basalt::prefill::detail::lora_swiglu_pair(gate.d, up.d, out.d, n, nullptr);
    });
}
}  // namespace
int main(int argc, char**) {
    const bool t = argc > 1;
    if (t) bench_prefill();
    return test_prefill_activations() &&
           test_prefill(2560, 1280, true, true) &&
           test_prefill(640, 2560, true, false) &&
           test_prefill(2560, 48, false, false) &&
           test(2560, 48, false, false, t) && test(2560, 1280, true, true, t) &&
           test(640, 2560, true, false, t) &&
           test(640, 2560, true, false, false, 5, 2) &&
           test(2560, 1280, true, true, false, 5, 2) &&
           test(640, 2560, true, false, false, 0) &&
           test(2560, 248320, false, false, t) ? 0 : 1;
}
