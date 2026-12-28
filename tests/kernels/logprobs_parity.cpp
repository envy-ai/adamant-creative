// Synthetic parity check for the raw full-vocabulary logprob kernel.
#include "basalt/kernels/logprobs.hpp"

#include <cuda_runtime.h>
#include "basalt/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <limits>
#include <numeric>
#include <vector>

namespace {

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        basalt::log::error("basalt logprobs parity", "%s: %s\n", what, cudaGetErrorString(error));
        std::exit(1);
    }
}

struct Expected {
    int id;
    double logprob;
};

std::vector<Expected> reference(const float* logits, int vocab, int chosen, int k, double& entropy_bits) {
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < vocab; ++i) max_logit = std::max(max_logit, (double) logits[i]);
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) sum += std::exp((double) logits[i] - max_logit);
    const double log_sum = std::log(sum);  // Keep the small normalization term separate from a large max logit.
    entropy_bits = 0.0;
    for (int i = 0; i < vocab; ++i) {
        const double p = std::exp((double) logits[i] - max_logit) / sum;
        if (p > 0.0) entropy_bits -= p * std::log2(p);
    }

    std::vector<int> order((size_t) vocab);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });

    std::vector<Expected> out{{chosen, ((double) logits[chosen] - max_logit) - log_sum}};
    for (int i = 0; i < k; ++i)
        out.push_back({order[(size_t) i], ((double) logits[order[(size_t) i]] - max_logit) - log_sum});
    return out;
}

int run_case(const char* name, int rows, int vocab, int k, const std::vector<float>& logits,
             const std::vector<int32_t>& chosen, bool uniform_large_logits = false,
             int power_limit_w = 0) {
    const size_t count = (size_t) rows * vocab;
    const size_t out_count = (size_t) rows * (k + 1);
    float* d_logits = nullptr;
    int32_t* d_chosen = nullptr;
    basalt::kernels::LogprobItem* d_out = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_size = basalt::kernels::logprobs_scratch_bytes(rows, vocab, k);
    if (!scratch_size) {
        basalt::log::error("basalt logprobs parity", "%s: valid shape returned zero scratch size\n", name);
        return 1;
    }
    check(cudaMalloc(&d_logits, count * sizeof(float)), "allocate logits");
    check(cudaMalloc(&d_chosen, (size_t) rows * sizeof(int32_t)), "allocate chosen");
    check(cudaMalloc(&d_out, out_count * sizeof(basalt::kernels::LogprobItem)), "allocate output");
    check(cudaMalloc(&d_scratch, scratch_size), "allocate scratch");
    check(cudaMemcpy(d_logits, logits.data(), count * sizeof(float), cudaMemcpyHostToDevice), "copy logits");
    check(cudaMemcpy(d_chosen, chosen.data(), (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice), "copy chosen");
    check(cudaMemset(d_out, 0xFF, out_count * sizeof(basalt::kernels::LogprobItem)), "initialize output");

    if (!basalt::kernels::logprobs_extract(d_logits, rows, vocab, d_chosen, k, d_scratch, d_out, nullptr, true)) {
        basalt::log::error("basalt logprobs parity", "%s: kernel launch rejected valid input\n", name);
        return 1;
    }
    std::vector<basalt::kernels::LogprobItem> actual(out_count);
    check(cudaMemcpy(actual.data(), d_out, out_count * sizeof(basalt::kernels::LogprobItem), cudaMemcpyDeviceToHost),
          "copy result");

    int failures = 0;
    if (!basalt::kernels::logprobs_extract(d_logits, rows, vocab, d_chosen, k, d_scratch, d_out, nullptr))
        std::exit(1);
    std::vector<basalt::kernels::LogprobItem> plain(out_count);
    check(cudaMemcpy(plain.data(), d_out, out_count * sizeof(*d_out), cudaMemcpyDeviceToHost), "copy plain result");
    for (size_t i = 0; i < out_count; ++i) {
        if (actual[i].id != plain[i].id || std::memcmp(&actual[i].logprob, &plain[i].logprob, sizeof(float))) {
            basalt::log::error("basalt logprobs parity", "%s item=%zu differs with entropy enabled\n", name, i);
            ++failures;
            break;
        }
    }
    // A row must give identical results when its window position and width change.
    if (rows > 1) {
        const size_t single_scratch_size = basalt::kernels::logprobs_scratch_bytes(1, vocab, k);
        void* single_scratch = nullptr;
        basalt::kernels::LogprobItem* single_out = nullptr;
        check(cudaMalloc(&single_scratch, single_scratch_size), "allocate single scratch");
        check(cudaMalloc(&single_out, (size_t)(k + 1) * sizeof(*single_out)), "allocate single output");
        std::vector<basalt::kernels::LogprobItem> single((size_t)k + 1);
        for (int row = 0; row < rows; ++row) {
            if (!basalt::kernels::logprobs_extract(d_logits + (size_t)row * vocab, 1, vocab,
                    d_chosen + row, k, single_scratch, single_out, nullptr, true)) {
                basalt::log::error("basalt logprobs parity", "single-row launch failed");
                ++failures;
                continue;
            }
            check(cudaMemcpy(single.data(), single_out, single.size() * sizeof(single[0]), cudaMemcpyDeviceToHost),
                  "copy single output");
            for (int i = 0; i <= k; ++i) {
                const auto& a = actual[(size_t)row * (k + 1) + i];
                const auto& b = single[(size_t)i];
                if (a.id != b.id || std::memcmp(&a.logprob, &b.logprob, sizeof(float)) != 0 ||
                    (i == 0 && std::memcmp(&a.entropy_bits, &b.entropy_bits, sizeof(float)) != 0)) {
                    basalt::log::error("basalt logprobs parity", "%s row=%d item=%d differs by window", name, row, i);
                    ++failures;
                    break;
                }
            }
        }
        cudaFree(single_out);
        cudaFree(single_scratch);
    }
    if (power_limit_w > 0) for (bool entropy : {false, true}) {
        cudaEvent_t start, end;
        check(cudaEventCreate(&start), "create start event");
        check(cudaEventCreate(&end), "create end event");
        for (int i = 0; i < 5; ++i)
            if (!basalt::kernels::logprobs_extract(d_logits, rows, vocab, d_chosen, k, d_scratch, d_out, nullptr, entropy))
                std::exit(1);
        check(cudaEventRecord(start), "record start");
        constexpr int iterations = 100;
        for (int i = 0; i < iterations; ++i)
            if (!basalt::kernels::logprobs_extract(d_logits, rows, vocab, d_chosen, k, d_scratch, d_out, nullptr, entropy))
                std::exit(1);
        check(cudaEventRecord(end), "record end");
        check(cudaEventSynchronize(end), "wait for end");
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, end), "elapsed time");
        const double us = ms * 1000.0 / iterations;
        const double gb_s = count * sizeof(float) / (us * 1000.0);
        std::printf("%s rows=%d vocab=%d k=%d entropy=%d power_limit_w=%d %.2f us %.2f GB/s (logits only)\n",
                    name, rows, vocab, k, entropy, power_limit_w, us, gb_s);
        cudaEventDestroy(start);
        cudaEventDestroy(end);
    }
    constexpr double tolerance = 3e-5;
    double max_abs = 0.0, max_rel = 0.0;
    double entropy_abs = 0.0, entropy_rel = 0.0;
    for (int row = 0; row < rows; ++row) {
        double bits;
        const auto expected = reference(logits.data() + (size_t) row * vocab, vocab, chosen[(size_t) row], k, bits);
        if (uniform_large_logits) bits = std::log2((double) vocab);
        const double actual_bits = actual[(size_t) row * (k + 1)].entropy_bits;
        const double diff = std::abs(actual_bits - bits);
        entropy_abs = std::max(entropy_abs, diff);
        entropy_rel = std::max(entropy_rel, diff / std::max(bits, 1e-30));
        if (!std::isfinite(actual_bits) || actual_bits < 0 || diff > tolerance) {
            basalt::log::error("basalt logprobs parity", "%s row=%d entropy_bits=%.9g, expected %.12g\n",
                               name, row, actual_bits, bits);
            ++failures;
        }
        for (int i = 0; i <= k; ++i) {
            const auto& got = actual[(size_t) row * (k + 1) + i];
            const auto& want = expected[(size_t) i];
            const double expected_logprob = uniform_large_logits ? -std::log((double) vocab) : want.logprob;
            const double error = std::abs((double) got.logprob - expected_logprob);
            max_abs = std::max(max_abs, error);
            max_rel = std::max(max_rel, error / std::max(std::abs(expected_logprob), 1e-30));
            if (got.id != want.id || !std::isfinite(got.logprob) ||
                std::abs((double) got.logprob - expected_logprob) > tolerance) {
                if (failures++ == 0) {
                    basalt::log::error("basalt logprobs parity", "%s row=%d item=%d: got (%d, %.9g), expected (%d, %.12g)\n",
                                 name, row, i, got.id, got.logprob, want.id, want.logprob);
                }
            }
        }
    }
    cudaFree(d_scratch);
    cudaFree(d_out);
    cudaFree(d_chosen);
    cudaFree(d_logits);
    std::printf("%-30s %s max_abs=%.9g max_rel=%.9g entropy_max_abs=%.9g entropy_max_rel=%.9g\n",
                name, failures ? "FAIL" : "pass", max_abs, max_rel, entropy_abs, entropy_rel);
    return failures;
}

std::vector<float> fixture_logits(int rows, int vocab, const std::vector<int32_t>& chosen) {
    std::vector<float> logits((size_t) rows * vocab);
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < vocab; ++i) {
            const int selector = (i + row * 11) % 37;
            logits[(size_t) row * vocab + i] = selector == 0 ? 80.0f
                : selector == 1 ? -80.0f
                : (float) ((selector % 9) - 4) * 0.5f;  // Many exact ties exercise ID ordering.
        }
        logits[(size_t) row * vocab + chosen[(size_t) row]] = -79.0f;
    }
    return logits;
}

}  // namespace

int main(int argc, char** argv) {
    int power_limit_w = 0;
    if (argc == 3 && std::strcmp(argv[1], "--power-limit-w") == 0)
        power_limit_w = std::atoi(argv[2]);
    else if (argc != 1) {
        std::printf("usage: logprobs_parity [--power-limit-w W]\n");
        return 1;
    }
    if (argc == 3 && power_limit_w <= 0) return 1;
    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
        basalt::log::error("basalt logprobs parity", "logprobs_parity requires a CUDA device\n");
        return 77;
    }

    int failures = 0;
    // Random logits exercise the full normalization and ordered alternatives.
    std::mt19937 rng(1234);
    std::normal_distribution<float> distribution(0.0f, 4.0f);
    constexpr int random_rows = 3, random_vocab = 8193;
    std::vector<float> random_logits((size_t)random_rows * random_vocab);
    for (auto& value : random_logits) value = distribution(rng);
    failures += run_case("random rows", random_rows, random_vocab, 20, random_logits,
                         std::vector<int32_t>{0, 127, random_vocab - 1});

    // Partial final blocks, multiple rows, ties, and extreme finite values.
    constexpr int partial_rows = 2, partial_vocab = 8193;
    const std::vector<int32_t> partial_chosen{17, 8192};  // chosen tokens are below the top K.
    const auto partial_logits = fixture_logits(partial_rows, partial_vocab, partial_chosen);
    failures += run_case("partial blocks, ties, top 20", partial_rows, partial_vocab, 20,
                         partial_logits, partial_chosen, false, power_limit_w);
    failures += run_case("partial blocks, top 1", partial_rows, partial_vocab, 1,
                         partial_logits, partial_chosen, false, power_limit_w);
    failures += run_case("partial blocks, top 0", partial_rows, partial_vocab, 0,
                         partial_logits, partial_chosen, false, power_limit_w);

    // Zero mass in entire blocks, one deterministic row, and two unequal logits across blocks.
    std::vector<float> sparse(2 * partial_vocab, -std::numeric_limits<float>::infinity());
    sparse[17] = 0.0f;
    sparse[partial_vocab] = -1.0f;
    sparse.back() = 0.0f;
    failures += run_case("masked blocks, top 0", 2, partial_vocab, 0, sparse, partial_chosen);

    // Exercise the full model vocabulary.
    constexpr int model_vocab = 248320;
    const std::vector<int32_t> model_chosen{model_vocab - 1};
    const auto model_logits = fixture_logits(1, model_vocab, model_chosen);
    failures += run_case("model vocabulary, top 20", 1, model_vocab, 20, model_logits, model_chosen, false, power_limit_w);
    failures += run_case("model vocabulary, top 1", 1, model_vocab, 1, model_logits, model_chosen, false, power_limit_w);
    failures += run_case("model vocabulary, top 0", 1, model_vocab, 0, model_logits, model_chosen, false, power_limit_w);
    const std::vector<int32_t> batch_chosen{1, 9, 17, 25, 33, 41, 49, model_vocab - 1};
    const int batch_rows = (int) batch_chosen.size();
    failures += run_case("eight model rows, top 4", batch_rows, model_vocab, 4,
                         fixture_logits(batch_rows, model_vocab, batch_chosen), batch_chosen, false, power_limit_w);

    // Preserve normalization when the maximum logit is large.
    const std::vector<int32_t> uniform_chosen{4096};
    failures += run_case("uniform large logits, top 20", 1, model_vocab, 20,
                         std::vector<float>((size_t) model_vocab, 1.0e20f), uniform_chosen, true);

    // Exercise the maximum supported vocabulary.
    constexpr int max_vocab = 262144;
    const std::vector<int32_t> max_chosen{max_vocab - 1};
    failures += run_case("maximum vocabulary, top 1", 1, max_vocab, 1,
                         fixture_logits(1, max_vocab, max_chosen), max_chosen);

    if (basalt::kernels::logprobs_scratch_bytes(65536, partial_vocab, 0) != 0 ||
        basalt::kernels::logprobs_scratch_bytes(0, partial_vocab, 0) != 0 ||
        basalt::kernels::logprobs_scratch_bytes(1, 0, 0) != 0 ||
        basalt::kernels::logprobs_scratch_bytes(1, partial_vocab, -1) != 0 ||
        basalt::kernels::logprobs_scratch_bytes(1, partial_vocab, 21) != 0 ||
        basalt::kernels::logprobs_scratch_bytes(1, partial_vocab, partial_vocab + 1) != 0 ||
        basalt::kernels::logprobs_scratch_bytes(1, max_vocab + 1, 0) != 0) {
        basalt::log::error("basalt logprobs parity", "invalid dimensions were accepted\n");
        ++failures;
    }
    return failures ? 1 : 0;
}
