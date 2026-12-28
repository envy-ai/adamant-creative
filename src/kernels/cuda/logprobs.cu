#include "basalt/kernels/logprobs.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 128;
constexpr int kPerThread = 32;
constexpr int kSpan = kThreads * kPerThread;
constexpr int kMaxBlocks = 64;
constexpr int kMaxRows = 65535;

__device__ __forceinline__ void take_best(float& score, int& id, float other, int other_id) {
    if (other > score || (other == score && other_id < id)) {
        score = other;
        id = other_id;
    }
}

__device__ __forceinline__ void warp_best(float& score, int& id) {
    for (int step = 16; step > 0; step >>= 1) {
        const float v = __shfl_down_sync(0xffffffffu, score, step);
        const int i = __shfl_down_sync(0xffffffffu, id, step);
        take_best(score, id, v, i);
    }
    score = __shfl_sync(0xffffffffu, score, 0);
    id = __shfl_sync(0xffffffffu, id, 0);
}

__device__ __forceinline__ float warp_max(float x) {
    for (int step = 16; step > 0; step >>= 1) x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, step));
    return __shfl_sync(0xffffffffu, x, 0);
}

__device__ __forceinline__ double warp_sum(double x) {
    for (int step = 16; step > 0; step >>= 1) x += __shfl_down_sync(0xffffffffu, x, step);
    return __shfl_sync(0xffffffffu, x, 0);
}

struct BlockSum {
    float maximum;
    double mass;
    double moment;  // sum(exp(shift) * shift), relative to the block maximum
};

// Blocks share their loads between the stable log-sum-exp and top-K selection.
template<bool Entropy>
__device__ void logprobs_part(int row, int block, int tid, const float* __restrict__ logits, int vocab, int blocks,
                              int k, BlockSum* __restrict__ sums, int2* __restrict__ candidates) {
    const int base = block * kSpan + tid;
    float values[kPerThread];
    float local_max = -INFINITY;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int id = base + kThreads * j;
        const float v = id < vocab ? logits[(size_t) row * vocab + id] : -INFINITY;
        values[j] = v;
        local_max = fmaxf(local_max, v);
    }
    __shared__ float warp_mx[4];
    __shared__ double warp_sm[4], warp_moment[4];
    __shared__ float block_mx;
    __shared__ int chosen_id;
    __shared__ float warp_score[4];
    __shared__ int warp_id[4];
    const int warp = tid >> 5, lane = tid & 31;
    const float mx = warp_max(local_max);
    if (lane == 0) warp_mx[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = warp_mx[0];
        for (int w = 1; w < 4; ++w) m = fmaxf(m, warp_mx[w]);
        block_mx = m;
    }
    __syncthreads();
    double local_sum = 0.0, moment = 0.0;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        if (values[j] == -INFINITY) continue;
        const double shift = (double) values[j] - (double) block_mx;
        const double weight = exp(shift);
        local_sum += weight;
        if constexpr (Entropy) moment += weight * shift;
    }
    const double sm = warp_sum(local_sum);
    if (lane == 0) warp_sm[warp] = sm;
    if constexpr (Entropy) {
        const double m = warp_sum(moment);
        if (lane == 0) warp_moment[warp] = m;
    }
    __syncthreads();
    if (tid == 0) {
        auto& part = sums[(size_t) row * blocks + block];
        part.maximum = block_mx;
        part.mass = warp_sm[0] + warp_sm[1] + warp_sm[2] + warp_sm[3];
        if constexpr (Entropy) part.moment = warp_moment[0] + warp_moment[1] + warp_moment[2] + warp_moment[3];
    }
    __syncthreads();

    for (int rank = 0; rank < k; ++rank) {
        float best = -INFINITY;
        int id = vocab;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) {
            const int candidate_id = base + kThreads * j;
            if (candidate_id < vocab) take_best(best, id, values[j], candidate_id);
        }
        warp_best(best, id);
        if (lane == 0) { warp_score[warp] = best; warp_id[warp] = id; }
        __syncthreads();
        if (tid == 0) {
            float b = warp_score[0];
            int i = warp_id[0];
            for (int w = 1; w < 4; ++w) take_best(b, i, warp_score[w], warp_id[w]);
            chosen_id = i;
            candidates[((size_t) row * blocks + block) * k + rank] = make_int2(i, __float_as_int(b));
        }
        __syncthreads();
        // Comparisons against NaN exclude the selected slot, including a -inf logit.
#pragma unroll
        for (int j = 0; j < kPerThread; ++j)
            if (chosen_id == base + kThreads * j) values[j] = NAN;
        __syncthreads();
    }
}

// One warp combines the block sums and merges the sorted top-K lists.
template<bool Entropy>
__device__ void logprobs_finish(int row, int lane, const float* __restrict__ logits, int vocab, int blocks, int k,
                                const int32_t* __restrict__ chosen, const BlockSum* __restrict__ sums,
                                const int2* __restrict__ candidates, LogprobItem* __restrict__ out) {
    float local_max = -INFINITY;
    for (int b = lane; b < blocks; b += 32)
        local_max = fmaxf(local_max, sums[(size_t) row * blocks + b].maximum);
    const float mx = warp_max(local_max);
    double local_sum = 0.0, mass = 0.0, moment = 0.0;
    for (int b = lane; b < blocks; b += 32) {
        const auto& part = sums[(size_t) row * blocks + b];
        if (part.mass == 0.0) continue;
        const double shift = (double) part.maximum - (double) mx;
        const double scale = exp(shift);
        // Preserve the float block rounding used for log probabilities.
        local_sum += (double) (float) part.mass * scale;
        if constexpr (Entropy) {
            mass += part.mass * scale;
            moment += (part.moment + part.mass * shift) * scale;
        }
    }
    const double log_sum = log(warp_sum(local_sum));
    float bits = 0.0f;
    if constexpr (Entropy) {
        mass = warp_sum(mass);
        moment = warp_sum(moment);
        if (lane == 0) bits = (float) ((log(mass) - moment / mass) / log(2.0));
    }
    const int picked = chosen[row];
    if (lane == 0) {
        const float score = picked >= 0 && picked < vocab ? logits[(size_t) row * vocab + picked] : NAN;
        out[(size_t) row * (k + 1)] = {picked, (float) (((double) score - (double) mx) - log_sum), bits};
    }

    // Each lane owns up to two sorted block lists. The first K elements of a
    // union must occur in the first K elements of one of its constituent lists.
    int cursor[2] = {0, 0};
    float head_score[2] = {-INFINITY, -INFINITY};
    int head_id[2] = {vocab, vocab};
    for (int j = 0; j < 2; ++j) {
        const int b = lane + 32 * j;
        if (b < blocks && k > 0) {
            const int2 p = candidates[((size_t) row * blocks + b) * k];
            head_id[j] = p.x;
            head_score[j] = __int_as_float(p.y);
        }
    }
    for (int rank = 0; rank < k; ++rank) {
        float score = head_score[0];
        int id = head_id[0];
        take_best(score, id, head_score[1], head_id[1]);
        warp_best(score, id);
        if (lane == 0) out[(size_t) row * (k + 1) + rank + 1] = {id, (float) (((double) score - (double) mx) - log_sum), 0.0f};
        for (int j = 0; j < 2; ++j) {
            const int b = lane + 32 * j;
            if (b >= blocks || head_id[j] != id) continue;
            if (++cursor[j] < k) {
                const int2 p = candidates[((size_t) row * blocks + b) * k + cursor[j]];
                head_id[j] = p.x;
                head_score[j] = __int_as_float(p.y);
            } else {
                head_id[j] = vocab;
                head_score[j] = -INFINITY;
            }
        }
    }
}

template<bool Entropy>
__global__ void logprobs_part_kernel(const float* logits, int vocab, int blocks, int k, BlockSum* sums,
                                      int2* candidates) {
    logprobs_part<Entropy>(blockIdx.y, blockIdx.x, threadIdx.x, logits, vocab, blocks, k, sums, candidates);
}

template<bool Entropy>
__global__ void logprobs_finish_kernel(const float* logits, int vocab, int blocks, int k, const int32_t* chosen,
                                        const BlockSum* sums, const int2* candidates, LogprobItem* out) {
    logprobs_finish<Entropy>(blockIdx.x, threadIdx.x, logits, vocab, blocks, k, chosen, sums, candidates, out);
}

}  // namespace

size_t logprobs_scratch_bytes(int rows, int vocab, int top_k) {
    if (rows < 1 || rows > kMaxRows || vocab < 1 || vocab > kSpan * kMaxBlocks || top_k < 0 ||
        top_k > kLogprobsMaxTop || top_k > vocab) return 0;
    const size_t blocks = ((size_t) vocab + kSpan - 1) / kSpan;
    return (size_t) rows * blocks * (sizeof(BlockSum) + (size_t) top_k * sizeof(int2));
}

bool logprobs_extract(const float* logits, int rows, int vocab, const int32_t* chosen,
                      int top_k, void* scratch, LogprobItem* out, void* stream, bool entropy) {
    if (!logits || !chosen || !scratch || !out || !logprobs_scratch_bytes(rows, vocab, top_k)) return false;
    const int blocks = (vocab + kSpan - 1) / kSpan;
    auto* sums = static_cast<BlockSum*>(scratch);
    auto* candidates = reinterpret_cast<int2*>(sums + (size_t) rows * blocks);
    auto launch = [&]<bool Entropy>() {
        logprobs_part_kernel<Entropy><<<dim3(blocks, rows), kThreads, 0, (cudaStream_t) stream>>>(
            logits, vocab, blocks, top_k, sums, candidates);
        if (cudaPeekAtLastError() != cudaSuccess) return false;
        logprobs_finish_kernel<Entropy><<<rows, 32, 0, (cudaStream_t) stream>>>(
            logits, vocab, blocks, top_k, chosen, sums, candidates, out);
        return cudaPeekAtLastError() == cudaSuccess;
    };
    return entropy ? launch.operator()<true>() : launch.operator()<false>();
}

}  // namespace basalt::kernels
