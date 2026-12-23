#include "models/hy4flash/prompt_experts.hpp"
#include "models/hy4flash/decode_experts.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/swiglu.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::hy4flash {
namespace {
namespace mmq = basalt::prefill::mmq;
constexpr int kStageExperts = 24;
constexpr int kLaunchRows = 4096;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("hy4 prompt experts: ") + what + ": " +
                                                        cudaGetErrorString(status));
}

// MMQ advances the weight pointer in whole blocks of each matrix's type.
size_t expert_stride(const ExpertLayer& el) {
    const size_t unit = std::lcm(size_t(16), std::lcm(ggml_type_size((ggml_type)el.gu_type),
                                                    ggml_type_size((ggml_type)el.d_type)));
    return (el.blob_bytes + unit - 1) / unit * unit;
}

struct StageLayout {
    size_t blobs, tok, dst, bounds;
};
struct Layout {
    size_t total = 0, blob_bytes = 0;
    int experts = 0, rows = 0;
    size_t xq, hq, gu, h;
    std::array<StageLayout, 2> stage;

    size_t take(size_t bytes) {
        const size_t p = total;
        total += (bytes + 255) & ~size_t(255);
        return p;
    }
};

Layout layout(const Hy4Model& m, int max_rows) {
    Layout p{};
    if (!mmq::built() || max_rows <= 0) return p;
    const Geometry& g = m.geo();
    const int L = g.n_latent, F = g.n_ff_exp;
    if (L % 512 || F % 512) return {};
    size_t stride = 0;
    for (int l = g.n_dense; l < g.n_layers; ++l) {
        const ExpertLayer& el = m.pack().experts[l];
        if (!el.present || el.gu_type == GGML_TYPE_NVFP4 || el.d_type == GGML_TYPE_NVFP4 ||
            !mmq::fits(el.gu_type, 2 * F) || !mmq::fits(el.d_type, L)) return {};
        const auto lay = kernels::native_expert_layout(el.gu_type, el.d_type, L, F);
        if (lay.bytes != el.blob_bytes) return {};
        stride = std::max(stride, expert_stride(el));
    }
    p.experts = std::min(kStageExperts, g.n_expert);
    p.rows = (int)std::min<int64_t>((int64_t)max_rows * g.n_used, kLaunchRows);
    p.blob_bytes = stride * p.experts;
    p.xq = p.take(mmq::q8_bytes(p.rows, L));
    p.hq = p.take(mmq::q8_bytes(p.rows, F));
    p.gu = p.take((size_t)p.rows * 2 * F * sizeof(float));
    p.h = p.take((size_t)p.rows * F * sizeof(float));
    for (StageLayout& b : p.stage) {
        b.blobs = p.take(p.blob_bytes);
        b.tok = p.take((size_t)p.rows * sizeof(int32_t));
        b.dst = p.take((size_t)(p.rows + 128) * sizeof(int32_t));  // Last tile reads a full destination map.
        b.bounds = p.take((size_t)(p.experts + 1) * sizeof(int32_t));
    }
    return p;
}

enum class Tier { Device, Pinned, Pageable, File };
struct Source {
    int expert;
    const uint8_t* ptr;
    Tier tier;
    bool borrowed = false;
};
struct Stage {
    uint8_t *dev = nullptr, *host = nullptr;
    int32_t *tok = nullptr, *dst = nullptr, *bounds = nullptr;
    int32_t *host_tok = nullptr, *host_dst = nullptr, *host_bounds = nullptr;
    cudaEvent_t copied = nullptr, done = nullptr;
    bool pending = false;
};
}  // namespace

struct PromptExperts::Impl {
    Hy4Model& m;
    const Geometry& g;
    const Layout p;
    const int max_rows, first_loan;
    const uint8_t* backup;
    DecodeExperts* decode;
    cudaStream_t stream, copy = nullptr;
    mmq::Context ctx;
    bool relay = true;
    std::array<Stage, 2> stage;
    void *xq, *hq;
    float *gu, *h;
    std::vector<int32_t> host_ids, offsets, pairs;
    std::vector<Source> sources;
    unsigned next = 0;

    Impl(Hy4Model& model, int cap, uint8_t* workspace, cudaStream_t st, int loan, const uint8_t* saved, DecodeExperts* predictor)
        : m(model), g(m.geo()), p(layout(m, cap)), max_rows(cap), first_loan(loan), backup(saved), decode(predictor), stream(st) {
        if (!p.total || !workspace || (uintptr_t)workspace % 256)
            throw std::runtime_error("invalid Hy4 prompt expert workspace");
        if (first_loan >= 0 && first_loan < m.cache().full_slots() && !backup)
            throw std::runtime_error("missing Hy4 prompt expert backup");
        xq = workspace + p.xq;
        hq = workspace + p.hq;
        gu = reinterpret_cast<float*>(workspace + p.gu);
        h = reinterpret_cast<float*>(workspace + p.h);
        host_ids.resize((size_t)cap * g.n_used);
        pairs.resize(host_ids.size());
        offsets.resize((size_t)g.n_expert + 1);
        sources.reserve(g.n_expert);
        relay = !m.ram_pinned() || m.cache().per_layer_admission();
        try {
            // Pinned host buffers let the copy engine run independently of expert products.
            check(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "creating copy stream");
            for (int i = 0; i < 2; ++i) {
                Stage& b = stage[i];
                const StageLayout& l = p.stage[i];
                b.dev = workspace + l.blobs;
                b.tok = reinterpret_cast<int32_t*>(workspace + l.tok);
                b.dst = reinterpret_cast<int32_t*>(workspace + l.dst);
                b.bounds = reinterpret_cast<int32_t*>(workspace + l.bounds);
                const size_t host_start = relay ? l.blobs : l.tok;
                const size_t host_bytes = l.bounds - host_start + (size_t)(p.experts + 1) * sizeof(int32_t);
                check(cudaHostAlloc(reinterpret_cast<void**>(&b.host), host_bytes, cudaHostAllocDefault), "allocating host stage");
                b.host_tok = reinterpret_cast<int32_t*>(b.host + (l.tok - host_start));
                b.host_dst = reinterpret_cast<int32_t*>(b.host + (l.dst - host_start));
                b.host_bounds = reinterpret_cast<int32_t*>(b.host + (l.bounds - host_start));
                check(cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming), "creating copy event");
                check(cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming), "creating product event");
            }
            std::vector<std::pair<int, int>> loaded;
            auto load = [&](int type, int rows) {
                const auto product = std::make_pair(type, rows);
                if (std::find(loaded.begin(), loaded.end(), product) == loaded.end()) {
                    mmq::load(type, rows);
                    loaded.push_back(product);
                }
            };
            for (int l = g.n_dense; l < g.n_layers; ++l) {
                const auto& el = m.pack().experts[l];
                load(el.gu_type, 2 * g.n_ff_exp);
                load(el.d_type, g.n_latent);
            }
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }

    void release() noexcept {
        // Both queues can hold references to the stage, borrowed device workspace, or backup.
        if (copy) cudaStreamSynchronize(copy);
        cudaStreamSynchronize(stream);
        for (Stage& b : stage) {
            if (b.done) cudaEventDestroy(b.done);
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.host) cudaFreeHost(b.host);
        }
        if (copy) cudaStreamDestroy(copy);
    }

    Source source(int layer, int e) {
        auto& cache = m.cache();
        const int slot = cache.slot_of(layer, e);
        if (slot >= 0) {
            const uint8_t* dev = cache.device_slot(slot);
            if (first_loan < 0 || slot < first_loan) return {e, dev, Tier::Device};
            const auto offset = dev - cache.device_slot(first_loan);
            return {e, backup + offset, Tier::Pinned, true};
        }
        const bool file = !m.resident(layer, e);
        if (file) m.advise(layer, e);
        const Tier tier = file ? Tier::File : m.pinned(layer, e) ? Tier::Pinned : Tier::Pageable;
        return {e, m.expert(layer, e), tier};
    }

    void group(int layer, int rows, const int32_t* ids) {
        const int routes = rows * g.n_used;
        check(cudaMemcpyAsync(host_ids.data(), ids, (size_t)routes * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
              "reading routes");
        check(cudaStreamSynchronize(stream), "waiting for routes");
        std::fill(offsets.begin(), offsets.end(), 0);
        for (int i = 0; i < routes; ++i) {
            const int e = host_ids[i];
            if (e < 0 || e >= g.n_expert) throw std::runtime_error("invalid Hy4 router selection");
            ++offsets[e + 1];
        }
        if (decode) decode->observe_prompt(layer,host_ids.data(),rows);
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        auto cursor = offsets;
        for (int i = 0; i < routes; ++i) pairs[cursor[host_ids[i]]++] = i;
        sources.clear();
        for (int e = 0; e < g.n_expert; ++e)
            if (offsets[e + 1] > offsets[e]) sources.push_back(source(layer, e));
        // Put VRAM first while file reads advised above become available.
        std::stable_sort(sources.begin(), sources.end(), [](const Source& a, const Source& b) {
            // A temporary workspace loan must not change expert grouping or stream-K reductions.
            return (a.borrowed?Tier::Device:a.tier) < (b.borrowed?Tier::Device:b.tier);
        });
    }

    void run(int layer, int rows, const float* lat, const int32_t* ids, float* parts) {
        if (rows <= 0 || rows > max_rows || layer < g.n_dense || layer >= g.n_layers)
            throw std::runtime_error("invalid Hy4 prompt expert geometry");
        group(layer, rows, ids);
        const auto& el = m.pack().experts[layer];
        const int L = g.n_latent, F = g.n_ff_exp;
        const auto lay = kernels::native_expert_layout(el.gu_type, el.d_type, L, F);
        const size_t stride = expert_stride(el);
        size_t at = 0;
        int pos = offsets[sources.front().expert];
        while (at < sources.size()) {
            Stage& b = stage[next++ & 1];
            if (b.pending) {
                check(cudaEventSynchronize(b.copied), "waiting for host stage");
                check(cudaStreamWaitEvent(copy, b.done, 0), "waiting for device stage");
            }
            int nb = 0, nr = 0, max_nr = 0;
            b.host_bounds[0] = 0;
            while (at + (size_t)nb < sources.size() && nb < p.experts) {
                const Source& s = sources[at + nb];
                const int begin = nb == 0 ? pos : offsets[s.expert];
                const int avail = offsets[s.expert + 1] - begin;
                if (nb > 0 && nr + avail > p.rows) break;
                const int n = std::min(avail, p.rows - nr);
                for (int i = 0; i < n; ++i) {
                    const int pair = pairs[begin + i];
                    b.host_tok[nr + i] = pair / g.n_used;
                    b.host_dst[nr + i] = pair;
                }
                if (s.tier < Tier::Pageable) {
                    const auto kind = s.tier == Tier::Device ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
                    check(cudaMemcpyAsync(b.dev + stride * nb, s.ptr, el.blob_bytes, kind, copy), "staging resident expert");
                } else {
                    if (!relay) throw std::runtime_error("missing Hy4 prompt expert relay");
                    std::memcpy(b.host + stride * nb, s.ptr, el.blob_bytes);
                }
                nr += n;
                max_nr = std::max(max_nr, n);
                b.host_bounds[++nb] = nr;
                // Rare oversized expert groups continue in the next launch.
                if (n < avail) break;
            }
            // Submit the pageable and file experts together, from the pinned relay.
            int host_begin = 0;
            while (host_begin < nb && sources[at + host_begin].tier < Tier::Pageable) ++host_begin;
            if (host_begin < nb) {
                const size_t bytes = stride * (nb - host_begin - 1) + el.blob_bytes;
                check(cudaMemcpyAsync(b.dev + stride * host_begin, b.host + stride * host_begin, bytes,
                                      cudaMemcpyHostToDevice, copy), "staging host experts");
            }
            check(cudaMemcpyAsync(b.tok, b.host_tok, (size_t)nr * sizeof(int32_t), cudaMemcpyHostToDevice, copy), "staging row IDs");
            check(cudaMemcpyAsync(b.dst, b.host_dst, (size_t)nr * sizeof(int32_t), cudaMemcpyHostToDevice, copy), "staging row destinations");
            check(cudaMemcpyAsync(b.bounds, b.host_bounds, (size_t)(nb + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, copy), "staging bounds");
            check(cudaEventRecord(b.copied, copy), "recording copied stage");
            check(cudaStreamWaitEvent(stream, b.copied, 0), "waiting for copied stage");

            mmq::quantize(lat, b.tok, xq, el.gu_type, L, L, nr, stream);
            mmq::Product a;
            a.w = b.dev; a.type = el.gu_type; a.w_rows = 2 * F; a.w_cols = L;
            a.expert_bytes = stride; a.n = nb; a.xq = xq; a.bounds = b.bounds;
            a.total_rows = nr; a.max_rows = max_nr; a.dst = gu; a.ld_dst = 2 * F;
            ctx.run(a, stream);
            if (g.clamp_exp[layer] > 0.f)
                prefill::swiglu_split_clamped(gu, h, nr, F, g.clamp_exp[layer], stream);
            else
                mmq::swiglu(gu, h, nr, F, false, stream);
            mmq::quantize(h, nullptr, hq, el.d_type, F, F, nr, stream);
            mmq::Product d = a;
            d.w = b.dev + lay.down_off; d.type = el.d_type; d.w_rows = L; d.w_cols = F;
            d.xq = hq; d.ids = b.dst; d.dst = parts; d.ld_dst = L;
            ctx.run(d, stream);
            check(cudaEventRecord(b.done, stream), "recording completed stage");
            b.pending = true;

            const int last = sources[at + nb - 1].expert;
            const int begin = nb == 1 ? pos : offsets[last];
            pos = begin + b.host_bounds[nb] - b.host_bounds[nb - 1];
            at += nb;
            if (pos < offsets[last + 1]) --at;
            else if (at < sources.size()) pos = offsets[sources[at].expert];
        }
    }
};

size_t PromptExperts::bytes(const Hy4Model& m, int max_rows) { return layout(m, max_rows).total; }

PromptExperts::PromptExperts(Hy4Model& m, int max_rows, uint8_t* workspace, cudaStream_t stream,
                             int first_loan, const uint8_t* backup, DecodeExperts* decode)
    : impl_(std::make_unique<Impl>(m, max_rows, workspace, stream, first_loan, backup, decode)) {}
PromptExperts::~PromptExperts() = default;
void PromptExperts::run(int layer, int rows, const float* lat, const int32_t* ids, float* parts) {
    impl_->run(layer, rows, lat, ids, parts);
}

}  // namespace basalt::models::hy4flash
