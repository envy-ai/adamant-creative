#include "basalt/models/qwen4exp/lora.hpp"
#include "basalt/models/qwen4exp/lora_quant.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

namespace basalt::qfn_lora {
namespace {
bool check(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("LoRA merge: ") + cudaGetErrorString(rc);
    return false;
}

struct Factors {
    std::vector<float> data;
    int cols, rows, count;
    float scale;
    bool read(const Pair& p, int experts, std::string& err, const float* host = nullptr) {
        cols = p.in;
        rows = p.out;
        count = experts;
        scale = p.scale;
        data.resize(size_t(cols + rows) * 8 * count);
        if (host) {
            std::copy_n(host, data.size(), data.begin());
            return true;
        }
        // The loader places B immediately after all the A matrices.
        return check(cudaMemcpy(data.data(), p.a, data.size() * sizeof(float), cudaMemcpyDeviceToHost), err);
    }
    bool apply(int e, int first, int end, int type, uint8_t* w, size_t stride,
               std::vector<float>& delta, QuantLoraStats& stats) const {
        const float* a = data.data() + size_t(e) * 8 * cols;
        const float* b = data.data() + size_t(count) * 8 * cols + size_t(e) * 8 * rows;
        delta.resize(cols);
        for (int i = first; i < end; ++i, w += stride) {
            std::fill(delta.begin(), delta.end(), 0.f);
            for (int k = 0; k < 8; ++k) {
                const float c = scale * b[i * 8 + k];
                for (int j = 0; j < cols; ++j) delta[j] += c * a[k * cols + j];
            }
            for (float x : delta) if (!std::isfinite(x)) return false;
            merge_quant_lora_row(type, w, cols, delta.data(), &stats);
        }
        return true;
    }
};

template<class F>
bool parallel_merge(int count, QuantLoraStats& total, std::string& err, F fn) {
    const unsigned n = std::min<unsigned>(count, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<QuantLoraStats> stats(n);
    std::atomic<int> next{0};
    std::atomic<bool> failed{false};
    {
        std::vector<std::jthread> threads;
        for (unsigned t = 0; t < n; ++t) threads.emplace_back([&, t] {
            std::vector<float> delta;
            while (!failed) {
                const int i = next++;
                if (i >= count) break;
                if (!fn(i, delta, stats[t])) failed = true;
            }
        });
    }
    if (failed) { err = "LoRA merge: missing expert or nonfinite update"; return false; }
    for (auto& a : stats) {
        total.requested_sq += a.requested_sq;
        total.residual_sq += a.residual_sq;
        total.applied_sq += a.applied_sq;
    }
    return true;
}
void report(const char* group, const QuantLoraStats& s) {
    if (s.requested_sq > 0)
        log::warn("basalt lora", "lossy private RAM merge, %s: residual squared error %.4f%% of unmerged delta",
                  group, 100. * s.residual_sq / s.requested_sq);
}

bool projection(const Pair& p, void* device, int type, QuantLoraStats& total, std::string& err) {
    const size_t stride = kernels::iq_row_bytes(type, p.in);
    if (!device || !stride || !quant_lora_supported(type)) {
        err = "LoRA merge: unsupported native projection type " + std::to_string(type);
        return false;
    }
    Factors f;
    std::vector<uint8_t> w(stride * p.out);
    if (!f.read(p, 1, err) || !check(cudaMemcpy(w.data(), device, w.size(), cudaMemcpyDeviceToHost), err))
        return false;
    if (!parallel_merge((p.out + 63) / 64, total, err, [&](int i, auto& delta, auto& stats) {
            return f.apply(0, i * 64, std::min(p.out, (i + 1) * 64), type,
                           w.data() + stride * (i * 64), stride, delta, stats);
        })) return false;
    return check(cudaMemcpy(device, w.data(), w.size(), cudaMemcpyHostToDevice), err);
}
} // namespace

bool Adapter::merge_dense(const core::WeightTable& wt, std::string& err) {
    QuantLoraStats total;
    for (int l = 0; l < 48; ++l) {
        const auto& a = layers[l];
        auto put = [&](const char* name, const Pair& p) {
            const auto key = "blk." + std::to_string(l) + "." + name + ".weight";
            const auto* w = wt.find(key);
            if (!w || w->ne0 != p.in || w->ne1 != p.out) { err = "LoRA merge: " + key; return false; }
            if (!w->quantized() && w->data && w->bytes == uint64_t(p.in) * p.out * 2) {
                p.merge((void*) w->data);
                return check(cudaDeviceSynchronize(), err);
            }
            if (!w->native_data || !projection(p, (void*) w->native_data, w->native_type, total, err)) {
                err = "LoRA merge " + key + ": " + err;
                return false;
            }
            return true;
        };
        if (l % 4 == 3) {
            if (!put("attn_q", a.q) || !put("attn_k", a.k) || !put("attn_v", a.v) ||
                !put("attn_output", a.o)) return false;
        } else if (!put("attn_qkv", a.q) || !put("attn_gate", a.v) || !put("ssm_out", a.o)) return false;
        if (!put("ffn_gate_shexp", a.gate) || !put("ffn_up_shexp", a.up) || !put("ffn_down_shexp", a.down))
            return false;
        if (l == 1 && (!put("ple_key", a.ple_key) || !put("ple_value", a.ple_value))) return false;
    }
    report("dense", total);
    return true;
}

bool Adapter::merge_head(void* weights, int type, std::string& err) {
    QuantLoraStats total;
    if (!projection(head, weights, type, total, err)) return false;
    report("output", total);
    return true;
}

bool Adapter::merge_experts(core::ExpertSource& src, std::string& err, core::ExpertCache* cache) {
    if (layerwise != (cache != nullptr)) {
        err = "LoRA merge: missing placement";
        return false;
    }
    const auto& layout = kernels::cpu::expert_layout();
    if (!layout.native || layout.n_layers != 48 || layout.n_expert != 512) {
        err = "LoRA merge requires the full native Flash-Next layout";
        return false;
    }
    QuantLoraStats total;
    Factors gu, down;
    for (int l = 0; l < 48; ++l) {
        const auto& f = layout.fmt[l];
        if (f.tail || f.n_embd != 2560 || f.n_ff != 640 || !quant_lora_supported(f.gu_type) ||
            !quant_lora_supported(f.up_type) || !quant_lora_supported(f.d_type)) {
            err = "LoRA merge: unsupported expert layout at layer " + std::to_string(l);
            return false;
        }
        const auto& layer = layers[l];
        if (layerwise && (!layer.host_gu_experts.a || !layer.host_down_experts.a)) {
            err = "LoRA merge: missing host factors";
            return false;
        }
        if (!gu.read(layer.gu_experts, 512, err, layer.host_gu_experts.a) ||
            !down.read(layer.down_experts, 512, err, layer.host_down_experts.a)) return false;
        // Every blob is merged once. A device-only expert needs scratch just for this layer.
        uint8_t* rows[512];
        size_t missing = 0;
        for (int e = 0; e < 512; ++e) {
            rows[e] = const_cast<uint8_t*>(src.resident_blob(l, e));
            missing += !rows[e];
        }
        std::vector<uint8_t> scratch(missing * f.bytes);
        size_t at = 0;
        for (int e = 0; e < 512; ++e) {
            if (rows[e]) continue;
            const int slot = cache ? cache->slot_of(l, e) : -1;
            if (slot < 0) { err = "LoRA merge: unowned expert"; return false; }
            rows[e] = scratch.data() + at;
            at += f.bytes;
            if (!check(cudaMemcpy(rows[e], cache->device_slot(slot), f.bytes, cudaMemcpyDeviceToHost), err)) return false;
        }
        if (!parallel_merge(512, total, err, [&](int e, auto& delta, auto& stats) {
            auto* w = rows[e];
            return w && gu.apply(e, 0, 640, f.gu_type, w, f.gu_row, delta, stats) &&
                gu.apply(e, 640, 1280, f.up_type, w + f.up_off, f.up_row, delta, stats) &&
                down.apply(e, 0, 2560, f.d_type, w + f.down_off, f.d_row, delta, stats);
        })) return false;
        if (cache) {
            bool verified = false;
            for (int e = 0; e < 512; ++e) {
                const int slot = cache->slot_of(l, e);
                if (slot < 0) continue;
                if (!check(cudaMemcpy(cache->device_slot(slot), rows[e], f.bytes, cudaMemcpyHostToDevice), err)) return false;
                if (!verified && !cache->verify_slot(slot, rows[e], err, (int64_t) f.bytes)) return false;
                verified = true;
            }
        }
    }
    report("routed experts", total);
    if (storage && !check(cudaFree(storage), err)) return false;
    if (layerwise) {
        for (auto& layer : layers) {
            layer.host_gu_experts = {};
            layer.host_down_experts = {};
        }
        host_file.reset();
    }
    storage = nullptr;
    merged = true;
    return true;
}
} // namespace basalt::qfn_lora
