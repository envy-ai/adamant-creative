#include "basalt/models/qwen4exp/lora.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/log.hpp"
#include <cuda_runtime.h>
#include <cstring>
#include <vector>
#include <algorithm>
#include <utility>

namespace basalt::qfn_lora {
Adapter::~Adapter() {
    if (current == this) current = nullptr;
    if (storage) cudaFree(storage);
}

bool Adapter::load(const std::string& path, float scale, const core::WeightTable& wt, std::string& err) {
    auto file = platform::MappedFile::open_ro(path, &err);
    if (!file) return false;
    constexpr size_t elements = 1429429632ull, count = 857, scratch = 8 * 80;
    if (file->size() != 8 + count * 8 + elements * 4 || std::memcmp(file->data(), "QFNLORA1", 8)) {
        err = "expected a full QFNLORA1 adapter from pack_qfn_lora.py";
        return false;
    }
    auto check = [&](cudaError_t e) {
        if (e == cudaSuccess) return true;
        err = std::string("LoRA: ") + cudaGetErrorString(e);
        return false;
    };
    if (scale != 0 && !check(cudaMalloc(&storage, (elements + count * scratch) * sizeof(float)))) return false;
    size_t offset = 8, used = 0, idx = 0;
    std::string prefix;
    enum class Axis { none, qkv, z, heads, output };
    auto read = [&](Pair& p, int in, int out, int experts = 1, Axis axis = Axis::none,
                    Layer::HostPair* host = nullptr) {
        uint32_t shape[2];
        const size_t a = size_t(in) * 8 * experts, n = a + size_t(out) * 8 * experts;
        if (used + n > elements || idx >= count) { err = "LoRA bounds"; return false; }
        std::memcpy(shape, file->data() + offset, 8);
        offset += 8;
        if (shape[0] != unsigned(in) || shape[1] != unsigned(out)) {
            err = "LoRA shape at pair " + std::to_string(idx) + " in " + prefix;
            return false;
        }
        if (storage) {
            p = {storage + used, storage + used + a, in, out, 2.0f * scale, storage + elements + idx * scratch};
            const auto* data = reinterpret_cast<const float*>(file->data() + offset);
            if (host && (!merge_requested || layerwise)) *host = {data, data + a};
            std::vector<float> tiled;
            if (axis != Axis::none) {
                // Training groups three value heads per key. Native recurrence uses key = head % 16.
                // Only V is permuted in QKV. The output consumes this axis on A's columns.
                tiled.assign(data, data + n);
                const size_t start = axis == Axis::output ? 0 : a + (axis == Axis::qkv ? 4096 * 8 : 0);
                const int block = axis == Axis::heads ? 8 : axis == Axis::output ? 128 : 128 * 8;
                for (int row = 0; row < (axis == Axis::output ? 8 : 1); ++row)
                    for (int h = 0; h < 48; ++h) {
                        const int grouped = (h % 16) * 3 + h / 16;
                        std::copy_n(data + start + (row * 48 + grouped) * block, block,
                                    tiled.data() + start + (row * 48 + h) * block);
                    }
                data = tiled.data();
            }
            if (!check(cudaMemcpy(storage + used, data, n * 4, cudaMemcpyHostToDevice))) return false;
        }
        ++idx;
        offset += n * 4;
        used += n;
        return true;
    };
    auto merge = [&](const std::string& name, int in, int out, Axis axis = Axis::none) {
        Pair p;
        if (!read(p, in, out, 1, axis)) return false;
        if (!storage) return true;
        const auto* w = wt.find(prefix + name + ".weight");
        if (!w || !w->data || w->ne0 != in || (w->ne1 != out && !(out == 1 && w->ne1 == 0)) ||
             w->bytes != uint64_t(in) * out * 2) {
            err = "LoRA requires BF16 " + prefix + name + ".weight";
            return false;
        }
        p.merge((void*) w->data);
        return true;
    };
    for (int l = 0; l < 48; ++l) {
        prefix = "blk." + std::to_string(l) + ".";
        Layer& p = layers[l];
        if (l % 4 == 3) {
            if (!read(p.q, 2560, 12288) || !read(p.k, 2560, 512) || !read(p.v, 2560, 512) ||
                !read(p.o, 6144, 2560)) return false;
        } else {
            if (!read(p.q, 2560, 10240, 1, Axis::qkv) || !read(p.v, 2560, 6144, 1, Axis::z) ||
                !read(p.o, 6144, 2560, 1, Axis::output) ||
                !merge("ssm_alpha", 2560, 48, Axis::heads) || !merge("ssm_beta", 2560, 48, Axis::heads)) return false;
        }
        if (!read(p.gate, 2560, 640) || !read(p.up, 2560, 640) || !read(p.down, 640, 2560) ||
            !merge("ffn_gate_inp", 2560, 512) || !merge("ffn_gate_inp_shexp", 2560, 1) ||
            !read(p.gu_experts, 2560, 1280, 512, Axis::none, &p.host_gu_experts) ||
            !read(p.down_experts, 640, 2560, 512, Axis::none, &p.host_down_experts)) return false;
        for (std::string block : {"hc_attn_", "hc_ffn_"}) {
            if (!merge(block + "down", 10240, 320) || !merge(block + "up", 320, 10240) ||
                !merge(block + "inject", 10240, 4)) return false;
        }
        if (l == 1 && (!read(p.ple_key, 2560, 10240) || !read(p.ple_value, 2560, 2560))) return false;
    }
    prefix.clear();
    if (!merge("output_hc_down", 10240, 320) || !merge("output_hc_up", 320, 10240) ||
        !read(head, 2560, 248320)) return false;
    if (idx != count || offset != file->size()) { err = "LoRA incomplete"; return false; }
    if (!check(cudaDeviceSynchronize())) return false;
    if (storage) {
        if (!merge_requested || layerwise) host_file = std::move(*file);
        current = this;
    }
    log::info("basalt lora", "%zu pairs, rank 8, alpha 16, scale %.6g, %s", idx, scale, path.c_str());
    return true;
}
}  // namespace basalt::qfn_lora
