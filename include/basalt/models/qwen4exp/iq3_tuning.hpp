#pragma once

#include "basalt/platform/cpu.hpp"
#include "basalt/cuda_target.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <vector>

namespace basalt::models::qwen4exp::iq3 {

struct Setup {
    platform::CpuDomains cpu;
    int major = 0, minor = 0;
    unsigned pci_id = 0;
    uint64_t vram = 0;
    double quota = 0;
    bool single_device = false, single_sequence = false, standard_routing = false, layout = false;
};

inline const char* mismatch(const Setup& s) {
    if (!s.single_device) return "device count or split";
    if (!s.single_sequence) return "sequence mode";
    if (!s.standard_routing) return "routing";
    if (!s.layout) return "expert layout or KV";
    if (!cuda_target::supports(s.major, s.minor) || (s.pci_id & 0xffffu) != 0x10de ||
        !(s.pci_id >> 16) || !s.vram) return "GPU";
    return nullptr;
}

// Yielding needs a full SMT pool. Placement additionally needs interchangeable L3 groups.
inline const char* cpu_mismatch(const Setup& s, bool placement) {
    if (const char* reason = mismatch(s)) return reason;
    const auto& cpu = s.cpu;
    if (cpu.brand.rfind("AMD Ryzen ", 0) != 0 || (cpu.family != 25 && cpu.family != 26) ||
        !cpu.model || cpu.model > 255) return "CPU";
    const size_t n = cpu.l3.size();
    if (n != 1 && n != 2 && n != 4) return "L3 count";
    if (placement && n == 1) return "single L3";
    if (n != cpu.l3_kib.size()) return "L3 size unknown";
    const size_t width = cpu.l3.front().size();
    if (width != 6 && width != 8) return "L3 width";
    if (cpu.logical != (int) (2 * n * width) || !std::isfinite(s.quota) || s.quota < 0 ||
        (s.quota > 0 && s.quota < cpu.logical)) return "CPU availability";
    std::set<int> seen;
    for (size_t i = 0; i < n; ++i) {
        if (cpu.l3[i].size() != width || cpu.l3_kib[i] < 32768 ||
            (placement && cpu.l3_kib[i] != cpu.l3_kib.front())) return "L3 capacity";
        for (int id : cpu.l3[i])
            if (id < 0 || !seen.insert(id).second) return "L3 membership";
    }
    return nullptr;
}

// Match the selected PCI device and check actual memory separately.
inline bool prompt_gpu(const Setup& s) {
    if (mismatch(s) || s.vram < (22ull << 30)) return false;
    switch (s.pci_id >> 16) {
        case 0x2203: case 0x2204: case 0x2230: case 0x2231: case 0x2235: case 0x2236:
        case 0x2684: case 0x2685: case 0x26b1: case 0x26b2: case 0x26b3: case 0x26b5:
        case 0x26b9: case 0x26ba: case 0x27b1: case 0x27b8:
            return true;
        default: return false;
    }
}

template<class Formats>
bool matches_formats(const Formats& formats) {
    if (formats.size() != 48) return false;
    std::array<int, 43> gate{}, down{};
    for (const auto& f : formats) {
        if (f.gu_type < 0 || f.gu_type > 42 || f.d_type < 0 || f.d_type > 42 ||
            (f.up_type >= 0 && f.gu_type != f.up_type)) return false;
        ++gate[(size_t) f.gu_type];
        ++down[(size_t) f.d_type];
    }
    return gate[22] == 20 && gate[18] == 17 && gate[21] == 10 && gate[23] == 1 &&
           down[20] == 39 && down[42] == 9;
}

inline std::vector<std::vector<int>> worker_masks(const Setup& s, int workers, bool overridden) {
    if (overridden || cpu_mismatch(s, true) || workers != s.cpu.logical / 2 - 1) return {};
    auto groups = s.cpu.l3;
    groups[0].erase(groups[0].begin());   // leave a physical core outside the worker masks
    std::vector<std::vector<int>> masks;
    for (int i = 0; i < workers; ++i) masks.push_back(groups[(i + 1) % groups.size()]);
    return masks;
}

// A periodic cut requested at the exact generation prefix can replace automatic chat cuts.
inline bool exact_prefix(int64_t n, int64_t interval, int64_t resume, int64_t pin) {
    return n > 1 && interval == n - 1 && resume == 0 && (pin == 0 || pin == n - 1);
}

struct Prompt {
    double requested = 0, link_gbps = 0;
    bool merged = false, automatic = false;
    uint64_t ram_budget = 0, free_vram = 0, reserve = 0;
    int64_t ceiling = 0;
};

inline int64_t prompt_limit(const Setup& s, const Prompt& p) {
    if ((p.requested != 16384 && p.requested != 32768) || !p.merged || !p.automatic ||
        !std::isfinite(p.link_gbps) || p.link_gbps < 20 || p.free_vram <= p.reserve ||
        p.free_vram > s.vram || p.ceiling < 8192 || !prompt_gpu(s)) return 8192;
    const uint64_t rows = p.ram_budget / (2 * 2560 * sizeof(float));
    const int64_t limit = std::min(p.ceiling, (int64_t) p.requested);
    return std::max<int64_t>(8192, std::min<int64_t>(limit, (int64_t) rows) / 256 * 256);
}

}  // namespace basalt::models::qwen4exp::iq3
