#pragma once

#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <vector>

namespace basalt::models::qwen4exp::iq3 {

struct Setup {
    platform::CpuDomains cpu;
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
    if (s.pci_id != 0x268410deu || s.vram < (23ull << 30) || s.vram >= (25ull << 30)) return "GPU";
    if (s.cpu.brand != "AMD Ryzen 9 5950X 16-Core Processor" || s.cpu.family != 25 || s.cpu.model != 33)
        return "CPU";
    if (s.cpu.logical != 32 || (s.quota > 0 && s.quota < 32)) return "CPU availability";
    if (s.cpu.l3.size() != 2) return "L3 count";
    std::set<int> seen;
    for (const auto& group : s.cpu.l3) {
        if (group.size() != 8) return "L3 size";
        for (int id : group)
            if (id < 0 || !seen.insert(id).second) return "L3 membership";
    }
    return nullptr;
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
    if (overridden || workers != 15 || mismatch(s)) return {};
    auto groups = s.cpu.l3;
    groups[0].erase(groups[0].begin());   // leave a physical core outside the worker masks
    std::vector<std::vector<int>> masks;
    for (int i = 0; i < workers; ++i) masks.push_back(groups[(i + 1) % 2]);
    return masks;
}

struct Prompt {
    double requested = 0, link_gbps = 0;
    bool merged = false, automatic = false;
    uint64_t ram_budget = 0, free_vram = 0, reserve = 0;
    int64_t ceiling = 0;
};

inline int64_t prompt_limit(const Setup& s, const Prompt& p) {
    if ((p.requested != 16384 && p.requested != 32768) || !p.merged || !p.automatic ||
        !(p.link_gbps >= 20) || p.free_vram <= p.reserve || p.ceiling < 8192 || mismatch(s)) return 8192;
    const int64_t cap = std::min(p.ceiling, (int64_t) p.requested);
    return p.ram_budget >= 2ull * cap * 2560 * sizeof(float) ? cap : 8192;
}

}  // namespace basalt::models::qwen4exp::iq3
