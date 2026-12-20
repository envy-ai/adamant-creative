// --expert-profile-save's profile - rank_learned_profile's order (resident first, then the counted routing, then
// the profile the engine started from) and write_expert_profile's file, byte for byte the profile format,
// read back by read_expert_profile.  CPU only: no device is touched.
#include "basalt/core/expert_cache.hpp"
#include "basalt/models/qwen4exp/placement.hpp"
#include "basalt/models/qwen4exp/iq3_tuning.hpp"
#include "basalt/models/qwen4exp/iq3_decode.hpp"
#include "basalt/models/qwen4exp/profile_scope.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}
}  // namespace

void check_setup() {
    using namespace basalt::models::qwen4exp::iq3;
    check(exact_prefix(81530, 81529, 0, 0) && exact_prefix(81530, 81529, 0, 81529), "exact generation prefix");
    check(!exact_prefix(1, 0, 0, 0) && !exact_prefix(81530, 81529, 0, 2675) &&
          !exact_prefix(81530, 81529, 20, 0) && !exact_prefix(81530, 4096, 0, 0), "preserve other prompt cuts");
    Setup s;
    s.cpu = {"AMD Ryzen 9 5950X 16-Core Processor", 25, 33, 32, {32768, 32768},
             {{30, 28, 26, 24, 22, 20, 18, 16}, {14, 12, 10, 8, 6, 4, 2, 0}}};
    s.major = 8;
    s.minor = 9;
    s.pci_id = 0x268410deu;
    s.vram = 24ull << 30;
    s.single_device = s.single_sequence = s.standard_routing = s.layout = true;
    const Prompt p{32768, 24, true, true, 1ull << 30, 1024, 512, 32768};
    check(!cpu_mismatch(s, false) && prompt_limit(s, p) == 32768, "matching CPU, GPU, workload and headroom");
    const auto masks = worker_masks(s, 15, false);
    check(masks.size() == 15 && masks[0].size() == 8 && masks[1].size() == 7 && masks[1][0] == 28,
          "physical L3 masks reserve host capacity");
    check(worker_masks(s, 15, true).empty() && worker_masks(s, 14, false).empty(), "manual pool policy");

    for (int groups : {1, 2, 4}) {
        for (int width : {6, 8}) {
            Setup x = s;
            x.cpu = {groups == 4 ? "AMD Ryzen Threadripper 7970X" : "AMD Ryzen 9 9900X",
                     26, 68, groups * width * 2, {}, {}};
            for (int g = 0; g < groups; ++g) {
                x.cpu.l3_kib.push_back(32768);
                x.cpu.l3.emplace_back();
                for (int i = 0; i < width; ++i) x.cpu.l3.back().push_back(g + groups * i);
            }
            const int workers = groups * width - 1;
            const auto plan = worker_masks(x, workers, false);
            check(!cpu_mismatch(x, false), "full SMT pool can yield");
            if (groups == 1) {
                check(plan.empty(), "no placement on a single L3");
                continue;
            }
            check(plan.size() == (size_t) workers, "one worker per physical core except host");
            std::vector<int> assigned((size_t) groups);
            for (size_t i = 0; i < plan.size(); ++i) {
                const auto domain = (i + 1) % (size_t) groups;
                ++assigned[domain];
                auto expected = x.cpu.l3[domain];
                if (!domain) expected.erase(expected.begin());
                check(plan[i] == expected, "round robin uses only the selected domain's physical cores");
            }
            for (size_t i = 0; i < assigned.size(); ++i)
                check(assigned[i] == width - (i == 0), "balanced per-domain capacity");
        }
    }

    auto reject = [&](const Setup& x) {
        check(mismatch(x) && worker_masks(x, 15, false).empty() && cpu_mismatch(x, false) &&
              prompt_limit(x, p) == 8192, "shared setup fallback");
    };
    auto x = s;
    x.pci_id = 0; reject(x);
    x = s; x.pci_id++; reject(x);
    x = s; x.minor = 0; reject(x);
    x = s; x.single_device = false; reject(x);
    x = s; x.single_sequence = false; reject(x);
    x = s; x.standard_routing = false; reject(x);
    x = s; x.layout = false; reject(x);
    auto cpu_only = [&](const Setup& y) {
        check(cpu_mismatch(y, false) && worker_masks(y, 15, false).empty() &&
              prompt_limit(y, p) == 32768, "CPU mismatch independent of prompt sizing");
    };
    x = s; x.cpu.brand.clear(); cpu_only(x);
    x = s; x.cpu.family = 23; cpu_only(x);
    x = s; x.cpu.model = 0; cpu_only(x);
    x = s; x.cpu.logical--; cpu_only(x);
    x = s; x.cpu.l3_kib.pop_back(); cpu_only(x);
    x = s; x.cpu.l3[0].pop_back(); cpu_only(x);
    x = s; x.cpu.l3[0][2] = x.cpu.l3[1][0]; cpu_only(x);
    x = s; x.quota = 8; cpu_only(x);
    x = s; x.cpu.l3_kib[0] *= 3;
    check(!cpu_mismatch(x, false) && worker_masks(x, 15, false).empty(), "unequal L3 skips affinity");
    for (unsigned id : {0x2203u, 0x2204u, 0x2230u, 0x2231u, 0x2235u, 0x2236u, 0x2684u, 0x2685u,
                        0x26b1u, 0x26b2u, 0x26b3u, 0x26b5u, 0x26b9u, 0x26bau, 0x27b1u, 0x27b8u}) {
        x = s;
        x.minor = id < 0x2600 ? 6 : 9;
        x.pci_id = (id << 16) | 0x10deu;
        x.cpu = {};
        check(prompt_limit(x, p) == 32768, "supported PCI device independent of CPU");
    }
    x = s; x.pci_id = 0x271710deu;
    check(prompt_limit(x, p) == 8192 && !cpu_mismatch(x, true), "other GPU skips prompt tuning alone");
    x = s; x.vram /= 2;
    check(prompt_limit(x, p) == 8192, "low total VRAM");
    auto fallback = [&](Prompt test) { check(prompt_limit(s, test) == 8192, "prompt fallback"); };
    auto t = p;
    t.automatic = false; fallback(t);
    t = p; t.merged = false; fallback(t);
    t = p; t.requested = 0; fallback(t);
    t = p; t.link_gbps = 19.9; fallback(t);
    t = p; t.link_gbps = std::numeric_limits<double>::infinity(); fallback(t);
    t = p; t.ram_budget = 0; fallback(t);
    t = p; t.free_vram = t.reserve; fallback(t);
    t = p; t.ceiling = 16384;
    check(prompt_limit(s, t) == 16384, "respect smaller context");
    t = p; t.ram_budget = 2ull * 2560 * sizeof(float) * 16500;
    check(prompt_limit(s, t) == 16384, "fit host staging on chunk grid");
    struct Format { int gu_type, up_type, d_type; };
    std::vector<Format> fmt;
    for (int i = 0; i < 48; ++i) {
        const int gate = i < 20 ? 22 : i < 37 ? 18 : i < 47 ? 21 : 23;
        fmt.push_back({gate, gate, i < 39 ? 20 : 42});
    }
    check(matches_formats(fmt), "mixed IQ3 layout");
    fmt[4].up_type = 18;
    check(!matches_formats(fmt), "unexpected up format");
}

void check_pools() {
    using namespace basalt::models::qwen4exp::iq3;
    check(stage_count(1, 4, 2000000, 25, 200) == 0 && stage_count(4, 4, 2000000, 0, 200) == 0 &&
          stage_count(4, 4, 2000000, 25, 0) == 0, "no split without overlap or measurements");
    check(stage_count(4, 4, 2000000, 25, 80) == 2 && stage_count(4, 1, 2000000, 25, 80) == 1 &&
          stage_count(4, 4, 2000000, 5, 80) == 0, "staging respects available slots and link speed");
    const auto pools = compatible_layers({1024, 2048, 1024});
    std::vector<MissCost> costs(3);
    std::vector<Move> swaps;
    auto rank = [&] { rank_compatible(pools, 2, {4, 3, 0, 1, 12, 6}, {0, -1, 1, -1, 2, -1}, costs, swaps); };
    rank();
    check(swaps.size() == 1 && swaps[0].layer == 2 && swaps[0].lout == 0 &&
          swaps[0].in == 1 && swaps[0].out == 0, "reuse only exact-size slots across layers");
    costs[0].observe(0, 1);
    costs[0].observe(63, 6.3);
    check(costs[0].us == 0, "sparse readings stay neutral");
    costs[0].observe(1, 0.1);
    costs[2].observe(64, 1.6);
    rank();
    check(swaps.empty(), "retain costly resident on marginal gain");
}

int main() {
    check_setup();
    check_pools();
    using Pair = std::pair<int32_t, int32_t>;
    const int64_t L = 3, E = 4;   // 12 pairs, index = layer * 4 + expert
    const auto restored = basalt::models::qwen4exp::restore_slots(
        {{0, 0}, {1, 4}, {2, 5}, {3, 1}}, {3, -1, 0, -1, 2, -1, 1, -1}, {2, 6, 4, 0}, {1024, 2048}, 4);
    check(restored == std::vector<Pair>{{1, 5}, {0, 1}}, "reset leftover slots by exact size");
    basalt::models::qwen4exp::PromptLoans loans;
    const std::vector<Pair> lent = {{2, 0}, {5, 1}};
    loans.set(12, lent);
    check(loans.on_gpu(2, -1) && loans.on_gpu(5, -1), "loans preserve GPU computation");
    loans.set(12, std::span<const Pair>(lent).subspan(1));
    check(!loans.on_gpu(2, -1) && loans.on_gpu(3, 0) && loans.on_gpu(5, -1), "swap and re-lend");
    loans.set(12, {});
    check(!loans.on_gpu(5, -1) && loans.on_gpu(5, 1), "shrink and regrow");
    std::vector<uint8_t> resident(12, 0);
    resident[5] = 1;              // (1, 1)
    resident[2] = 1;              // (0, 2)
    std::vector<double> heat(12, 0.0);
    heat[2] = 1.0;
    heat[5] = 7.0;
    heat[11] = 9.0;               // (2, 3): the hottest, but not resident
    heat[0] = 3.0;
    const std::vector<Pair> prior = {{2, 0}, {1, 3}, {0, 1}};   // a profile that ranks three pairs
    const std::vector<Pair> r = basalt::core::rank_learned_profile(L, E, resident, heat, prior);
    using namespace basalt::models::qwen4exp;
    const auto key = profile_suffix(1, 2, 1.f, false, 4);
    check(key != profile_suffix(2, 2, 1.f, false, 4) && key != profile_suffix(1, 3, 1.f, false, 4) &&
          key != profile_suffix(1, 2, 0.5f, false, 4) && key != profile_suffix(1, 2, 1.f, true, 4) &&
          key != profile_suffix(1, 2, 1.f, false, 5), "profile identity");
    check(r.size() == 12, "every pair is ranked");
    const std::vector<Pair> head = {{1, 1}, {0, 2}, {2, 3}, {0, 0}, {2, 0}, {1, 3}, {0, 1}, {0, 3}};
    for (size_t i = 0; i < head.size() && i < r.size(); ++i)
        check(r[i] == head[i], "resident by heat, then the rest by heat, then the prior, then the index");
    // no counts at all: the resident ones, then the prior's order
    const std::vector<Pair> r0 = basalt::core::rank_learned_profile(L, E, resident, {}, prior);
    check(r0.size() == 12 && r0[0] == Pair(0, 2) && r0[1] == Pair(1, 1) && r0[2] == Pair(2, 0) &&
          r0[3] == Pair(1, 3) && r0[4] == Pair(0, 1) && r0[5] == Pair(0, 0), "without heat: resident, then prior");

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "profile_save_test";
    std::filesystem::create_directories(dir);
    const std::string path = (dir / "learned.bin").string();
    std::string err;
    check(basalt::core::write_expert_profile(path, L, E, r, err), "written");
    check(!std::filesystem::exists(path + ".tmp"), "no temporary file left");
    const std::string invalid = (dir / "invalid.bin").string();
    auto corrupt = r;
    corrupt.back() = corrupt.front();
    std::vector<Pair> output;
    int64_t count = 0;
    check(basalt::core::write_expert_profile(invalid, L, E, corrupt, err) &&
          !basalt::core::read_expert_profile(basalt::core::FileRange(invalid), L, E, output, count, err, true),
          "duplicate expert rejected");
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, output, count, err, true) &&
          output == r, "complete ranking accepted");
    std::filesystem::remove(invalid);
    // the profile format's bytes for the same ranking
    std::vector<uint8_t> want;
    auto u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) want.push_back((uint8_t) (v >> (8 * b))); };
    auto u16 = [&](uint32_t v) { want.push_back((uint8_t) v); want.push_back((uint8_t) (v >> 8)); };
    for (uint32_t v : {1u, 3u, 4u, 12u, 12u}) u32(v);
    for (const Pair& p : r) { u16((uint32_t) p.first); u16((uint32_t) p.second); }
    std::vector<int32_t> table(12, -1);
    for (size_t i = 0; i < r.size(); ++i) table[(size_t) (r[i].first * E + r[i].second)] = (int32_t) i;
    for (int32_t v : table) u32((uint32_t) v);
    std::vector<uint8_t> got(want.size() + 1);
    if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
        got.resize(std::fread(got.data(), 1, got.size(), f));
        std::fclose(f);
    }
    check(got == want, "the file is the profile format, byte for byte");
    std::vector<Pair> back;
    int64_t slots = 0;
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r && slots == 12,
          "read back by the loader");
    // a second save replaces the first (the rename over an existing file)
    check(basalt::core::write_expert_profile(path, L, E, r0, err), "written again");
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r0, "replaced");
    check(!basalt::core::write_expert_profile(path, L, E, {{3, 0}}, err), "a pair out of range is refused");
    check(basalt::core::read_expert_profile(basalt::core::FileRange(path), L, E, back, slots, err) && back == r0,
          "a refused save keeps the file");
    std::filesystem::remove_all(dir);
    if (fails == 0) std::puts("expert_profile_save_test: OK");
    return fails == 0 ? 0 : 1;
}
