// src/models/deepseek41/prefill_plan_test.cpp - the prompt chunk choice and the cache give-back rule (host only).
#include "models/deepseek41/prefill_plan.hpp"

#include <cstdio>
#include <numeric>
#include <random>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    constexpr uint64_t GiB = 1ull << 30;
    // Only a chunk large enough to start staged reads needs the pinned ring.
    CHECK(!needs_read_ring(prompt_limit(24 * GiB), 6));
    CHECK(!needs_read_ring(prompt_limit(32 * GiB), 6));
    CHECK(needs_read_ring(prompt_limit(48 * GiB), 6));
    CHECK(!needs_read_ring(8333, 6) && needs_read_ring(8334, 6));
    // Every expert retains its routed rows across split launches and host-buffer reuse.
    {
        std::mt19937 rng(41);
        for (int used : {0, 1, 31, 32, 33, 64, 65, 128, 384}) {
            for (int files = 0; files <= used; ++files) {
                std::vector<int> ids((size_t) used);
                std::iota(ids.begin(), ids.end(), 0);
                std::shuffle(ids.begin(), ids.end(), rng);
                std::vector<int> want;
                for (int e : ids) if (e >= files) want.push_back(e);
                for (int e : ids) if (e < files) want.push_back(e);
                const size_t cut = resident_first(ids, [files](int e) { return e >= files; });
                CHECK(cut == (size_t) (used - files) && ids == want);
                for (size_t i = cut; i < ids.size();) {
                    const FileBatch batch(i, ids.size());
                    CHECK(batch.end == std::min(ids.size(), i + 2 * kStageExperts));
                    for (; i < batch.end; ++i) {
                        CHECK(batch.buffer(i) < 2 && batch.slot(i) < kStageExperts);
                        CHECK(batch.buffer(i) * kStageExperts + batch.slot(i) == i - batch.first);
                    }
                }
            }
        }
    }
    // a read's rows left short: nothing from one window before its stop on reads one, at the last layer either
    {
        constexpr int kLayers = 40, kSkip = 20, kWin = 128;
        constexpr int64_t kStop = 100000;
        const int64_t cut = far_below(kStop, kLayers, kSkip, kWin);
        const int64_t whole = whole_from(kStop, kWin);
        CHECK(cut == kStop - 2668);
        // the last layer's input is wrong below this; a token at `whole` reads its window from whole - (kWin - 1)
        CHECK(whole - (kWin - 1) >= cut + (kLayers - 1 - kSkip) * (kWin - 1));
        CHECK(whole_from(50, kWin) == 0);
        // saves and resumes: at the stop and past it, not inside the part
        CHECK(may_save(kStop, whole) && may_save(kStop + 7, whole) && may_save(whole, whole));
        CHECK(!may_save(whole - 1, whole) && !may_save(cut, whole) && !may_save(cut - 1, whole));
        CHECK(may_resume(kStop, kStop, whole) && may_resume(whole, kStop, whole));
        CHECK(!may_resume(whole - 1, kStop, whole) && !may_resume(cut, kStop, whole) && !may_resume(1, kStop, whole));
        // forward through the part, and a new sequence, need nothing behind them
        CHECK(may_resume(cut, cut, whole) && may_resume(0, kStop, whole));
    }
    CHECK(prompt_limit(24 * GiB) == 2048 && prompt_limit(32 * GiB) == 4096);
    CHECK(prompt_limit(48 * GiB) == kMaxChunk);
    CHECK(prompt_limit(24 * GiB, 4096) == 4096 && prompt_limit(24 * GiB, 8192) == 8192);
    CHECK(prompt_limit(24 * GiB, 123) == 2048 && prompt_limit(48 * GiB, 2048) == 2048);
    Dims d;
    d.n_embd = 5120; d.n_used = 6; d.n_expert = 256; d.n_ff_exp = 2304; d.engram_cols = 8 * 256;
    d.expert_blob_bytes = 6ull << 20;

    CHECK(per_token_bytes(d) > 0 && fixed_bytes(d, 1024) > 0);
    CHECK(workspace_bytes(d, 8192) - workspace_bytes(d, 4096) == per_token_bytes(d) * 4096);
    // a short chunk's launches hold its rows only; the long ones are capped
    CHECK(stage_rows(6, 256) == kShortChunk * 6 && stage_rows(6, 1024) == kShortChunk * 6);
    CHECK(stage_rows(6, 2048) == 2048 * 6 && stage_rows(6, 16384) == kStageRows);
    CHECK(fixed_bytes(d, 1024) < fixed_bytes(d, 4096));

    constexpr int kLong = 1 << 20;   // tokens of a prompt longer than any chunk
    {
        Dims iq2 = d;
        iq2.n_expert = 384;
        iq2.engram_cols = 24 * 256;
        iq2.expert_blob_bytes = 12072960;
        const int cap = prompt_limit(24 * GiB, 8192);
        for (int chunk : {2048, 4096, 8192}) {
            const uint64_t free = chunk_bytes(iq2, chunk, kLong) + kMargin;
            CHECK(plan_chunk(iq2, free, kMargin, kLong, cap).chunk == chunk);
            CHECK(plan_chunk(iq2, free - 1, kMargin, kLong, cap).chunk == chunk / 2);
        }
        CHECK(plan_chunk(iq2, 24 * GiB, kMargin, 1230, cap).chunk == 2048);
    }
    // plenty of memory: the full chunk
    Fit f = plan_chunk(d, 24 * GiB, kMargin, kLong);
    CHECK(f.chunk == kMaxChunk && f.error.empty());
    // less memory: a smaller power-of-two fraction whose workspaces, staged groups and margin fit
    const uint64_t w4096 = chunk_bytes(d, 4096, kLong) + kMargin;
    f = plan_chunk(d, w4096, kMargin, kLong);
    CHECK(f.chunk == 4096);
    f = plan_chunk(d, w4096 - 1, kMargin, kLong);
    CHECK(f.chunk == 2048);
    // never below the least chunk, with a message naming the memory
    f = plan_chunk(d, 1 * GiB, kMargin, kLong);
    CHECK(f.chunk == 0 && f.error.find("not enough free device memory") != std::string::npos);
    f = plan_chunk(d, 0, 0, kLong);
    CHECK(f.chunk == 0 && !f.error.empty());
    // an explicit range
    f = plan_chunk(d, 24 * GiB, kMargin, kLong, 1024, 512);
    CHECK(f.chunk == 1024);
    // a prompt a smaller chunk holds takes that one
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 33).chunk == kMinChunk);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, 554).chunk == 1024);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2).chunk == kMaxChunk / 2);
    CHECK(plan_chunk(d, 24 * GiB, kMargin, kMaxChunk / 2 + 1).chunk == kMaxChunk);
    const uint64_t room = workspace_bytes(d, 2048) + kMargin;
    CHECK(plan_chunk(d, room, kMargin, 1536, prompt_limit(24 * GiB)).chunk == 2048);
    CHECK(plan_chunk(d, room - 1, kMargin, 1536, prompt_limit(24 * GiB)).chunk == kShortChunk);
    // the staged groups count from the pairs a chunk of this prompt holds
    CHECK(chunk_bytes(d, 1024, 554) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 1024, 5000) == workspace_bytes(d, 1024));
    CHECK(chunk_bytes(d, 16384, 20000) == workspace_bytes(d, 16384) + ahead_bytes(d));
    // a chunk that fits only without its staged groups does not fit
    const int64_t pairs_chunk = (kAheadPairs + d.n_used - 1) / d.n_used;
    CHECK(chunk_bytes(d, (int) pairs_chunk, kLong) == workspace_bytes(d, (int) pairs_chunk) + ahead_bytes(d));
    CHECK(plan_chunk(d, workspace_bytes(d, 16384) + kMargin, kMargin, kLong).chunk < 16384);

    // give-back: a short context keeps what it has; a long one drops to the kept positions
    const std::vector<int> ratios = {2, 2, 2, 1};
    CHECK(keep_positions(1000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == 1000);
    CHECK(keep_positions(kKeepPositions, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(kKeepPositions + 4096, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions + 4096);   // too little to free
    CHECK(keep_positions(700000, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);
    CHECK(keep_positions(1048576, ratios, basalt::models::deepseek41::CacheFormat::Fp8) == kKeepPositions);

    if (g_fail) return 1;
    std::printf("prefill_plan_test: ok\n");
    return 0;
}
