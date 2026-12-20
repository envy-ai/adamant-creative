// The suspended request keeps its host stack. Only the session's cells change owners.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace basalt::models::qwen4exp::serve {
namespace {
using Image = basalt::core::SavedConversation;
namespace prefix = basalt::program::background_prefix;
constexpr size_t budget = prefix::parking_limit;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Flow failure() {
    std::printf("ERR background session transfer failed\n");
    std::fflush(stdout);
    return Flow::error;
}

Flow refused() {
    std::printf("ERR background parking unavailable: insufficient memory or unsupported session\n");
    std::fflush(stdout);
    return Flow::next;
}
}  // namespace

struct QfnRequest::Parking {
    QfnRuntime& r;
    Image scene;
    Runtime::SoloBook book;
    std::optional<basalt::core::ConversationCache> cache{std::in_place, 0, 0};
    std::optional<basalt::spec::SuffixDrafter> suffix;
    std::optional<basalt::spec::DraftPolicy> policy;
    int checkpoints = 0;
    int64_t interval = 0;
    bool active = false;
    int32_t ple_token = -1;
    bool scene_busy = false;
    double scene_idle = 0;

    static bool settle(QfnRuntime& r) {
        r.ckd_finish();
        r.apply_pending(true);
        return r.xq_drain() && r.ver.wait_commit(r.err) && (!r.pipe_on || r.ver_b.wait_commit(r.err)) &&
               (!r.mtp_kv || r.mtp.snapshot_main(r.err)) && r.gpu_sync_ok();
    }

    static bool capture(QfnRuntime& r, Image& image, const std::vector<int32_t>& tokens,
                        const std::vector<ImgKey>& images, size_t held,
                        std::vector<ConvCheckpoint>& optional, size_t guard = 0) {
        if (tokens.empty()) return true;
        const std::vector<ConvCheckpoint> empty;
        const basalt::core::ConversationView view{tokens, images, empty, r.cvec_cached};
        size_t bytes = 0;
        try {
            if (!basalt::core::conversation_snapshot_capture_bytes({}, view, r.ss, r.g, r.mtp_kv, bytes, r.err))
                return false;
            const auto floor = std::max<uint64_t>(r.disk_floor, (uint64_t) r.o.conversation_cache_min_free_mib << 20);
            const auto extra = r.background_prefix.bytes() + prefix::bytes(optional);
            if (!prefix::admit_transfer(held, bytes, guard, extra,
                    [&](size_t need) { return r.capture_admit(need, floor); },
                    [&] {
                        r.background_prefix.clear();
                        std::vector<ConvCheckpoint>().swap(optional);
                        basalt::core::CheckpointBytes::allocator_type::release_pooled();
                        basalt::platform::release_free_heap();
                        basalt::log::info("basalt priority", "prefix evicted bytes=%zu", extra);
                    })) return false;
            return basalt::core::conversation_snapshot_save(image, view, r.ss, r.g, r.mtp_kv, r.err);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    static bool mount(QfnRuntime& r, const Image& image) {
        const int64_t end = (int64_t) image.live.ids.size();
        if (!end) return true;
        if (r.mtp_on && !r.mtp.use_main(r.err)) return false;
        if (basalt::core::conversation_snapshot_restore(image, r.ss, r.g, r.mtp_kv, r.err) !=
            basalt::core::ConversationRestore::restored) return false;
        if (r.mtp_on) {
            r.mtp.wrote(0, end);
            r.mtp.kv_restore(end);
        }
        return r.gpu_sync_ok();
    }

    explicit Parking(QfnRuntime& runtime) : r(runtime) {
        policy = r.policy;
        if (r.o.suffix_draft > 0) {
            suffix.emplace(r.o.suffix_draft, 64, (size_t) r.o.max_context + 4096);
        }
    }

    // Keep checkpoints in their existing host allocations, outside both transfer images.
    void exchange() {
        std::swap(r.ss.ple_token, ple_token);
        std::swap(r.solo_busy, scene_busy);
        std::swap(r.solo_idle_busy, scene_idle);
        std::swap(r.live, book.live);
        std::swap(r.live_imgs, book.live_imgs);
        std::swap(r.live_ok, book.live_ok);
        std::swap(r.cvec_cached, book.cvec);
        std::swap(r.checks, book.checks);
        std::swap(r.conversations, cache);
        std::swap(r.o.prompt_cache, checkpoints);
        std::swap(r.o.prompt_cache_every, interval);
        if (r.o.suffix_draft > 0) {
            std::swap(r.sfx, suffix);
        }
        std::swap(r.policy, policy);
        active = !active;
    }

    bool enter(size_t held) {
        const auto start = Clock::now();
        const ConvCheckpoint* longest = nullptr;
        if (!r.live_ok) for (const auto& ck : r.checks)
            if (!longest || longest->ids.size() < ck.ids.size()) longest = &ck;
        if (r.live_ok || longest) {
            if (!Parking::capture(r, scene, longest ? longest->ids : r.live, longest ? longest->imgs : r.live_imgs, held, book.checks))
                return false;
        }
        r.conversations->limit_reuse(0);
        exchange();
        basalt::log::info("basalt priority", "scene_save_ms=%.2f scene_bytes=%zu", elapsed(start), scene.bytes());
        return true;
    }

    bool leave() {
        if (!active) return true;
        const auto start = Clock::now();
        if (!Parking::settle(r) || !Parking::mount(r, scene)) return false;
        scene = {};
        exchange();
        basalt::log::info("basalt priority", "scene_restore_ms=%.2f", elapsed(start));
        return true;
    }
};

Flow QfnRequest::background() {
    if (!Parking::settle(runtime_)) return failure();
    std::optional<Parking> state;
    try {
        state.emplace(runtime_);
    } catch (const std::bad_alloc&) {
        return refused();
    }
    prefix_enabled = runtime_.o.prompt_cache > 0;
    if (!state->enter(0)) return refused();
    parking = &*state;
    const Flow flow = execute();
    parking = nullptr;
    if (!prefix_complete) runtime_.background_prefix.clear();
    if (flow == Flow::error || flow == Flow::quit) return flow;
    runtime_.err.clear();
    return state->leave() ? flow : failure();
}

bool QfnRequest::prefix_checkpoint(int64_t from, int64_t to) {
    if (!prefix::boundary(from, to, n - 1)) return true;
    auto& r = runtime_;
    const auto z = conv_state_sizes(r.g, r.ss);
    const size_t need = z.gdn + z.ple + (z.tail + z.dead + z.block_pos) * r.ss.qsa_alloc +
                        (size_t) to * sizeof(int32_t) + sizeof(ConvCheckpoint);
    const size_t slots = std::min(8, parking->checkpoints);
    if (!prefix::make_room(r.checks, slots, need) ||
        !prefix::fits(parking->scene.bytes() + prefix::bytes(r.checks), need, budget) ||
        !r.capture_admit(need, std::max<uint64_t>(r.disk_floor, uint64_t(r.o.conversation_cache_min_free_mib) << 20)))
        return true;
    try {
        ConvCheckpoint point;
        point.ids.assign(ids32.begin(), ids32.begin() + to);
        point.source = ConvCheckpoint::kPeriodic;
        if (!r.gpu_sync_ok() || !checkpoint_save(point, r.ss, r.g)) {
            failure();
            return false;
        }
        r.checks.push_back(std::move(point));
    } catch (const std::bad_alloc&) {
        r.checks.clear();
    }
    return true;
}

// Save before the first sampled row. The next background turn cannot see this image until completion.
bool QfnRequest::stage_prefix() {
    auto& r = runtime_;
    if (n <= 1 || fold_p0 != n - 1 || r.halted()) return true;
    const auto start = Clock::now();
    try {
        const std::vector<int32_t> tokens(ids32.begin(), ids32.end() - 1);
        const std::vector<ConvCheckpoint> empty;
        const basalt::core::ConversationView view{tokens, r.req_imgs, empty, r.cvec_cached};
        size_t need = 0;
        std::string error;
        if (!basalt::core::conversation_snapshot_capture_bytes({}, view, r.ss, r.g, r.mtp_kv, need, error))
            return true;
        const auto floor = std::max<uint64_t>(r.disk_floor, uint64_t(r.o.conversation_cache_min_free_mib) << 20);
        const auto limit = std::min(prefix::cache_limit, budget - std::min(budget, parking->scene.bytes()));
        while (!r.checks.empty() && !prefix::fits(prefix::bytes(r.checks), need, limit))
            r.checks.erase(r.checks.begin());
        if (!prefix::fits(prefix::bytes(r.checks), need, limit) || !r.capture_admit(need, floor)) {
            r.checks.clear();
            return true;
        }
        Image image;
        if (!Parking::settle(r) || !basalt::core::conversation_snapshot_save(image, view, r.ss, r.g, r.mtp_kv, error)) {
            failure();
            return false;
        }
        image.checkpoints = std::move(r.checks);
        const auto count = image.checkpoints.size();
        if (image.bytes() <= limit && r.background_prefix.put(std::move(image)))
            basalt::log::info("basalt priority", "prefix_tokens=%lld checkpoints=%zu bytes=%zu save_ms=%.2f",
                              (long long) (n - 1), count, r.background_prefix.bytes(), elapsed(start));
    } catch (const std::bad_alloc&) {
        r.checks.clear();
        r.background_prefix.clear();
    }
    return true;
}

Flow QfnRequest::priority_boundary(int64_t position, bool reading) {
    auto& r = runtime_;
    const auto ticket = r.background_id.load();
    if (r.interrupt_id.load() != ticket) return Flow::proceed;
    r.interrupt_id.store(0);
    const auto start = Clock::now();
    if (reading) {
        if (!refill(r.err)) return failure();
        ov_copied = false;
    } else {
        decode_end();
        copy_done = false;
        applied_early = false;
    }
    if (!Parking::settle(r)) return failure();
    Runtime::ParkedRequest saved;
    auto& suspended = saved.image;
    auto& guard = saved.guard;
    basalt::core::MtpDrafter::ContextRows rows;
    const auto reached = r.pp_reached;
    const auto pp_start = r.pp_t0;
    const auto split = r.drive.d.pcie_num;
    const auto& history = reading ? ids32 : consumed;
    if (position < 0 || (size_t) position > history.size() || (!reading && (size_t) position != history.size())) return failure();
    try {
        rows = r.mtp.context_rows();
        const std::vector<int32_t> tokens(history.begin(), history.begin() + position);
        if (!Parking::capture(r, suspended, tokens, {}, parking->scene.bytes(), r.checks,
                              rollback ? rollback->bytes() : 0)) return refused();
    } catch (const std::bad_alloc&) {
        return refused();
    }
    const size_t peak = parking->scene.bytes() + suspended.bytes() + (rollback ? rollback->bytes() : 0) +
                        r.background_prefix.bytes() + prefix::bytes(r.checks);
    if (rollback) {
        if (peak > budget || !r.capture_admit(rollback->bytes(), r.disk_floor)) return refused();
        try {
            guard.resize(rollback->bytes());
        } catch (const std::bad_alloc&) {
            return refused();
        }
        if (!rollback->park(guard)) return failure();
    }
    const double park_ms = elapsed(start);
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return failure();
    const auto rss = basalt::platform::process_memory().rss_mib;
    if (!parking->leave()) return failure();
    basalt::log::info("basalt priority", "rss_mib=%lld device_used_mib=%lld",
                      (long long) rss, (long long) ((total_bytes - free_bytes) >> 20));
    r.solo_busy = false;
    r.background_id.store(0);
    saved.checkpoints = &parking->book.checks;
    r.priority_parked = &saved;
    r.priority_continue = r.priority_abandon = false;
    basalt::core::progress().busy.store(false);
    basalt::log::info("basalt priority", "park_ms=%.2f switch_ms=%.2f peak_bytes=%zu phase=%s position=%lld",
                      park_ms, elapsed(start), peak, reading ? "prefill" : "decode", (long long) position);
    std::printf("PARKED\n");
    std::fflush(stdout);
    while (!r.priority_continue && !r.priority_abandon) {
        const auto flow = r.dispatch();
        std::fflush(stdout);
        if (flow == Flow::error || flow == Flow::quit) {
            r.priority_parked = nullptr;
            return flow;
        }
    }
    r.priority_parked = nullptr;
    r.background_id.store(ticket);
    r.stop_req.store(false);
    r.ram_stop.store(false);
    basalt::core::progress().busy.store(true);
    basalt::core::progress_at("restoring background");
    if (r.priority_abandon || r.cancel_id.load() == ticket) {
        std::printf("DONE %lld %lld 0 0 cancel %lld %lld %lld 0 0 0 0 0 %lld 0\n",
                    (long long) produced_n, (long long) n, (long long) draft_accepted,
                    (long long) draft_offered, (long long) resume, (long long) ((reading ? position : n) - resume));
        std::fflush(stdout);
        return Flow::next;
    }
    if (saved.discarded) return refused();
    const auto resume_at = Clock::now();
    r.err.clear();
    if (!Parking::settle(r)) return failure();
    if (!parking->enter(suspended.bytes() + guard.size())) return refused();
    const auto need = std::max(n, position);
    if (!r.kv_fit(r.ss, need + r.kKvGrowCells, r.err, true, need + r.kKvWindowCells))
        return r.kv_short ? refused() : failure();
    if (rollback) {
        const auto status = rollback->resume(guard);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return refused();
        }
        if (status != cudaSuccess) return failure();
    }
    if (!Parking::mount(r, suspended)) return failure();
    if (!position && !session_reset()) return failure();
    r.solo_busy = true;
    r.req_imgs.clear();
    r.cur = ids;
    if (!r.mrope_identity) {
        if (const auto flow = prepare_image(); flow != Flow::proceed) return flow;
    }
    r.sp.embd_rows = nullptr;
    r.pp_total = n;
    r.pp_from = read_from;
    r.pp_reached = reached;
    r.pp_next_check = 0;
    r.pp_part_ckpt = -1;
    r.drive.d.pcie_num = split;
    set_cvec();
    if (r.mtp_on) {
        r.mtp.set_prompt_len(n);
        r.mtp.restore_rows(rows);
        if (r.pipe_on) r.mtp.set_max_drafts(r.S_mtp - 1);
    }
    if (reading) r.sp.set_ple_warm(ids.data(), position, n - 1, n - 1);
    if (!r.ver.set_logit_bias(req_bias, r.err)) return failure();
    r.ver.set_sampling(req_sp);
    r.ver.set_history(hist_n > 0 ? r.d_hist : nullptr, hist_n);
    r.ver.set_draft_probe(relax_on);
    const auto paused = Clock::now() - start;
    r.pp_t0 = pp_start + paused;
    if (reading) r0 += paused;
    else d0 += paused;
    basalt::log::info("basalt priority", "resume_ms=%.2f position=%lld",
                      elapsed(resume_at), (long long) position);
    return Flow::proceed;
}

}  // namespace basalt::models::qwen4exp::serve
