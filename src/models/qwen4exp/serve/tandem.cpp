// Explicit single-slot windows, with temporary branches restored before returning.
#include "qfn_state.hpp"

namespace basalt::models::qwen4exp::serve {

bool QfnRuntime::tandem_end() {
    for (size_t b = 0; b < bs.size(); ++b) {
        bs[b] = BSlot{};
        bscript[b] = {};
    }
    for (int b = 0; b < 2; ++b) {
        tandem_saved[b].reset();
        tandem_scratch[b].reset();
    }
    live.clear();
    live_imgs.clear();
    checks.clear();
    live_ok = false;
    cvec_cached = false;
    slot_held = SlotHeld{};
    ver.set_batch_history(nullptr, 0);
    const bool bias_ok = ver.set_logit_bias({}, err);
    basalt::kernels::cvec_set_enabled(false);
    o.prompt_cache = tandem_cache;
    tandem_active = false;
    tandem_failed = false;
    stop_req.store(false);
    bool ok = bias_ok;
    for (auto& session : bslot_ss[0])
        if (!kv_release(*session, 0, err)) ok = false;
    return ok;
}

bool QfnRuntime::tandem_step(int b, float multiplier, size_t keep, const std::vector<int32_t>& tokens, int32_t& pick) {
    BSlot& sl = bs[(size_t) b];
    auto& ssb = *bslot_ss[0][(size_t) b];
    if (sl.p + (int64_t) tokens.size() > slot_context(b)) {
        err = "tandem: slot context exceeded";
        return false;
    }
    const int64_t end = sl.p + (int64_t) tokens.size();
    if (kv_floor > 0 && end > basalt::core::session_kv_cells(ssb) &&
        !kv_fit(ssb, sl.p + std::max<int64_t>((int64_t) tokens.size(), kKvGrowCells), err, true, end)) return false;
    if (!basalt::kernels::cvec_set_multiplier(multiplier, err)) return false;
    // A segment can keep a positive prefix directly. Across multiple segments the
    // temporary suffix begins at a saved state, independent of the caller's checkpoint.
    const size_t total = tokens.size();
    const size_t cap = (size_t) ver.max_t();
    size_t at = 0;
    bool scratch = false;
    while (at < total) {
        if (halted()) { err = "tandem: stopped"; return false; }
        size_t len = std::min(cap, total - at);
        if (at < keep && keep < at + len && at + len < total) len = keep - at;
        if (at == keep && keep < total) {
            auto& point = tandem_scratch[b];
            if (!point) {
                point = std::make_unique<basalt::core::DecodeRollback>();
                if (!point->reserve(ssb, g, 1, 0, size_t{512} << 20, err)) return false;
            }
            if (!point->save_point((size_t) sl.p, err)) return false;
            scratch = true;
        }
        const int n = (int) len;
        const auto* input = tokens.data() + at;
        if (sl.pen_n > 0) {
            basalt::kernels::penalty_rows(sl.ids.data(), (int64_t) sl.ids.size(), input, n, sl.pen_n, hist_stage.data());
            if (cudaMemcpy(d_hist, hist_stage.data(), len * (size_t) sl.pen_n * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "tandem: penalty history upload failed";
                return false;
            }
        }
        ver.set_batch_history(sl.pen_n > 0 ? d_hist : nullptr, sl.pen_n);
        int32_t out[basalt::kernels::kVerifyMaxT];
        drive.d.layers = drive.d.experts = 0;
        drive.d.failed = false;
        apply_pending(false);
        if (!ver.run_slot_segs(&b, &n, 1, input, &sl.p, win_pool_fn, win_pool_user, out, err) || drive.d.failed) {
            if (drive.d.failed && drive.d.fail) err = drive.d.fail;
            return false;
        }
        pick = out[n - 1];
        const int kept = scratch ? n : (int) std::min(len, keep - at);
        if (!ver.commit_slots(&kept, err)) return false;
        sl.ids.insert(sl.ids.end(), input, input + kept);
        sl.p += kept;
        at += len;
    }
    if (scratch && !tandem_scratch[b]->restore_point(sl.ids, err)) return false;
    sl.p = (int64_t) sl.ids.size();
    return true;
}

void QfnRuntime::tandem_command(const std::string& line) {
    err.clear();
    if (line == "TBEGIN") {
        if (tandem_active || batch_on() || windows_in_flight() || !o.tandem_vector || bs.size() != 2 ||
            !slot0_solo() || o.spec > 1 || mtp_on || pipe_on || !stages.empty() || peer.valid()) {
            std::printf("ERR tandem: requires two idle single-device slots, no drafting and --tandem-vector\n");
            return;
        }
        if (ba_job) { ba_thr.join(); ba_job = false; }
        if (!xq_drain()) { std::printf("ERR tandem: adaptive refill failed\n"); return; }
        tandem_cache = o.prompt_cache;
        o.prompt_cache = 0;
        for (auto& slot : bs) slot = BSlot{};
        live.clear();
        live_imgs.clear();
        live_ok = false;
        checks.clear();
        tandem_active = true;
        tandem_failed = false;
        stop_req.store(false);
        std::printf("TREADY\n");
        return;
    }
    if (!tandem_active) { std::printf("ERR tandem: no active session\n"); return; }
    if (line == "TEND") {
        if (tandem_end()) std::printf("TENDED\n");
        else std::printf("ERR %s\n", err.c_str());
        return;
    }
    std::istringstream args(line);
    std::string cmd;
    int b = -1;
    if (tandem_failed || !(args >> cmd >> b) || b < 0 || b >= 2 || !bs[(size_t) b].active) {
        std::printf("ERR tandem: unavailable slot/session\n");
        return;
    }
    BSlot& sl = bs[(size_t) b];
    bool ok = false;
    if (cmd == "TDIGEST") {
        uint64_t part[10] = {};
        ok = slot_digest(b, sl.p, part);
        if (ok) {
            const auto& state = *bslot_ss[0][(size_t) b];
            std::printf("TDIG %d %lld", b, (long long) sl.p);
            for (int i = 0; i < 10; ++i) std::printf("%c%llx", i == 0 ? ' ' : ',', (unsigned long long) part[i]);
            std::printf(" %d,%d\n", state.ple_prev[0], state.ple_prev[1]);
        } else err = "tandem: slot digest failed";
    } else if (cmd == "TSAVE" || cmd == "TRESTORE") {
        std::string trailing;
        if (args >> trailing) { std::printf("ERR tandem: unexpected argument\n"); return; }
        auto& point = tandem_saved[b];
        if (cmd == "TSAVE") {
            if (!point) {
                point = std::make_unique<basalt::core::DecodeRollback>();
                if (!point->reserve(*bslot_ss[0][(size_t) b], g, 1, 0, size_t{512} << 20, err)) {
                    point.reset();
                    std::printf("ERR %s\n", err.c_str());
                    return;
                }
            }
            ok = point->save_point((size_t) sl.p, err);
        } else if (point) {
            ok = point->restore_point(sl.ids, err);
            sl.p = (int64_t) sl.ids.size();
        } else err = "tandem: no saved checkpoint";
        if (ok) std::printf("TPOS %lld\n", (long long) sl.p);
    } else if (cmd == "TSTEP") {
        float multiplier;
        int64_t keep;
        std::vector<int32_t> tokens;
        int64_t id;
        if ((args >> multiplier >> keep) && multiplier >= 0.0f && multiplier <= 1.0f && keep >= 0) {
            bool valid = true;
            std::string token;
            while (args >> token) {
                const auto result = std::from_chars(token.data(), token.data() + token.size(), id);
                if (result.ec != std::errc{} || result.ptr != token.data() + token.size() || id < 0 || id >= n_vocab) {
                    valid = false;
                    break;
                }
                tokens.push_back((int32_t) id);
            }
            if (valid && !tokens.empty() && keep <= (int64_t) tokens.size()) {
                struct Busy {
                    Busy() { basalt::core::progress().busy.store(true); }
                    ~Busy() { basalt::core::progress().busy.store(false); basalt::core::progress_at("idle"); }
                } busy;
                int32_t pick = -1;
                ok = tandem_step(b, multiplier, (size_t) keep, tokens, pick);
                if (ok) std::printf("TPICK %d %lld\n", pick, (long long) sl.p);
            }
        }
        if (!ok && err.empty()) err = "tandem: invalid step";
    }
    if (!ok) {
        tandem_failed = true;
        std::printf("ERR %s\n", err.c_str());
    }
}

}  // namespace basalt::models::qwen4exp::serve
