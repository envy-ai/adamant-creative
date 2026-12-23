#include "basalt/models/qwen4exp/shared_names.hpp"
#include "context.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/iq3_tuning.hpp"

namespace basalt::models::qwen4exp::generate {

int resident_plan(Context& context) {
    auto& o = *context.o;
    auto& set_stream_all_min = context.set_stream_all_min;
    auto& err = *context.err;
    auto& g = *context.g;
    auto& profile = *context.profile;
    auto& expert_total_bytes = *context.expert_total_bytes;
    auto& ss = *context.ss;
    auto& stages = *context.stages;
    auto& srcp = *context.srcp;
    auto& pool_store = *context.pool_store;
    auto& auto_resident_bytes = *context.auto_resident_bytes;
    auto& peer_prompt_bytes = context.peer_prompt_bytes;
    auto& xcache = *context.xcache;
    auto& cache_fill_bytes = *context.cache_fill_bytes;
    auto& peer_split_bytes = context.peer_split_bytes;
    auto& peer_expert_room = context.peer_expert_room;
    auto& peer = *context.peer;
    auto& xpeers = *context.xpeers;
    auto& drive = *context.drive;
    auto& d_res = *context.d_res;

    // ================================ THE PERSISTENT ENGINE (--serve) ================================
    //
    // The weights, the expert arena and the VRAM tier load once; then requests arrive on stdin, one per line,
    //
    //     GEN <max_new> <id,id,...>
    //
    // and each generated token is written to stdout as `T <id>` as soon as its verify window is done, followed by
    //
    //     DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> <drafts accepted>
    //          <drafts offered> <prompt tokens reused> ... <prompt tokens read>   (see the DONE line below)
    //
    // Before that, `RESUME <n>` (n prompt tokens are not read again), `PP <position> <prompt_tokens> <ms> <tok/s>`
    // after every prompt chunk (`PL`, the same fields, inside a chunk: the position is an estimate), and `REUSED <n>` once the prompt is read.  (`ERR <message>` instead when a request
    // cannot run; `STOP` ends the running request at its next step; `QUIT` ends the process.)  A request continues
    // from the live session or the longest conversation checkpoint its prompt starts with (see ConvCheckpoint),
    // otherwise from an empty sequence (`session_zero`); the rest of the prompt goes through the batched prompt path
    // and its last token through the first verify window - the path all three model files share.  Decoding is greedy.
    // The expert-cache slots (from the end of the cache) that hold the prompt path's buffers for a chunk, and the
    // bytes from the first of them to the end.
    // the share of expert bytes the arena could pin (sizes the prompt path's lend cap); measured again once the RAM
    // complement is pinned, since a source pins nothing before that
    auto measure_pinned_share = [&]() {
        if (srcp == nullptr || o.prefill_chunk <= 0) return;
        uint64_t pinned = 0, total = 0;
        const auto& lay = basalt::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const uint64_t b = lay.blob_bytes(l);
                total += b;
                if (srcp->pinned(l, e)) pinned += b;
            }
        basalt::prefill::Prefill::set_pinned_share(total ? (double) pinned / (double) total : 1.0);
    };
    measure_pinned_share();
    // The share of a cache a lent prompt chunk may take: 90% when the copies are DMA from pinned RAM, 85% when host
    // copies are the limit (lending more only streams more through them).
    auto lend_pct_for_share = [] { return basalt::prefill::Prefill::pinned_share() >= 0.9 ? (int64_t) 90 : (int64_t) 85; };
    int64_t auto_lend_pct = lend_pct_for_share();
    // The auto ceiling bounds both host staging and the KV-aware prompt loan.
    const int64_t kMaxAutoChunk = basalt::kernels::cpu::expert_layout().max_blob > (3u << 19) ? 32768 : 16384;
    int64_t auto_ceiling = std::max<int64_t>(8192, std::min<int64_t>(o.prefill_auto_max, o.max_context));
    const bool l3 = basalt::core::exp_flag("iq3_l3") == 1;
    const bool periodic = basalt::core::exp_flag("iq3_yield") == 1;
    const double ceiling = basalt::core::exp_flag("iq3_prefill");
    const bool pools = basalt::core::exp_flag("iq3_pools") == 1;
    const bool stage_misses = basalt::core::exp_flag("iq3_stage", basalt::core::exp_flag("iq3_predict")) == 1;
    const bool experiment = l3 || periodic || ceiling != 0 || pools || stage_misses;
    iq3::Setup setup;
    const char* reason = "disabled";
    uint64_t free_vram = 0;
    const double quota = basalt::kernels::cpu::cgroup_cpu_quota();
    if (experiment) {
        setup.single_device = context.chosen_cards->size() == 1 && !*context.multi_gpu &&
                              o.peer_device < 0 && o.peer_devices.empty() && o.layer_split.empty() && stages.empty();
        setup.single_sequence = o.serve && o.batch <= 0 && *context.no_spec && !o.vision && !o.no_pool;
        setup.standard_routing = o.route_prior == 0 && o.route_tail_skip == 0;
        setup.layout = g.n_layers == 48 && g.n_expert == 512 && g.n_expert_used == 10 &&
                       g.n_embd == 2560 && g.n_ff == 640 && (o.kv == "int8" || o.kv == "int8-convrot") &&
                       o.kv_resident == 0 &&
                       iq3::matches_formats(basalt::kernels::cpu::expert_layout().fmt);
        setup.quota = quota;
        int ordinal = -1;
        std::string why;
        cudaDeviceProp prop{};
        if (setup.single_device && cudaGetDevice(&ordinal) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, ordinal) == cudaSuccess &&
            basalt::core::device_memory(ordinal, free_vram, setup.vram, why)) {
            setup.major = prop.major;
            setup.minor = prop.minor;
            setup.pci_id = prop.gpuPciDeviceID;
        }
        if (l3 || periodic) setup.cpu = basalt::platform::cpu_domains();
        reason = iq3::mismatch(setup);
        const bool decode = !reason && !o.vram_elastic_ssd && d_res && xcache.slots() > 0;
        o.iq3_pools = pools && decode;
        o.iq3_stage = stage_misses && decode && o.pcie_probe_gbps > 0 &&
                      (o.profile_adapter.empty() || o.profile_merged);
    }
    if (o.prefill_auto_fit && !o.resident_cpu_experts) {
        bool known = false;
        const uint64_t budget = ceiling > 0 ? basalt::platform::ram_budget(&known) : 0;
        auto_ceiling = iq3::prompt_limit(setup, {ceiling, o.pcie_probe_gbps, o.profile_merged,
            o.prefill_auto && !o.prefill_given && !o.vram_elastic_ssd && d_res && xcache.slots() > 128,
            known ? budget : 0, free_vram, (uint64_t) o.vram_reserve_mib << 20,
            std::min(auto_ceiling, kMaxAutoChunk)});
        if (auto_ceiling > 8192) {
            // Budget staging only for rows that the current KV-aware loan can hold.
            int64_t fit = auto_ceiling;
            const auto slots = serve_loans::plan_lend(fit, xcache, g, ss, true, auto_ceiling, (int) auto_lend_pct);
            auto_ceiling = slots > 0 ? std::max<int64_t>(8192, fit) : 8192;
        }
    }
    // The peer tier's fill.  `exclusive` (--peer-exclusive): done before the RAM complement, which then leaves the
    // peer's experts out, so they are read from the file here and held only on the peer.
    auto open_peer = [&](bool exclusive) -> bool {
        const auto tp0 = Clock::now();
        // the GDN mixer split loads the peer's key heads after its tier is filled
        int d0 = 0;
        cudaGetDevice(&d0);
        const int peer_reserve = o.peer_reserve_mib + (int) ((peer_split_bytes(d0) + peer_prompt_bytes() + (1 << 20) - 1) >> 20);
        if (o.peer_devices.size() <= 1) {
            if (!peer.open(o.peer_device, profile, xcache, *srcp, g.n_layers, g.n_expert, g.n_embd, g.n_ff, peer_reserve, o.peer_slots,
                           err, exclusive)) {
                basalt::log::error("basalt generate", "%s", err.c_str());
                return false;
            }
            basalt::log::info("basalt generate", "peer GPU %d: %lld experts, %.2f GiB (filled in %.1f s); with the primary's "
                                 "%lld that is %lld of %lld on the GPUs", o.peer_device, (long long) peer.resident(), peer.gib(),
                         std::chrono::duration<double>(Clock::now() - tp0).count(), (long long) xcache.slots(),
                         (long long) (peer.resident() + xcache.slots()), (long long) (g.n_layers * g.n_expert));
            return true;
        }
        // several tiers: every card's buffers first, then the pairs the primary does not hold dealt out by room and
        // bandwidth (gpu_select.hpp), each card's room shared by the tiers it holds
        const size_t np = o.peer_devices.size();
        xpeers.clear();
        for (size_t i = 1; i < np; ++i) xpeers.push_back(std::make_unique<basalt::core::PeerExperts>());
        auto tier = [&](size_t i) -> basalt::core::PeerExperts& { return i == 0 ? peer : *xpeers[i - 1]; };
        for (size_t i = 0; i < np; ++i)
            if (!tier(i).prepare(o.peer_devices[i], *srcp, g.n_layers, g.n_expert, g.n_embd, g.n_ff, err)) {
                basalt::log::error("basalt generate", "%s", err.c_str());
                return false;
            }
        std::vector<basalt::program::TierRoom> rooms(np);
        for (size_t i = 0; i < np; ++i) {
            const int dev = o.peer_devices[i];
            size_t fb = 0, tb = 0;
            {
                const basalt::core::OnDevice on(dev);
                cudaMemGetInfo(&fb, &tb);
            }
            const uint64_t reserve = ((uint64_t) std::max(o.peer_reserve_mib, 128) << 20) +
                                     (dev == o.peer_device ? (uint64_t) peer_split_bytes(d0) + peer_prompt_bytes() : 0);
            const uint64_t share = (uint64_t) std::count(o.peer_devices.begin(), o.peer_devices.end(), dev);
            rooms[i].bytes = fb > reserve ? ((uint64_t) fb - reserve) / share : 0;
            rooms[i].gbps = o.peer_gbps[i];
        }
        std::vector<std::pair<int32_t, int32_t>> ranked;
        std::vector<uint64_t> bytes;
        for (const auto& pr : profile)
            if (xcache.slot_of(pr.first, pr.second) < 0) {
                ranked.push_back(pr);
                bytes.push_back(basalt::core::PeerExperts::slot_bytes(pr.first));
            }
        const std::vector<int> owner = basalt::program::spread_experts(bytes, rooms);
        int64_t held = xcache.slots();
        for (size_t i = 0; i < np; ++i) {
            std::vector<std::pair<int32_t, int32_t>> pick;
            for (size_t j = 0; j < ranked.size(); ++j)
                if (owner[j] == (int) i) pick.push_back(ranked[j]);
            if (!tier(i).fill(pick, err)) {
                basalt::log::error("basalt generate", "%s", err.c_str());
                return false;
            }
            held += tier(i).resident();
            basalt::log::info("basalt generate", "peer GPU %d: %lld experts, %.2f GiB (tier %zu of %zu)", o.peer_devices[i],
                              (long long) tier(i).resident(), tier(i).gib(), i + 1, np);
        }
        basalt::log::info("basalt generate", "%zu peer tiers filled in %.1f s; with the primary's %lld that is %lld of %lld "
                             "on the GPUs", np, std::chrono::duration<double>(Clock::now() - tp0).count(),
                          (long long) xcache.slots(), (long long) held, (long long) (g.n_layers * g.n_expert));
        return true;
    };
    // what experts left in the file read through the OS file cache: every expert of the largest layer, and one prompt
    // chunk's reads for the lent slots the copy leaves out (sized below, with the lent slots)
    basalt::core::FileCache file_cache;
    for (int64_t l = 0; l < g.n_layers; ++l)
        file_cache.layer_bytes = std::max<uint64_t>(file_cache.layer_bytes,
                                                    (uint64_t) g.n_expert * basalt::kernels::cpu::expert_layout().blob_bytes(l));
    // --serve: free places in the RAM copy take the evicted experts (no exchange buffers)
    const bool adapt_fast_on = o.serve && o.adapt_every > 0 && o.adapt_swaps > 0;
    // ---- the host buffers serving takes at its peak, before the RAM copy reads the free memory: RAM held for the prompt
    // path's two PLE row buffers and a layer split's hand-off buffers at the largest chunk a prompt may be read in, and
    // the checkpoint blocks of every slot holding all the checkpoints it keeps
    {
        const int64_t chunk_max = o.prefill_auto ? auto_ceiling : o.prefill_chunk;
        bool ok = true;
        if (o.serve && chunk_max > 0) {
            for (int b = 0; ok && b < 2; ++b) ok = basalt::core::host_plan((size_t) chunk_max * (size_t) g.n_embd * sizeof(float));
            for (size_t i = 0; ok && i < stages.size(); ++i)   // the main card and every stage but the last hand rows on
                for (int b = 0; ok && b < 2; ++b)
                    ok = basalt::core::host_plan((size_t) chunk_max * (size_t) (g.hc * g.n_embd) * sizeof(float));
        }
        if (ok && o.serve && o.prompt_cache > 0) {
            const size_t keep = (size_t) (o.prompt_cache + 1) * (size_t) std::max(o.batch, 1);
            auto reserve = [&](const basalt::core::SessionState& u) {
                basalt::core::ConversationStateSizes z;
                std::string ze;
                return !basalt::core::conversation_session_sizes(g, u, z, ze) ||
                       basalt::core::CheckpointBytes::allocator_type::reserve(z.gdn, keep);
            };
            ok = reserve(ss);
            for (size_t i = 0; ok && i < stages.size(); ++i) ok = reserve(stages[i]->ss);
        }
        if (!ok) return fatal_start_error("out of host memory for the prompt path's and the checkpoints' buffers");
    }
    // the GPU cache's last slots are lent to the prompt path (and the elastic KV): their experts are kept in RAM too
    int64_t lend_from = -1;
    int64_t lend_chunk = o.prefill_chunk;
    if (o.prefill_chunk > 0 && d_res != nullptr && xcache.slots() > 0) {
        int64_t chunk = o.prefill_chunk;
        const int64_t k = serve_loans::plan_lend(chunk, xcache, g, ss, o.prefill_auto, auto_ceiling,
                                                (int) auto_lend_pct);
        if (k > 0) { lend_from = xcache.slots() - k; lend_chunk = chunk; }
    }
    // a layer split: the stages' caches are GPU tiers the RAM copy leaves out, except each one's last slots, which the
    // prompt path lends for the chunk the first card's loan was sized for
    std::vector<std::pair<int32_t, int32_t>> stage_held;
    uint64_t stage_lent_bytes = 0;
    for (const auto& stp : stages) {
        const int64_t first = lend_from >= 0
            ? stp->cache.slots() - serve_loans::cache_slots_for(stp->cache, basalt::prefill::Prefill::bytes_needed(g, stp->ss, lend_chunk))
            : stp->cache.slots();
        for (const auto& pr : stp->profile) {
            const int32_t slot = stp->cache.slot_of(pr.first, pr.second);
            if (slot < 0) continue;
            if (slot < first) stage_held.push_back(pr);
            else stage_lent_bytes += basalt::kernels::cpu::expert_layout().blob_bytes(pr.first);
        }
    }
    // The elastic KV's tail is not part of this plan.  Its slots hold experts only while no request has taken the VRAM
    // back, so keeping their copies in RAM from start-up pays for cells that a request may never need.  When the cells
    // are taken, relend() recomputes the loan against what is mapped then; the experts of the slots it displaces keep
    // a RAM copy only where the lend region's own copies reach (choose_resident_keep_from fills it from the end), and
    // the rest are read from the file like any expert no tier holds.
    // ---- the start-up picks for the settings the user left out (peer-exclusive, resident RAM, pool affinity and
    // size): one pure rule over what this machine and pack have, so a given setting is never replaced.  The pool is
    // built here, with the picks.
    {
        namespace bp = basalt::program;
        namespace cpu = basalt::kernels::cpu;
        const auto topo = basalt::platform::detect_cpu_topology(true, basalt::platform::CpuAffinity::All);
        bp::AutoInputs in;
        in.ram_total = basalt::platform::total_physical_memory();
        // the container-aware reading (a memory cap below the machine's RAM), the one the RAM copy is checked against
        in.ram_available = basalt::platform::available_memory();
        if (basalt::core::detail::HostMemory hm; basalt::core::detail::host_available_memory(hm) && hm.available > 0)
            in.ram_available = in.ram_available > 0 ? std::min(in.ram_available, hm.available) : hm.available;
        in.peer = o.peer_devices.size() == 1 && o.resident_cpu_experts;   // peer-exclusive: one tier card
        in.serve = o.serve;
        in.worker_cores = (int) topo.worker_cores.size();
        in.p_cores = topo.p_cores;
        in.e_cores = topo.e_cores;
        in.hybrid = topo.is_hybrid;
        in.cpu_quota = quota;
        const uint64_t lent_bytes =
            (lend_from >= 0 ? (uint64_t) (xcache.slots() - lend_from) * basalt::kernels::cpu::expert_layout().max_blob : 0) +
            stage_lent_bytes;
        file_cache.prompt_file_bytes = std::min<uint64_t>(lent_bytes, basalt::platform::kPromptFileReadBytes);
        in.file_cache = file_cache;
        in.complement_full = expert_total_bytes - std::min(expert_total_bytes, cache_fill_bytes);
        in.complement_peer_excl = in.complement_full - std::min(in.complement_full, peer_expert_room());
        // the RAM copy also holds the free places the adaptive swaps use (see set_spares)
        const uint64_t blob = basalt::kernels::cpu::expert_layout().max_blob;
        const uint64_t spares_full = adapt_fast_on ? (uint64_t) o.adapt_swaps * kSatBoost * blob : 0;
        const uint64_t spares_excl =
            adapt_fast_on ? (uint64_t) (o.adapt_swaps * kSatBoost + std::max(o.peer_adapt_swaps, o.adapt_swaps)) * blob : 0;
        // the lent slots' copies and the spares are kept as far as RAM allows: they do not decide whether the complement fits
        in.extra_full = lent_bytes + spares_full;
        in.extra_peer_excl = lent_bytes + spares_excl;
        in.floor_bytes = in.ram_available - basalt::core::ram_tier_room(
            in.ram_available,
            std::max(o.resident_headroom, basalt::platform::ram_reserve()) +
                basalt::core::pin_tracking_bytes(basalt::core::host_plan_bytes()),
            o.resident_pin);
        bp::AutoGiven& gv = in.given;
        if (!(in.peer && in.serve) || o.peer_exclusive_given) {   // not applicable, or given
            gv.peer_exclusive = true;
            gv.peer_exclusive_value = o.peer_exclusive;
        }
        if (!o.resident_cpu_experts || o.resident_budget_given) {
            gv.resident = true;
            gv.resident_gb = (double) o.resident_budget / 1073741824.0;
        }
        if (o.pool_affinity_given) {
            gv.pool_affinity = true;
            gv.pool_affinity_value = o.pool_affinity == cpu::PoolAffinity::All    ? bp::AutoAffinity::All
                                     : o.pool_affinity == cpu::PoolAffinity::PCores ? bp::AutoAffinity::PCores
                                                                                    : bp::AutoAffinity::Auto;
        }
        if (o.pool_workers_given && o.pool_workers > 0) {
            gv.pool_workers = true;
            gv.pool_workers_value = o.pool_workers;
        }
        const bp::AutoPlan plan = bp::choose_auto(in);
        auto_resident_bytes = plan.resident_bytes;
        if (plan.peer_exclusive_src == bp::AutoSource::Auto && plan.peer_exclusive != o.peer_exclusive) {
            o.peer_exclusive = plan.peer_exclusive;
            set_stream_all_min();
        }
        const cpu::PoolAffinity affinity = plan.pool_affinity == bp::AutoAffinity::All    ? cpu::PoolAffinity::All
                                           : plan.pool_affinity == bp::AutoAffinity::PCores ? cpu::PoolAffinity::PCores
                                                                                            : cpu::PoolAffinity::Auto;
        const std::string line = bp::auto_flags_line(plan);
        if (!line.empty()) {
            // the server reads the engine's status lines on stdout
            if (o.serve) { std::printf("%s\n", line.c_str()); std::fflush(stdout); }
            else basalt::log::info("basalt generate", "%s", line.c_str());
        }
        const char* wait_reason = periodic ? iq3::cpu_mismatch(setup, false) : "off";
        const bool yield = !wait_reason;
        pool_store.emplace(plan.pool_workers, affinity, yield);
        const char* placement = l3 ? iq3::cpu_mismatch(setup, true) : "off";
        if (!placement) {
            const bool overridden = o.pool_workers_given || o.pool_affinity_given;
            const auto masks = iq3::worker_masks(setup, plan.pool_workers, overridden);
            if (masks.empty()) placement = overridden ? "overridden" : "worker count";
            else if (!pool_store->place_workers(masks)) {
                pool_store.emplace(plan.pool_workers, affinity, yield);
                placement = "affinity unavailable";
            }
        }
        if (experiment) {
            basalt::log::info("basalt generate", "IQ3 setup %s, L3 %s, yield %s, auto ceiling %lld",
                              reason ? reason : "matched", placement ? placement : "on",
                              wait_reason ? wait_reason : "on", (long long) auto_ceiling);
        }
        auto& pool = *pool_store;
        if (pool.is_hybrid() && pool.affinity() != cpu::PoolAffinity::All) {
            const char* aff_str = pool.affinity() == cpu::PoolAffinity::PCores ? "p-cores" : "auto";
            basalt::log::info("basalt generate", "hybrid CPU detected (%d P-cores / %d threads, %d E-cores), pool workers: %d, affinity: %s",
                         pool.p_cores(), pool.p_threads(), pool.e_cores(), pool.workers(), aff_str);
        }
        char quota_note[64] = "";
        if (plan.pool_workers_src == bp::AutoSource::Auto && in.cpu_quota > 0 &&
            plan.pool_workers == (std::max)(1, (int) in.cpu_quota - 1))
            std::snprintf(quota_note, sizeof quota_note, " (quota %.2f CPUs)", in.cpu_quota);
        basalt::log::info("basalt generate", "%d expert-pool workers%s + the host thread%s", pool.workers(), quota_note,
                     o.no_pool ? " (UNUSED: --no-pool)" : "");
        pool.set_block_pipeline(o.pipeline_cpu);
        if (o.pipeline_cpu) basalt::log::info("basalt generate", "CPU IQ4_NL block pipeline requested");
        drive.d.pool = &pool;
    }
    auto& pool = *pool_store;
    std::vector<std::pair<int32_t, int32_t>> peer_only;   // experts only the peer holds (--peer-exclusive)
    uint64_t peer_only_bytes = 0;
    if (o.resident_cpu_experts && o.peer_exclusive && o.peer_device >= 1) {
        if (!open_peer(true)) return 1;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                if (peer.has(l, e)) {
                    peer_only.emplace_back((int32_t) l, (int32_t) e);
                    peer_only_bytes += basalt::kernels::cpu::expert_layout().blob_bytes(l);
                }
    }

    context.measure_pinned_share = measure_pinned_share;
    context.lend_pct_for_share = lend_pct_for_share;
    context.auto_lend_pct = &auto_lend_pct;
    context.kMaxAutoChunk = &kMaxAutoChunk;
    context.auto_ceiling = &auto_ceiling;
    context.open_peer = open_peer;
    context.adapt_fast_on = &adapt_fast_on;
    context.file_cache = &file_cache;
    context.lend_from = &lend_from;
    context.stage_held = &stage_held;
    context.pool = &pool;
    context.peer_only = &peer_only;
    context.peer_only_bytes = &peer_only_bytes;
    return split_plan(context);
}

}
