# Shodan · Qwen3.8 Flash-Next IQ3 expert cache

[简体中文](../zh/benchmarks/qwen38-iq3-cache.md) · [IQ3 optimization plan](qwen38-iq3-plan.md)

**First decision — can more experts stay resident at full context?** Replay the stock packing on the CPU,
then measure the minimum free VRAM through a full-context run at `--expert-cache 5750`. If safe, compare
one small increase with 5750 before adding any engine code. If no extra slots survive KV growth, move
straight to redistributing the same bytes. Optimize elapsed decode ms/token. At **360 W**, moving from
92.59 to 100 tokens/s at 128K would require saving 0.800 ms/token. Treat that as a stretch goal.

## What the sweep established

Shodan development runs used one RTX 4090 at **360 W**, build `9673a416d`, base
`Qwen3.8-FN-GSQ-RCO-abliterated-IQ3_S.basalt`, int8 KV, 131,072 capacity, `--spec 0`,
no adapter or control vector, normal top ten, adaptive swaps, `iq3_pools=1`, `iq3_stage=1`,
prediction off. Each direction started from the stock profile, warmed up once, then carried placement
between lengths. Each length had three 512-token generations per direction, seeds 428–430.

| Prompt tokens | Decode tokens/s | ms/token | CPU experts/token | Staged experts/token |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 99.87 | 10.013 | 38.07 | 9.25 |
| 16,384 | 101.71 | 9.832 | 33.35 | 7.50 |
| 32,768 | 100.02 | 9.998 | 35.39 | 7.98 |
| 65,536 | 98.31 | 10.172 | 34.53 | 8.02 |
| 98,304 | 95.26 | 10.498 | 35.49 | 8.19 |
| 130,552 | 92.59 | 10.800 | 35.93 | 8.54 |

The local evidence is in `/d/adamant-experiments/rose-128k/qwen-ctx-1220-9673a416d-v2/`.
Use `results.json`, `meta.json`, `qwen_ctx.py`, both argv files and engine logs. For this single GPU,
CPU entries equal lookups minus hits. Staged entries equal 480 × generated tokens minus lookups.
Reconcile against the staged counts in the logs. The harness's `other` records RAM blob reads.
For new runs capture the [final DONE field](../../src/program/serve/request_finish.cpp) for offloaded entries.

Within each length, subtract the group means of hit/lookup percentage and ms/token. Across 36 trials
at **360 W**, Pearson r was −0.938 and the slope was −0.244 ms/token per percentage point.
Staging changes the denominator, and identical seeds can yield different sequences. This association
cannot price an extra slot. Both kinds of miss were slightly less frequent at 128K than 4K even though
decode took 0.787 ms/token longer. Measure the context-dependent work separately.

## Existing packing and adaptation

[Cache sizing](../../src/models/qwen4exp/load/cache_size.cpp) budgets the requested count times the
largest padded blob and caps it by available memory. It walks the ranked profile until the next expert
no longer fits. [Slot offsets](../../src/core/expert_cache.cpp) use 256-byte alignment. Replaying
`experts.layout` against [the stock ranking](../../data/profiles/qwen4exp-48x512.prof) gives the following
initial inventory at 5750, matching 7,492 logged slots and 15,307,033,600 packed bytes.

| Gate/up · down | Bytes/slot | Layers | Slots | Extra slots at 5775, uncapped |
| --- | ---: | ---: | ---: | ---: |
| IQ2_S · Q2_0 | 1,510,400 | 5 | 801 | 5 |
| IQ3_XXS · Q2_0 | 1,715,200 | 3 | 481 | 3 |
| IQ3_S · Q2_0 | 1,868,800 | 1 | 163 | 2 |
| IQ2_S · IQ4_NL | 1,971,200 | 15 | 2,324 | 8 |
| IQ3_XXS · IQ4_NL | 2,176,000 | 14 | 2,167 | 13 |
| IQ3_S · IQ4_NL | 2,329,600 | 9 | 1,417 | 3 |
| IQ4_XS · IQ4_NL | 2,662,400 | 1 | 139 | 0 |

[rank_compatible](../../include/basalt/models/qwen4exp/iq3_decode.hpp) already weights recent usage by
smoothed layer CPU cost with a bounded multiplier. [Adaptive swaps](../../src/models/qwen4exp/serve/tiers.cpp)
exchange experts within identical byte sizes so device slots and RAM homes fit. Layers 21 and 47 each
have a size to themselves. Verify their marginal demand before giving either more space. Slot counts
alone cannot identify an overfunded pool.

## 1 · Establish the safe capacity range

The **360 W** baseline loaned 4,120 slots (7.77 GiB) for prefill and kept all 7,492 slots when
[elastic KV](../../src/models/qwen4exp/serve/kv.cpp) grew to 131,072 cells. One full-KV sample showed
2,246 MiB free with 2,048 MiB reserved. That leaves only 198 MiB at that instant.

| Requested | Uncapped stock slots | Additional packed MiB |
| ---: | ---: | ---: |
| 5750 | 7,492 | 0 |
| 5775 | 7,526 | 64.4 |
| 5800 | 7,558 | 127.6 |
| 6000 | 7,820 | 635.2 |
| 6250 | 8,148 | 1,269.9 |

1. Repeat 5750 with fresh processes. Record allocator peaks and free-memory minima at load, graph
   capture, largest prefill scratch and loan, restore, full KV, decode, contraction and regrowth.
   Check pinned RAM, host spares, other VRAM users, actual slots and bytes per size at each boundary.
2. Choose the largest small step covered by the worst minimum above reserve after subtracting observed
   run-to-run variation, allocation rounding and any unmeasured transient allocations. If uncertain,
   stay at 5750. Screen 5775 first if only the 64.4 MiB step fits. Keep the reserve intact. Defer 6000 and 6250 until independently demonstrated headroom
   covers them. Never infer safety from startup free memory or reduce the reserve to force a fit.
3. Screen 5750 versus the candidate at 130,552 input tokens first, then 4K. Use the paired protocol below.
   Stop on reserve breach, allocation retry, unexpected spill, lost expert home, failed restoration,
   or no increase in usable full-KV slots. Revert to 5750. If the safe increment is too small to measure,
   report an inconclusive capacity test and prioritize the fixed-byte comparison.

## 2 · Price the seven pools before changing allocation

Proposed diagnostic work, disabled for timing runs. Collect per-layer, per-expert counts in fixed
256-token windows, including the first window, and aggregate by exact blob size.

- Record allocated, loaned and usable slots and bytes, all routed IDs, resident hits, CPU jobs,
  staged jobs, promotions, evictions, deferred moves, churn and bytes in each direction. Report all
  three execution shares over all routed entries. Keep prompt traffic separate.
- Measure the time the combine actually waits for CPU results or staged GPU work. Mark the last branch
  to finish. Count overlapping waits once. Include copy, compute and swap overhead that delays decode.
  Raw CPU service time and wire time overstate savings when other work hides them.
- Replay training traces with one more or fewer slot per pool, rerunning the staging split and
  adaptation. Estimate marginal value as the reduction in exposed time minus added movement cost,
  divided by aligned bytes and output tokens. Compare the best excluded candidates with the weakest
  residents, including uncertainty across sessions. Test predictions against timed runs.

## 3 · Repack offline at constant bytes

1. Collect an `ai_rpg` training ranking with `--expert-profile-save` on separate sessions. Hold out entire
   stories and structured tasks, including transitions between them. Keep stock and learned files separate.
   [Profile loading](../../src/models/qwen4exp/load/cache_size.cpp) can reuse a saved ranking on startup.
   Use fresh save prefixes per arm and direction, verify the logged starting file and freeze evaluation inputs.
2. Compare stock with learned ordering within the stock pool counts. Then hold the learned order within
   each pool fixed and change only the counts. Allocate small bundles to maximize net time saved under
   the same packed-byte ceiling. Preserve a floor per pool and charge all alignment and unusable tails.
   For example, one 1,510,400-byte slot plus one 2,176,000-byte slot exactly funds one 1,715,200-byte
   slot plus one 1,971,200-byte slot. Choose direction from training data.
3. Express each candidate as a complete ranking with a consistent inverse table. Keep the selected prefix
   within budget and verify the next entry stops packing. Match effective bytes and tail loan exposure,
   log any rounding differences and confirm counts after restore. Restart for each profile because
   [in-session profile replacement](../../src/models/qwen4exp/serve/tier_profile.cpp) requires uniform sizes.
   Cross fixed and adaptive placement to separate startup gains from sustained gains.
4. Stop if the predicted gain vanishes on held-out runs. Prefer static budgets if they hold across tasks.

## 4 · Consider live redistribution only after a measured offline win

Require repeated reversals in which pools benefit as workloads change. Start at request boundaries
after loans return. Require a persistent advantage over several windows, charge eviction, copying,
synchronization and graph rebuild time, cap bytes moved and impose a cooldown. Skip changes that
cannot repay their cost before the next likely workload change.

Drain GPU and host work, validate destination capacity and RAM homes, and retain the old mapping until
the replacement is verified. Rebuild offsets, residency and pointer tables, pool membership, loan and
KV boundaries together. Recapture any graphs referencing changed addresses. Publish only after copies
land and byte checks pass. On failure restore the prior mapping or reload the known-good profile.
If both states cannot coexist safely, use restart-only repacking. Never swap unequal blobs in place.

## Measurement and decision rules

- Match the sweep's **360 W** power limit, build, pack, profile, settings and prompts. Change one variable
  at a time. Run ABBA with independent starts, matched warm-up, context order and seeds. Repeat in reverse
  length order. Report cold starts, warm repeats and steady decode separately. Confirm winners across all
  six lengths and on held-out prose and structured requests. Treat sessions as the independent units.
- Report paired ms/token, passes/s, median and p95 latency, first-token time, prompt throughput, memory
  minima and movement bytes. Use equal output lengths or time the same number of initial tokens,
  retaining early stops separately. Profile in separate diagnostic runs.
- Proposed go criteria at **360 W** are at least 1% lower paired 128K ms/token beyond baseline repeat noise,
  a paired 95% interval excluding zero after enough independent repeats, and no regression above 2% in
  short or structured decode, p95 latency or prefill time. Reject any unsafe memory behavior.
- Verify all ten real picks and weights on identical inputs, exact stored bytes, unique slot ownership,
  CPU/GPU parity and pinned-placement greedy replay. Exercise loan, eviction, prompt restore and KV
  resize cycles. Placement can change rounding. Require [BF16 PPL/KLD and top-1 checks](../precision/quality.md)
  through the actual single-token path before changing defaults. Verify the gate reaches that path.
- If capacity and repacking stall, profile CPU versus PCIe staging by miss count, then attention and KV
  reads at matched lengths and routing pressure. Isolate exposed time before tuning either path.
