# Qwen3.8 Flash-Next IQ3 optimization plan

[简体中文](../zh/benchmarks/qwen38-iq3-plan.md) · [Shodan cache capacity and seven-pool experiments](qwen38-iq3-cache.md)

The goal is faster single-request generation and cold prompt reads while preserving the model's routing and stored weights.
Keep all ten selected experts and their router weights. Leave `--route-prior` and `--route-tail-skip` off.
Keep base, live LoRA and already merged LoRA results separate. Tuning must never trigger a merge or requantization.

## Baseline

Historical development runs used one RTX 4090 at **360 W**, a Ryzen 9 5950X, 131,072 context, int8 KV,
`--spec 0`, a fixed expert profile and the same 81,530-token prose prompt. Medians for cold reads follow.

| Model | Runs | Chunk ceiling | Prompt tokens/s | Output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Base, including control-vector variants | 4 | 32,768 | 6,250 | 67.5 |
| Merged adapters | 13 | 8,192 | 4,571 | 64.5 |

At the same 360 W limit, output speed and GPU expert hit rate correlated strongly across 117 repeat generations
with merged adapters (Pearson r = 0.984). The configurations also differ in memory backing, placement and model updates.
These observations motivate experiments. They cannot predict the improvement from changing a single setting.

## When tuning applies

1. Respect explicit settings, including zero, for each affected option. Keep ordinary automatic sizing and dispatch as the fallback.
2. Keep the 5950X and desktop RTX 4090 as the baseline. Apply the [runtime checks](../precision/ada.md#flash-next-placement)
   to each experiment separately. Compare two groups of six cores, two of eight and four of six or eight.
   On asymmetric caches and single-group CPUs compare yielding alone. For prompt experiments, compare eligible
   cards at the same link rate and record the actual cache loan. Resolve the CUDA device after visibility filtering.
3. Scope the tuning to the tested Flash-Next expert layout, adapter mode, one active sequence and speculation off.
   Check current free RAM, VRAM, reserve, KV footprint and measured link rate before applying memory or transfer settings.
   Keep compute capability selection in `cuda_target.hpp`. Put OS topology and affinity operations in the platform layer.
4. Log the selected policy and reason once. Test the matching case and vary each input independently, including unknown
   IDs, a different GPU, a different CPU, one L3 group, a constrained process, a peer and explicit overrides.
   Every mismatch must preserve the ordinary defaults. Portable fixes and instruction dispatch use their own correctness
   and capability checks. They carry no machine-specific constants.

## Experiment order

1. **Measure and verify cache placement.** Use the same build for adapters and a base control.
   Compare fixed placement with the re-enabled adaptive tier. The historical commands explicitly disabled both
   adaptation flags. Omit those overrides in the adaptive arm. Check expert IDs, resident tables and adapter corrections
   through swaps, prompt loans and KV shrink/regrowth. Check Basalt `edbfb9420` for missing slot restoration.
   Fix any stale mapping before interpreting timings.
2. **Improve output speed with learned placement.** Use [basalt-probe](../probe.md) and `--expert-profile-save`
   on representative training requests. Cross shipped versus learned starting profiles with fixed versus adaptive placement.
   Evaluate on held-out prose and structured requests, including switches between them. Measure swap traffic, CPU wait,
   hit rate and time per output token. Pick by elapsed time. Isolate profiles by pack identity, adapter digest, scale,
   merge mode and cache budget. Keep the shipped profile untouched and fall back to it on a mismatch.
3. **Recover long-prompt throughput.** On one merged checkpoint compare bare auto with `--prefill auto:16384`
   and `--prefill auto:32768`, holding placement fixed. Bare auto caps private arenas at 8,192 in `load/resident_plan.cpp`.
   The explicit ceilings also change chunk balancing. Confirm the winner again with the same balancing policy.
   Retain the loan percentage limit, 128-slot floor and KV growth checks. Verify loaned experts refill from the merged
   arena. Test short requests and a near-full context before raising an automatic ceiling. Do not enable SSD eviction for merges.
4. **Reduce CPU stalls.** Compare unmodified scheduling, periodic yielding, and L3-aware worker placement separately
   using Basalt `402894d2f` as a reference. Compare worker counts using the existing probe. Reserve capacity for the host,
   derive masks from permitted physical cores and honor affinity settings. Never hard-code logical CPU numbers.
   Measure median and p95 token latency as well as per-layer worker time.
5. **Optimize one-token CPU kernels.** Profile AVX2 IQ2_S and IQ3_XXS gate/up and IQ4_NL down first.
   Benchmark the Q8_K activation packer from Basalt `555adadbe` separately. Preserve signed-maximum ties, rounding,
   block sums and the existing ISA checks. Compare single-token and multi-token rows separately. Defer wider tiles
   from `b083f6bda` unless the measured workload uses them. Record eligible transfers separately from cache hits.

## Follow-up comparisons

Use the [placement experiments](../precision/ada.md#flash-next-placement) independently before combining them.

1. Start with `iq3_pools`. Count moves across layers, verify slot bytes and residency after each loan, and compare
   equal output lengths with defaults. Replay the same workload with `iq3_profiles` on a separate writable prefix.
   Restart with the same adapter, then change adapter or scale and verify isolation.
2. Add `iq3_stage` separately. Compare one-token windows with and without staging. Record actual staged entries,
   CPU misses and latency after calibration, including windows that transfer nothing. Repeat with both options.
3. Use `iq3_exact` on repeated prompts with the periodic interval set to the full prefix. Check one cached prefix
   and one fresh token on replay. Compare the first read, suffix edits and a different explicit pin.
4. For [Mistral 5](../precision/mistral5.md), cross adaptive placement with both chunk sizes and record live slots,
   prompt and decode timing, cache hits, greedy replay and quality. Keep vision headroom in the memory budget.

## Acceptance

- Run matched ABBA development comparisons at **360 W**. Keep build options, adapter, prompt, seed, output budget,
  cache capacity, KV format and reserve fixed except for the variable under test. Reset placement and prefix state between
  cold trials. Report warm reuse separately. Repeat the baseline to measure noise.
- Use `--profile --decode-timing` for diagnosis and uninstrumented runs for speed. Record actual chunks, resident slots,
  peak memory, time to first token, prompt throughput, decode ms/window and passes/s. Compare each change alone, then together.
- Require a repeatable gain beyond noise without a material regression on the other workloads or memory pressure.
  Run CPU reference and kernel parity tests, microbenchmarks and pinned-placement greedy checks. If placement, chunking or
  arithmetic changes numerics, run the [decode quality gate](../precision/quality.md) with the matching reference.
  Report missing references and leave unvalidated tuning out of automatic defaults.

## Predicting expert transfers during generation

1. Compare single-token IQ3 staging alone with staging plus `iq3_predict=1`. Keep the profile, cache size,
   GPU power limit and prompts fixed. Use the same base or already merged pack in both arms.
2. Apply the next layer's router to the current FFN input. Copy at most one mapped, nonresident expert
   from its predicted top three. Alternate two slots in the existing scratch space so the current layer can
   still read its prediction. Keep these slots outside adaptive placement.
3. Match the prediction against the real route. Reuse its bytes directly on a hit, then split remaining
   misses normally. Ignore a wrong guess. Back off independently on inaccurate layers and periodically retry.
4. Check exact bytes, selected IDs, CPU and GPU assignments, cooldown and recovery. Compare generation
   time per token, useful copies, wasted copies and quality. Keep the experiment off by default.
   Permanent promotion still uses its own source because the scratch slots expire within the token.

Development ABBA on an RTX 4090 at **360 W** used the base IQ3_S pack, stock 48×512 profile,
7,492 initial slots, adaptive swaps, 131,072 context, int8 KV, `--spec 0`, staging and the
`basalt-bench` prose fixture with seed 428. Each window produced one token.

| Prediction | Passes/s, two runs | Mean ms/window | Tokens per run |
| --- | --- | ---: | --- |
| Off | 104.0, 103.8 | 9.62 | 1,200, 1,034 |
| On | 101.5, 101.6 | 9.85 | 1,200, 1,041 |

The router used 9,514 of 13,996 speculative copies (68%). Comparing only the first 1,000 windows
of each run also showed higher mean verify time with prediction (9.72 vs 9.53 ms at **360 W**).
The generated sequences and adaptive placements can differ. Leave prediction off for this workload.
