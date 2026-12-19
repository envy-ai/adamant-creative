# Qwen3.8 Flash-Next IQ3 optimization plan

[简体中文](../zh/benchmarks/qwen38-iq3-plan.md)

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
2. Require a positive runtime match for any default derived from this machine. Check the CPU brand and CPUID
   (Ryzen 9 5950X, AMD family 25 model 33), 16 available physical cores in two disjoint eight-core L3 groups,
   and one selected desktop RTX 4090 (PCI vendor/device `10de:2684`, 24 GiB class). Resolve the selected CUDA
   device after visibility filtering. Exclude peer tiers, layer splits, incomplete topology and restricted core sets.
   A matching core count, GPU name substring or compute capability alone is insufficient.
3. Scope the tuning to the tested Flash-Next expert layout, adapter mode, one active sequence and speculation off.
   Check current free RAM, VRAM, reserve, KV footprint and measured link rate before applying memory or transfer settings.
   Keep compute capability selection in `cuda_target.hpp`. Put OS topology and affinity operations in the platform layer.
4. Log the selected policy and reason once. Test the matching case and vary each input independently, including unknown
   IDs, a different GPU, a different CPU, one L3 group, a constrained process, a peer and explicit overrides.
   Every mismatch must preserve the ordinary defaults. Portable fixes and instruction dispatch use their own correctness
   and capability checks. They carry no machine-specific constants.

## Experiment order

1. **Measure and verify cache placement.** Use the LoRA branch for adapters and a same-build base control.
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
   from `b083f6bda` unless the measured workload uses them. Revisit PCIe balancing only if traces show eligible transfers.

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
