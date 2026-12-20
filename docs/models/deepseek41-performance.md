# DeepSeek V4.1 performance plan

[简体中文](../zh/models/deepseek41-performance.md)

## Goal

Reduce expert transfers during generation and repeated reads during long prompts. Preserve
packed weights, router choices and memory reserves. Each experiment is independent and off
by default. Start from the [standard configuration](../model-file.md#deepseek-expert-placement).

## Implementation

1. `--expert-retention` uses recent demand to choose transfers and the prompt tail to seed
   returning GPU slots. Protect busy slots and require stronger evidence for promotions
   that would send an evicted expert back to RAM.
2. `--prefill-chunk-limit 4096` or `--prefill-chunk-limit 8192` allows larger batches on a
   24 GiB card. Budget the workspace before placing experts, lend temporary GPU copies
   for prefill and restore them for decode. Halve chunks on memory pressure. More experts
   may stay on disk.
3. `--expert-prefetch` learns which routes precede file accesses two layers ahead or on the
   next token. Send bounded read-ahead hints from a worker. Skip resident experts and keep
   demand reads independent. Predictions stay in memory.

## Validation

- Check admission, aging, protected slots, prediction confidence, budgets, chunk fitting and
  parsing in CPU tests. Run DeepSeek GPU parity tests.
- Fix the IQ2_XXS pack, Q8_0 Engram, context, RAM reserve and GPU power limit. Alternate the
  baseline and each candidate in ABBA order on short turns and prose spanning several chunks.
  Test the combination too. Disable prompt caching and learning for cold comparisons, then
  repeat with prefix reuse and identical saved counts.
- Compare first-token latency, prefill throughput, decode window time, passes per second,
  transfer bytes, file accesses, hint matches, peak RAM, VRAM and disk use.
  Matching predictions alone do not establish a speedup.
- Check greedy identity at fixed placement for read-ahead. Check coherence and run the
  [BF16 quality gate](../precision/quality.md) for changes to placement or chunking.
