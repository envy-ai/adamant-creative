# Hy4 generation plan

[简体中文](../zh/benchmarks/hy4-decode.md) · [Model](../models/hy4-flash.md)

Use the existing Q3_K pack. Leave the router's selections and expert weight bytes intact.

1. Record a control on the same GPU power limit with uncached and repeated text. Record decode
   time, tier hits, expert traffic, host waits, RAM and VRAM. Separate generation from prompt time.
2. Start CPU misses early. Reuse pinned buffers and overlap CPU work, resident GPU experts and
   bounded PCIe transfers. Evaluate AVX2 processing for the two K-quant formats on the host CPU.
3. Seed placement with prompt demand and age counts during decode. Promote only when reuse pays for
   moving both weights. Preserve the original RAM and VRAM homes across prompt workspace loans.
4. Replay stable GPU operations with CUDA graphs and test prefetching the next layer into L2 during
   CPU waits. Protect changing positions, rotary metadata, cache addresses and graph lifetimes.
5. Use the pack's own prediction block to draft tokens. Verify the window with the target. Fixed seeds
   use the target's ordinary draw at each absolute output index. For eligible unseeded requests use
   probability-ratio acceptance and residual sampling. Fall back to target draws for unsupported cases.
6. Compare explicit seeds with a fixed expert layout, check penalties, rejection, stop and prefix
   rewind, and test the sampled distribution separately. Measure accepted tokens per second on prose,
   including draft cost. Leave experiments that regress or need more validation opt-in.

## Development measurements

RTX 4090 at 360 W, Ryzen 9 5950X, Q3_K with directions, dynamic vision, 32,768 context and FP16 KV.
The matched runs used `--expert-cache 1800 --exp hy4_graph=1,hy4_l2=1,hy4_profile=1`.
Both used the early CPU start and AVX2 converter. Throughput includes drafting and rejected rows.
One run per mode, with a second draw of the same seeded sample. Different unseeded continuations
can have different expert locality.

| Task | Output tokens | Ordinary | Window 2 | Accepted / offered |
| --- | ---: | ---: | ---: | ---: |
| Librarian, greedy | 80 | 20.4 t/s | 21.2 t/s | 31 / 45 |
| Lighthouse, greedy | 192 | 20.0 t/s | 20.4 t/s | 74 / 107 |
| Lighthouse, seed 555 | 112 | 20.7 t/s | 21.4 t/s | 44 / 63 |
| Same seed repeated | 112 | 20.8 t/s | 22.7 t/s | 44 / 63 |
| Lighthouse, unseeded | 160 | 20.1 t/s | 19.4 t/s | 55 / 104 |
| Copy numbered lines | 96 | 16.4 t/s | 20.0 t/s | 47 / 48 |

The deterministic text matched byte for byte, including both seeded samples with frequency and
presence penalties. The red rectangle test stopped with the correct answer and reused 65 of 66
prompt tokens on repeat. Both runs peaked at 66.1 GiB host memory and used zero swap. VRAM in use
after the copy task was 19,017 MiB and 20,721 MiB respectively. The matched comparison isolates
drafting with fixed placement. Automatic placement can give the control more resident experts.

A three-row window on the same RTX 4090 at 360 W and 1,800 slots reached 21.8 t/s on the copy
task, 19.0 t/s on the greedy lighthouse prompt and 17.3 t/s on its unseeded 20-token shortlist.
The unrestricted and 64-token shortlist checks generated coherent text at 17.4 and 19.4 t/s.
The stop string cut the copy at the third line. Image reuse, retrieval and returning to the seeded
prompt passed. The restored text matched the original seeded control byte for byte. The probability
buffer for unrestricted sampling was added after the two-row comparison.

## Adaptive placement

Development A/B on the same RTX 4090 at 360 W, with automatic expert capacity and `--spec 0`.
The original binary and retention-only run had 2,639 slots. Adding two staging buffers left 2,637.
The last column combines `--expert-retention --expert-prefetch` and
`--exp hy4_graph=1,hy4_l2=1,hy4_profile=1`. CUDA graphs replay the sliding-window attention
block for single text rows. L2 prefetch targets the next layer's first query projection.
`hy4_profile` logs cumulative host timings, swaps and transfer bytes. CPU work overlaps GPU work,
so do not add CPU time to join or route time.

| Generation | Original | Retention | Combined |
| --- | ---: | ---: | ---: |
| Librarian | 20.2 t/s | 21.7 t/s | 21.3 t/s |
| Lighthouse | 20.2 t/s | 23.3 t/s | 23.9 t/s |
| Same prompt, unseeded | 20.1 t/s | 25.9 t/s | 27.0 t/s |
| Copy | 16.5 t/s | 17.8 t/s | 18.0 t/s |
| Lighthouse after image and retrieval | — | 28.5 t/s | 26.2 t/s |
| Lighthouse repeated | — | 28.7 t/s | 28.1 t/s |

These short runs used different continuations. The last two prompts had a warm placement history
and no original control. Retention alone increased the lighthouse hit rate from 57.5% to 65.2%
across the three greedy calls. The original first call hit 46.1%. Extra staging changes the hit-rate
denominator. Its run staged 7,306 rows and exchanged 2,132 experts. Retention alone exchanged
2,172 experts, moving 15.8 GB in both directions combined and waiting 893 ms for swaps across
the run. Both runs peaked at 65 GiB RAM with zero swap. A long retrieval prompt returned the code,
then reused 5,916 tokens after the question changed. The combined run borrowed and restored
1,670 MiB of expert slots. Immediate seeded repeats matched, but their wording changed after
intervening unseeded requests moved experts. Use retention for throughput and fixed placement
for seeded comparisons. These runs do not isolate a consistent benefit from the extra switches.

## Long-context baseline and follow-up plan

Shodan development runs, one RTX 4090 at 360 W, 5950X, 131,072 context, ten seeds (428–437),
speculation off. The same prose workload tokenized to 81,530 tokens on Qwen and 80,542 on Hy4.
Local evidence under `/d/adamant-experiments/rose-128k/` is in `ada-overnight-1220/qp-stock`
and `hy4-1222/{off,on}`. The binaries and model architectures differ. Rates divide total output
tokens by total decode seconds.

| Metric | Qwen3.8 Flash IQ3 | Hy4 Flash Q3_K |
| --- | ---: | ---: |
| Generation | 91.68 t/s | 15.52 t/s |
| Time per token | 10.91 ms | 64.43 ms |
| Routed layers × selections | 48 × 10 | 41 × 16 |
| Mean expert size | 1.95 MiB | 3.48 MiB |
| GPU slots | 7,492 | 850 |
| Hits / lookups | 91.1% | 16.5% |
| CPU routes / token | 41.35 | 547.77 |
| Estimated CPU weight bytes / token | 85 MB | 2,000 MB |

Hits exclude separately staged routes (13.37 per token for Qwen). Multiplying CPU routes by
mean expert size gives roughly 24× the weight bytes, an estimate independent of actual DRAM counters.
Hy4 used 7.5 GiB of FP16 KV. Its 850-slot cap reserved room for the matched prediction run.
Explicit seeds froze Hy4's adaptive exchanges despite retention being requested. The warm short
tests above had more slots and learned placement. The 200-token creativity task reached 16.18 t/s.
Prompt reuse worked on 80,541 tokens. The expert tier had no disk spill.

With window 3, prose reached 16.10 t/s (+3.7%) and creativity 16.82 t/s (+4.0%). Prose accepted
59.6% of offered drafts but verified 1.34 rows per emitted token. The prediction block and its
workspace cost about 1.9 GiB. All 20 full seeded answers differed across modes despite earlier short
matches. Investigate fixed-layout parity separately from changes to placement and KV precision.

1. Let explicitly requested retention learn on seeded calls. Provide a fixed-layout control. Keep
   ordinary target draws for seeds and exclude rejected draft rows from learning.
2. Compare FP16 and FP8 with automatic expert capacity. Protect the reserve, prompt loans and
   restores. Measure pressure from sliding-window cells, indexed KV and indexer history.
3. Adapt PCIe staging to measured wait cost, promote by demand and cost, and reuse placement across
   requests. Keep every selected expert and its original weight bytes.
4. Optimize CPU Q3_K and Q4_K, especially shared weight work across verification rows. Verify against
   the existing implementation and CPU reference at real geometry before enabling.
5. Investigate a smaller resident prediction tier. Measure draft cost, memory, acceptance and net
   decode throughput. Recheck seed and prefix behavior with and without speculation.

Use serial A/Bs with the saved workloads and counters. Check coherent retrieval and generation,
actual slots, RAM, VRAM, prompt reuse and output parity. Keep uncertain tradeoffs selectable.
25–35 t/s on long context is an exploratory target and remains unverified.

## Compact cache at 131,072 tokens

Development A/B on one RTX 4090 at 360 W with a Ryzen 9 5950X. Use the
[long-context settings](../models/hy4-flash.md#long-context) plus `hy4_profile=1`.
Each KV format starts with a fresh process, automatic expert capacity, no vision, no speculation
and the same 8 GiB conversation budget. No expert weights were requantized. The 5.72 GiB of
pinned local history and raw index projections is separate from the conversation budget.

For each format, draw 512 tokens for seeds 428 and 429 on the 80,542-token prose prompt.
Then draw 384 tokens per seed after inserting a repeated excerpt before the final 4,096 characters
of the user turn. The resulting stress prompt has 130,202 tokens. Its first call reuses 79,666.
Both repeats reuse all but the last prompt token. Rates pool output tokens over decode seconds.
The original 15.52 t/s control used ten full answers and different placement. These short runs
measure the combined changes. They cannot isolate each optimization or establish quality parity.

| Metric | FP16 | FP8 |
| --- | ---: | ---: |
| GPU KV | 1.8 GiB | 1.1 GiB |
| Expert slots | 3,144 | 3,358 |
| Expert RAM | 60.57 GiB | 59.84 GiB |
| Cold prose prefill | 958 t/s | 1,194 t/s |
| Prose decode | 24.25 t/s | 23.46 t/s |
| Near-full decode | 23.82 t/s | 25.52 t/s |
| Free VRAM after generation | 2,116 MiB | 2,114 MiB |
| Peak host memory | 76.2 GiB | 74.9 GiB |
| Restore 130,201 tokens | 704 ms | 653 ms |

Both runs switched to a key retrieval prompt, then returned to the near-full prompt.
Both recovered the key, restored the long checkpoint and matched their own first 60 characters
after restore. Neither used swap or file-backed experts. FP8 saved another 744 MiB for the index
layers. It won near capacity in this sample, while FP16 generated slightly faster on the original
prose prompt. Cold prefill favored FP8, but adding the last 50,536 tokens took 49.5 s versus
45.4 s for FP16. One prefill per mode does not establish a general speed advantage. The two formats
produced different text. No matching BF16 reference was available to score the change.

In a separate fixed-layout check at 850 slots and FP16, the original non-speculative server and
compact `--spec 3` with `hy4_mtp_slots=128,hy4_fixed=1,hy4_cpu=1` matched on 128 creative
and 96 story tokens with seed 428. The creative run accepted 55 of 97 draft tokens. It served
1,290 prediction expert hits and loaded 1,014 experts (3.08 GB). Draft expert VRAM fell
from 1,557 to 389 MB at a cost of 1,557 MB of pinned RAM. The 1,455 → 657 → 1,455 token
retrieval sequence returned the key on each turn, with 643 and 1,454 tokens reused after the cut.
The historical runs borrowed different expert slots during prefill. Their logical MMQ ordering
can now stay fixed during a loan. The short matches do not establish full seeded identity.

A separate 131,072-capacity smoke check on the same RTX 4090 at 360 W used compact FP16,
dynamic vision, retention, prefetch, graph replay, L2 prefetch, AVX2 and window 3 with 128 draft
slots. There were 2,418 trunk slots. Two 240-token draws on the same 69-token story prompt
gave 20.7 and 23.2 t/s. Adaptive placement changed the wording despite seed 428. The red rectangle
reused 65 of 66 tokens on repeat. A blue replacement reused 18 and changed the answer correctly.
Across those five calls the engine staged 1,426 trunk rows and exchanged 1,342 experts.

## Rotated integer cache comparison

Development runs on the same RTX 4090 at 360 W and Ryzen 9 5950X. The rotated modes use the
compact-cache procedure above, changing only `--kv` on a build with rotation support. FP8 and
FP16 numbers are from the preceding runs. Expert slots vary with available VRAM, so these
measurements include changes in expert placement. Each prefill has one sample and each decode
rate combines two seeds. The near-full prompt repeats some text to exercise capacity.

| Metric | FP16 | FP8 | INT8 ConvRot | INT4 ConvRot |
| --- | ---: | ---: | ---: | ---: |
| GPU KV at 131,072 | 1.80 GiB | 1.08 GiB | 1.08 GiB | 0.72 GiB |
| Expert slots | 3,144 | 3,358 | 3,357 | 3,462 |
| Cold 80,542 prefill | 958 t/s | 1,194 t/s | 1,009 t/s | 1,184 t/s |
| 80,542 decode | 24.25 t/s | 23.46 t/s | 24.45 t/s | 25.26 t/s |
| 130,202 decode | 23.82 t/s | 25.52 t/s | 24.65 t/s | 24.65 t/s |
| Restore 130,201 tokens | 704 ms | 653 ms | 649 ms | 631 ms |

Both rotated formats reused 130,201 tokens on repeat, retrieved the test key after a conversation
switch and restored the long prompt on return. With adaptive placement the first 136 and 118
characters respectively matched the first draw after restore. Peak host memory was 74.9 and
74.4 GiB with no swap or file-backed experts. The near-full rates coincide after rounding.
INT4 made another 360 MiB available at the cost of higher
[synthetic attention error](../precision/hy4-flash.md#rotated-integer-caches).
These samples do not show a consistent decode speed advantage for rotation near capacity.

The same RTX 4090 at 360 W also ran INT4 ConvRot with dynamic vision, window 3, 128 draft
slots and expert prefetch. Repeating the red rectangle reused 65 of 66 tokens. Changing the
rectangle to blue reduced reuse to 18 tokens and produced the correct new color.
