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
