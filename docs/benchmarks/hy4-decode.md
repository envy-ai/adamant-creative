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
