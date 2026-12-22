# Hy4 prompt processing plan

[简体中文](../zh/benchmarks/hy4-prefill.md)

1. Measure the current eight-row path on uncached text. Keep the same Q3_K pack, GPU power limit,
   context, vision settings and prompt for the comparison.
2. Process large chunks layer by layer. Batch attention and Engram lookups, group all routes by
   expert, and run Q3_K and Q4_K matrix products directly on the GPU. Overlap transfers with computation.
3. Bound scratch memory by available VRAM and temporarily borrow expert slots where needed.
   Restore their original contents before decode. Keep short prompts and low-memory cases safe.
4. Compare prompt speed, first-token latency, output and memory. Check image prompts, prefix reuse,
   chunk boundaries and decode after restoration. Report any numerical differences.

## Development measurements

One RTX 4090 at 360 W, Q3_K with the original E4M3 table, dynamic vision, FP16 KV, 32,768 context.
Each run used a greedy code retrieval question over project documentation. The longer cases include
repeated text. Rates count newly read tokens and exclude model loading. The first batched build and
the final build used different VRAM margins. SSD timing and cache warmth were uncontrolled.

| Newly read | Eight-row control | First batched build | Final build | Final read time |
| ---: | ---: | ---: | ---: | ---: |
| 3,346 | 28.3 t/s | 311.2 t/s | 667.4 t/s | 5.01 s |
| 8,451 | — | 677.2 t/s | 1,055.5 t/s | 8.01 s |
| 18,456 | — | — | 1,084.3 t/s | 17.02 s |

The final run returned the correct codes. Changing the question reused 18,456 tokens. Switching
between two images and back restored 313 of 314 tokens. The 80-token prose sample generated at
22.0 t/s versus 21.8 t/s on the control and differed in wording. The final process group peaked at
68.1 GiB RAM with zero swap. After generation, the card had 2,124 MiB free. The largest chunk
borrowed 4,151.5 MiB of expert slots. These are single observations on the same 360 W card.
