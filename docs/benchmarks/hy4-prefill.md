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
