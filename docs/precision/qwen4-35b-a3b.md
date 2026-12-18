# Qwen4-35B-A3B precision

[简体中文](../zh/precision/qwen4-35b-a3b.md)

The Heretic conversion keeps the source expert quantization, slices the fused projections by output row,
and keeps the Q8_0 n-gram table. The converter's `--compat-bf16` option converts projections that require
BF16 storage. Qwen4 uses the existing GDN and sparse-attention arithmetic at the model's widths.

The TBrill Q4_K_M conversion keeps the source Q4_K and Q6_K expert projections and the Q5_0 n-gram table.
The grouped decode kernel reads Q4_K down projections directly and uses Q8_1 activations.
The conversion excludes the GGUF's trailing draft block from the 40 generation layers.

The Unbound Q6_K conversion keeps its Q6_K and Q8_0 expert projections and its Q8_0 n-gram table.
For layers with a Q6_K gate and a Q8_0 up projection, grouped CUDA decode runs each projection
with its native format and shares a Q8_1 activation. Prefill shares the MMQ Q8_1 scale layout.
The CPU tier quantizes the input as Q8_K for the gate and Q8_0 for the up projection.

Prompt processing and decode hash n-grams with the pack's own multipliers, head offsets and vocabulary
sizes. The loader checks those row ranges against the table.

See [How quality is measured](quality.md) for the BF16 comparison.
