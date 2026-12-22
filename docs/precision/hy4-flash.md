# Hy4-flash precision

[简体中文](../zh/precision/hy4-flash.md) · [Model guide](../models/hy4-flash.md)

## Packing and inference

The Q3_K pack copies the quantized blocks. Of 41 routed layers, 22 use Q3_K gate/up and Q4_K down,
and 19 use Q4_K throughout. The embedding and attention projections are Q8_0. Engram rows contain
96 raw E4M3 values. Routing weights are FP32 and the vocabulary head is BF16.

Native GPU quantized matrix-vector products use Q8_1 activation blocks. The CPU expert path uses
the matching native CPU activation formats. The paths can differ in rounding and accumulation order.
Residual streams and their combination use FP32. With `--kv fp16` both attention types use FP16 cells.
With `--kv fp8` the indexed layers use FP8 cells and sliding-window layers retain FP16.

The optional `ablation` section contains pairs of FP32 directions for each of four streams at 43 positions.
When present, the engine projects out both directions sequentially after each block's Engram step,
before attention, and once before the output mixing step. This changes the predicted distribution.

## Development checks

On an RTX 4090 at 360 W, `hy4flash_kernels_parity` reproduced the host E4M3 normalization result
bitwise. Direction removal at width 3072 differed from a double-precision reference by at most
2.38e-7 absolute over the one- and eight-row test cases. The 32-head, 2,048-cell single-row
attention microbenchmark took 31.8 µs. These are kernel checks. End-to-end decode PPL and KLD
against a matching BF16 reference remain unmeasured.
