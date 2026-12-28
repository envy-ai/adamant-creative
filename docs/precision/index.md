# Precision

[简体中文](../zh/precision/index.md)

**Adamant:** the Ada port's paths and their validation state are in [Ada execution and validation](ada.md),
which also lists the open Ampere (sm_86) work.
Adamant's own measurements are in the [README](../../README.md#measured-on-ada). The pages below describe upstream
Basalt on Blackwell; their setup and numbers are not Adamant results.

Each model has one page for what it computes in and what each rounding costs. The method is shared.

- [Qwen3.8-Flash-Next](qwen38-flash-next.md): stages, prefill, the measured costs, drafting and the lossy flags.
- [Flash-Next LoRA](lora.md) covers batched prompt processing and the precision cost of merging in memory.
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) conversion and inference formats.
- [Qwen3.5 MoE](qwen35moe.md) GGUF packaging, runtime and vision.
- [Mistral 5 Nano](mistral5.md): Adamant MXFP arithmetic and pending validation.
- [How quality is measured](quality.md): the gate, the BF16 reference, greedy identity and reproduction commands.

## Generation guards

[Generation guards](../generation-guards.md) copy recurrent, convolution, PLE and
attention indexer state without conversion. Positional KV stays in place. Replay
uses ordinary single-token decode, including its penalty history. The guard changes
token selection when it corrects a branch. Adaptive expert placement and prompt
reprocessing can change subsequent rounding. Compare rewinds against an immediate
replacement with the same expert placement. The kernels and arithmetic are unchanged.

[Confidence logging](../slop-benchmark.md) reads the selected token’s FP32 logit from the same full output row as its log probability, before sampling adjustments. Only raw-logit thresholds request this extra transfer. Scoring uses the existing normalization and introduces no new sampling draws, rounding or kernel changes.

[Token entropy](../configuration/sampling.md) uses FP64 sums of softmax weights and their log-weighted values, then reports bits in FP32. Log probabilities retain the FP32 rounding of each block's weight sum. Computing entropy does not change sampling or token selection.
