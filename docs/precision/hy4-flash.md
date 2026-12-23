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

## Rotated integer caches

The default `--kv int8-convrot` and optional `--kv int4-convrot` change indexed attention in the trunk and the
prediction block. Local windows retain FP16. These switches work on the KV cache during inference.
They leave model weights and expert routing logic unchanged.

Split the 512 normalized latent channels into two groups of 256. Each group uses the tensor product
of four copies of `(J - 2I) / 2`, where J is the 4 × 4 all-ones matrix. This regular Hadamard
transform is orthogonal and self-inverse. Rotate the absorbed queries in the same basis. The same
latent codes supply keys and values. Apply the transform once more to the weighted result before
the value projection. The 64 rotary position channels stay in BF16 as in the FP8 cache.

| Format | Block size | Scale | Signed codes | Bytes per row including positions |
| --- | ---: | --- | --- | ---: |
| INT8 | 128 | FP32 peak / 127 | −127 to 127 | 656 |
| INT4 | 32 | FP16 peak / 7 | −7 to 7 | 416 |

Each block uses its absolute peak. Round with the stored scale to nearest even, clipping to the
signed range. A zero scale encodes zero throughout. INT4 stores the signed code plus eight with
the even channel in the low nibble. Prompt attention expands a tile to FP16 and decode expands
selected codes to FP32. Checkpoint IDs distinguish all formats even when row sizes coincide.
Quantization is lossy. Switching formats can change outputs and automatic expert placement.
See the [cache tests](../benchmarks/hy4-decode.md#rotated-integer-cache-comparison).

On an RTX 4090 at 360 W, the synthetic 32-head attention test measured relative RMS error
against unquantized FP32 attention over the same 12 queries. It includes a zero latent and an outlier.

| Format | Relative RMS error |
| --- | ---: |
| FP16 | 0.0305% |
| FP8 | 2.737% |
| INT8 ConvRot | 0.653% |
| INT4 ConvRot | 9.888% |

The test compares the complete attention result, including arithmetic differences between kernels.
It does not measure text quality. The packed-row CPU reference and single-row GPU comparisons
passed for selected spans up to 2,048 cells. A 32-head rotation took 1.7 µs for one token.
The matching BF16 model reference was unavailable for end-to-end PPL and KLD.

## Vision and positional state

The projector is copied unchanged into the pack. At load time the encoder rearranges the FP32 merge
convolution and output projection for BF16 matrix products, rounding the working copies to nearest
even. Attention uses FP16 queries, keys and values. Images include learned newline embeddings.
The cache records time, row, column and an image flag per position to restore rotary positions and
Engram history after a rewind.

Sizing slots by expert bytes can change which device runs an expert and therefore the greedy output.
Fused residual mixing and RMS normalization matched the separate kernels bitwise at one and eight
rows with coefficient strides of 4 and 24.

## Batched prefill

The GPU uses the original Q3_K and Q4_K blocks and quantizes activations to Q8_1 for MMQ.
The routed gate is capped and the up projection is clamped before SwiGLU. Expert results are
scattered back to routing order for the FP32 sum. GPU placement, activation rounding and reduction
order can change the output. Batched FP16/FP8 attention uses FP16 queries and probabilities.
The batched indexer splits its queries into high and low FP16 components, so close scores can change
which cells are selected. Decode still runs the small-window kernels.

On an RTX 4090 at 360 W the 128-row grouped MMQ test measured relative RMS errors of 0.005397
(Q3_K) and 0.005608 (Q4_K) against CPU dots, and 0.000216 and 0.000772 against native MMVQ.
The 9- and 128-row query projections and cache writes matched the separate reference steps bitwise
for FP32, FP16 and FP8 caches.

## Development checks

On an RTX 4090 at 360 W, `hy4flash_kernels_parity` reproduced the host E4M3 normalization result
bitwise. Direction removal at width 3072 differed from a double-precision reference by at most
2.38e-7 absolute over the one- and eight-row test cases. The 32-head, 2,048-cell single-row
attention microbenchmark took 31.8 µs. These are kernel checks. End-to-end decode PPL and KLD
against a matching BF16 reference remain unmeasured.

On the same RTX 4090 at 360 W, GPU versus CPU output relative L2 error was at most 0.00435 across
two synthetic encoder grids. The newline embeddings matched the file exactly. The two-layer test
encoder took 2.114 ms for 40 × 24 patches including transfers.

## Generation and verification

The CPU can use the existing AVX2 Q8_K activation converter before Q4_K down projections with
Q3_K or Q4_K gate weights. Packed weights stay unchanged. With
`--exp hy4_cpu=1` the clamped 1536-wide path reuses unpacked Q3_K gate/up weights across rows
and shares Q4_K gate/up and down work on multiple rows. The single-row Q4_K path is unchanged.
On a Ryzen 9 5950X (CPU only), `hy4_kq_test` matched the AVX2 dots and clamped results bitwise
for groups of 1, 2, 3, 4, 8 and 9. With four rows the Q3_K gate/up time fell from 637 to 398 µs
and Q4_K from 508 to 428 µs. These are isolated kernel measurements.

Staging and exchanges can change activation rounding. A supplied seed still selects ordinary
target draws. Explicit retention or prefetch allows placement to change even for seeded requests.
Use `--exp hy4_fixed=1` with identical slot counts, cache history and prompt chunks to compare
fixed placement. Workspace loans retain the original device ordering for MMQ groups. Neither a seed
nor fixed placement guarantees identical answers across different kernel paths.

`--exp hy4_compact=1` moves older local cells and raw FP32 index projections to pinned RAM.
Sliding layers use a 512-row window plus a 128-row tile on the GPU. Writes preserve the exact
cell bytes. A rewind beyond the resident range reloads the needed rows. The full pooled index
and indexed KV remain on the GPU. Checkpoint formats and their RAM sizes are unchanged.
Changing `--kv fp16` to `--kv fp8` separately changes indexed cell precision. Either choice can
change automatic expert placement.

`--exp hy4_mtp_slots=N` uses the same grouped prediction kernel on the same selected experts.
Only residency changes. The pinned source is byte-identical to the packed expert section.

For `--spec 2` through `8` the prediction block has separate KV and shares the vocabulary projection.
It observes up to the last 128 text rows of a prompt chunk. Images, restored prefixes and gaps can
restart its local history. The target retains the full context. Only committed tokens advance the
target sampler and penalty history. Rejected positions are overwritten on the next window.

An explicit seed uses ordinary target draws at each position. A draft continues the window only on
a match. Eligible unseeded streaming and non-streaming requests use the post-filter target probabilities
`p` and recorded proposal probabilities `q`. Accept a proposal with probability `min(1, p/q)`.
On rejection sample from normalized `max(p-q, 0)`. This preserves the target distribution in exact
arithmetic. For `top_k` from 1 to 32 the verifier copies only the retained list. Longer lists and
unrestricted sampling use the sorted sampler's full distribution. Greedy decoding, bias, grammar,
guards and scoring use ordinary verification. Floating-point changes can still affect close decisions.

In development checks on an RTX 4090 at 360 W with a Ryzen 9 5950X, the AVX2 converter matched
the reference on 200,000 random vectors. For 2,560 floats it took 0.543 µs versus 2.017 µs.
The Q8_0 prefetch test left 3,342,336 bytes unchanged and took 1.680 µs. The sampler passed
the CPU distribution check over 200,000 draws for each verification path and GPU probability
checks for both retained lists and full distributions. See [generation measurements](../benchmarks/hy4-decode.md)
for the matched seeded outputs. A matching Hy4 BF16 scoring base was unavailable.
