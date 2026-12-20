# Mistral 5 Nano precision

[简体中文](../zh/precision/mistral5.md)

The adapter reads the native Mistral 5 Nano Preview pack or a losslessly packed checkpoint (see [model guide](../models/mistral5.md)). In the official release,
expert weights are already MXFP4. The reference must use those experts and the release's BF16 dense weights.

| Part | Storage and computation |
| --- | --- |
| Routed experts, including MTP | MXFP4, unchanged E2M1 nibbles and power-of-two scales. Q8_1 activations and FP32 sums, capped squared ReLU between up and down. |
| Dense projections and output head | MXFP8, E4M3 codes and power-of-two scales. Codes widened to FP16; Q8_1 codes widened to FP16; FP32 tensor-core sums and scale products. A checkpoint’s BF16 projection can also be stored and computed directly with FP32 activation and accumulation. |
| Router, latent projections, embedding | BF16 weights and FP32 activations; FP32 dot products. |
| DeltaProduct state and residual streams | FP32. |
| Sparse attention | FP8 KV by default, int8 KV optionally; FP8 indexer keys, FP32 accumulation. MTP's KV rows are BF16. |
| Vision | BF16 matrix products with FP32 accumulation. Patch embedding uses FP32; the GGUF merger also uses FP32 weights and products. |

The NemoChonk Quality GGUF's MXFP4, Q6_K and Q8_0 weight blocks are copied byte for byte. The Q6_K and Q8_0
matrix products use existing native kernels with Q8_1 activations and FP32 sums. The Q8_0 embedding is gathered to FP32.
The router and indexer head-weight matrix are FP32, with the indexer key's BF16 widened exactly to join that matrix;
these projections use the fixed-order FP32 MMVF kernel. Its residual coefficients and mixing matrices are already in linear form,
and its DeltaProduct stores signed decay coefficients and step-major K/V/beta rows. The adapter computes directly from
that representation. The GGUF's numerical quality requires comparison against the same fine-tuned GGUF in a reference engine.

The GGUF's Pixtral projector keeps its FP32 patch embedding, patch-merger and image-break tensors as stored, and its BF16
transformer and adapter weights as BF16. The FP32 patch and merger products use full FP32 arithmetic. The merger normalizes and
rearranges FP32 inputs and rounds the output activations to BF16 for the next projection. The projector supplies the
FP32 `[IMG_BREAK]` row, and `[IMG_END]` is gathered from the text embedding in its stored format.

The port preserves all source weight values. Prompt chunks larger than 16 rows use MMQ for supported Q6_K and Q8_0 projections.
MMQ packs Q8_1 activations for tiled products. Its scale handling and FP32 reduction order can change rounding and token
choices relative to decode MMVQ. The router stays FP32 on the GGUF. Prompt chunks commit the recurrent state in order.
RAM and peer experts are staged onto the main GPU. Prompt groups share each MXFP4 block across up to four routed pairs.
The kernel expands each code to twice its signed value in an INT8 register and halves the block scale. Packed integer
dots keep the same FP32 accumulation order and original pair indices as the decode kernel. Whole accepted windows keep the computed FP32 DeltaProduct state; partial
acceptance replays the accepted prefix from the previous state. The MXFP4 reduction order differs from Basalt's
Blackwell kernels. The `mistral5_kernels_parity` program includes scalar references and real-geometry microbenchmarks.

Prompt checkpoints commit the last prompt window and copy the FP32 DeltaProduct state, convolution history and
optional MTP hidden row byte for byte. Resuming discards later window and draft state. No weights or KV rows are
converted. Chunk boundaries and reuse of previously decoded rows can affect rounding relative to a cold read.
`mistral5_prompt_cache_test` checks greedy replay and reuse counts on a model pack.

Two independent, single-session experiments require one GPU and an unfrozen cache.

- `--exp m5_adapt=1` fills an unprofiled tier from the first large prompt chunk in descending usage order.
  Short windows may promote one requested expert per layer when its decayed count exceeds a cold resident's
  by at least two. Every expert needed in that window keeps its slot. The incoming copy replaces an ordinary
  staging transfer. The router, MXFP4 bytes and computation order stay unchanged.
- `--exp m5_prefill=4096` requests larger prompt chunks when the context fits and the session, vision and
  staging budgets leave at least seven eighths of the regular expert slots. Check chunk rounding and decode
  speed separately. Measure both experiments alone and together on cold and cached prompts, including images.

Validation is pending on actual GPUs. Record the enforced power limit for every profile, repeat greedy decoding at
multiple window widths, and measure PPL, KLD and top-1 agreement against the release reference through the decode path.
The upstream scorer's reference and corpus are in [Basalt's quality dataset](https://huggingface.co/datasets/jesdga/basalt-quality-v2).
Adamant's existing quality harness uses the llama.cpp base-file format, so a compatible reference must be prepared for this model.
