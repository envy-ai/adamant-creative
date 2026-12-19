# Flash-Next rank-8 LoRA

[简体中文](../zh/precision/lora.md)

Use a full IQ3-LoRA-v1 checkpoint trained on the matching 48×512 base. The packer needs Python 3.11+, NumPy and safetensors. It verifies the source digest and writes a separate QFNLORA1 file.

```sh
python tools/pack_qfn_lora.py CHECKPOINT rose.qla
bin/basalt --serve --model PACK.basalt --spec 0 --max-context 131072 --kv int8 \
    --expert-profile data/profiles/qwen4exp-48x512.prof --expert-cache 1950 \
    --lora rose.qla --lora-scale 1
```

Use one GPU and one text session with pinned expert memory, no speculation, no control vector and no disk conversation cache. Choose an expert cache that fits with the additional adapter and BF16 weights. Restart to change adapters. Strength 0 validates the layout and runs the original path. Strength 1 applies the learned update at alpha/rank = 16/8. The base file stays unchanged.

Both LoRA modes use the usual single-GPU adaptive expert cache by default. Set `--adapt-every 0` or `--adapt-swaps 0` for fixed placement. Swaps copy existing expert bytes and preserve router choices. CPU and GPU rounding can differ. Performance and quality checks with adaptation enabled are pending.

- The packed file contains 857 pairs in the packer's target order. Each pair has two little-endian uint32 dimensions (input, output), then FP32 A and B, expert-major when routed. The packer converts B from PEFT rank-major columns. The loader converts grouped GDN value heads back to native tiled order.
- Long prompts use batched prefill. Use `--short-read 0` to request it even for short prompts. Decode uses verifier windows. The two paths can differ in rounding. Native projections and PLE add FP32 residuals. The router, shared gate, GDN alpha/beta and hyper-connections round merged weights to BF16 once. HC8 copies are regenerated. This can round away small updates.
- Decode uses the base model's expert placement. The CPU pool reads routed FP32 factors from the mapped adapter file. Keep that file unchanged while the engine is running. Grouped GPU updates cover only the active entries of each plan and scatter down projections to their routed destinations. The fused expert paths that cannot apply the adapter are bypassed.
- Both tiers apply the rank-8 gate and up corrections to the base projections before SwiGLU. The down correction uses the unquantized activation. CPU and GPU base dots, activation quantization and FP32 reductions can differ. Cache placement can therefore change the generated text even with the same seed.

## Private RAM merge

Add `--lora-merge` to the command above to apply the updates once at load. This is lossy. Leave it off when evaluating small adapters. It requires room for the entire private expert arena plus the cache, temporarily holds the adapter on the GPU, and rejects mapped, shared and elastic expert storage. The loader updates native dense and output weights before packing their execution views. It merges the expert arena before filling the cache, frees the adapter and uses ordinary inference. Restarting discards the changes.

The log reports squared reconstruction error relative to leaving the original weights untouched for each quantized group. A value near 100% means the merge captured little of the requested change. This measures weight error only. In a full epoch 1 Rose merge the residuals were 85.87% for the quantized dense projections, 4.05% for the output head and 99.84% for the routed experts.

## Development checks

RTX 4090, 360 W power limit. `build/lora_parity --bench` checks projections against double precision, including empty and offset groups, destination order and BF16 rounding. A ten-entry 2560→1280 gate/up update took 4.74 µs and a 640→2560 down update took 4.26 µs. The 193-row prefill gather and update took 9.84 µs. `build/native_grouped_parity` passed. `build/pool_native_test` checks the CPU corrections against a scalar reference with one and 15 workers. Maximum absolute error was 0.000123 or less. `build/lora_quant_parity` covers the separate merge path.

Development comparison at the same 360 W limit, IQ3_S, Rose epoch 1 at scale 1, INT8 KV, 131,072 context, 2,500 effective expert slots, no speculation or prefix reuse. On an 81,530-token prompt, unprofiled decode over 128 tokens rose from 15.8 to 39.8 tokens/s. Prefill took 18.61 and 18.60 s respectively. The unadapted control reproduced all 128 sampled tokens.

On the same 360 W setup, forcing the original 128 tokens through both decode paths gave mean full-vocabulary KL(old ∥ hybrid) of 0.00407 nats, 124/128 top-1 agreement and continuation perplexities of 1.814 and 1.839. With the original GPU-only placement and host planner, the updated kernels reproduced all original logits exactly. This diagnostic uses tokens sampled from the old model. No matched BF16 reference was available for the adapted model.
