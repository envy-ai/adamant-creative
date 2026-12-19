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

- The packed file contains 857 pairs in the packer's target order. Each pair has two little-endian uint32 dimensions (input, output), then FP32 A and B, expert-major when routed. The packer converts B from PEFT rank-major columns. The loader converts grouped GDN value heads back to native tiled order.
- Long prompts use batched prefill. Use `--short-read 0` to request it even for short prompts. Decode uses verifier windows. The two paths can differ in rounding. Native projections and PLE add FP32 residuals. The router, shared gate, GDN alpha/beta and hyper-connections round merged weights to BF16 once. HC8 copies are regenerated. This can round away small updates.
- All routed experts execute on the GPU, including direct reads from pinned host memory. Gate and up corrections precede SwiGLU. The down correction uses the unquantized activation. The change in kernels and cache placement may affect both timing and output.

## Private RAM merge

Add `--lora-merge` to the command above to apply the updates once at load. This is lossy. Leave it off when evaluating small adapters. It requires room for the entire private expert arena plus the cache, temporarily holds the adapter on the GPU, and rejects mapped, shared and elastic expert storage. The loader updates native dense and output weights before packing their execution views. It merges the expert arena before filling the cache, frees the adapter and uses ordinary inference. Restarting discards the changes.

The log reports squared reconstruction error relative to leaving the original weights untouched for each quantized group. A value near 100% means the merge captured little of the requested change. This measures weight error only. In a full epoch 1 Rose merge the residuals were 85.87% for the quantized dense projections, 4.05% for the output head and 99.84% for the routed experts.

## Development checks

RTX 4090, 360 W. `build/lora_parity --bench` compares the projections to double precision, including grouped destinations, and checks BF16 rounding. Largest projection error was 4.61e−8. A ten-entry 2560→1280 decode update took 4.91 µs. The 193-row routed gather and update took 9.90 µs. Maximum prefill projection error was 4.51e−8. `build/lora_quant_parity` checks zero updates, reconstruction and scale fitting for nine native formats. `build/native_grouped_parity` reported zero failures. The unadapted and zero-strength runs reproduced the original 24 greedy and 2,047 sampled tokens. On an 81,530-token prompt with no prefix reuse, two rank-8 checkpoints took 18.95 and 18.61 seconds for prefill with separate FP32 updates. No BF16 reference PPL/KLD claim is made.
