# Mistral 5 Nano

[简体中文](../zh/models/mistral5.md)

Mistral 5 Nano Preview ([NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview))
is a 95B mixture-of-experts model with about 7B active parameters. The `mistral5` adapter uses Basalt's native pack format,
Tekken tokenizer, DeltaProduct mixers, sparse attention, shortcut latent experts and MTP block.

## Pack and serving

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
bin/basalt serve --model models/Mistral-5-Nano-Preview-MXFP4.basalt --gpu 0 --expert-cache auto --kv fp8
```

For image input add `--vision dynamic`. For one peer expert storage card use `--gpu 0,1`. The primary card computes both
resident experts and selected expert blobs staged from mapped RAM or the peer card. Text and image prompts run in chunks of up to 2,048 rows. The loader reduces
the chunk size when VRAM is tight. Each layer stages a selected expert once per chunk. Decode uses short windows. The model currently supports one conversation slot, with up to three MTP proposals (`--spec 4`).
Conversation parking and expert-cache sleep/wake are unavailable. `--spec 0` runs without MTP.

The running server keeps six prompt checkpoints by default. An identical request reuses all but the last token.
An edited prompt can resume at the latest matching checkpoint, including a shared system prefix before `[INST]`
when it reaches `--prompt-cache-root` (default 2,048 tokens). The cache holds one chain of prefixes.
Images must match by position and embedding content. Restarting clears the cache.

Use `--prompt-cache N` to change the checkpoint count or `--prompt-cache 0` to disable reuse.
`--prompt-cache-every N` adds checkpoints every 16,384 fresh tokens by default, keeping image blocks whole.
Set the interval to zero to keep only boundary checkpoints. Each APEX Quality snapshot uses about 30.2 MiB of
host RAM plus token and image metadata. Attention rows stay in the existing device buffers.

The checkpoint converter accepts the consolidated release directly:

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir Mistral-5-Nano-Preview
python tools/convert/convert.py --checkpoint Mistral-5-Nano-Preview --out models/Mistral-5-Nano-Preview-MXFP4-BF16.basalt --workers 16
```

The published Basalt pack retains its MXFP4 expert and MXFP8 dense weight bytes and is approximately 55 GiB with vision.
The checkpoint converter preserves the original MXFP4 codes and scales and the original BF16 dense projections, so its
output is larger. The model weights are covered by Mistral's 5 Ecosystem Open-Weight License in the checkpoint.

The [NemoChonk Nano APEX Quality GGUF](https://huggingface.co/mudler/NemoChonk-Nano-95B-A7B-Abliterated-APEX-GGUF)
can also be packed for text and image inference. Its MXFP4 experts, Q6_K attention, Q8_0 feed-forward weights, head and embedding
are copied without requantization. Its FP32 weights remain FP32; the small BF16 indexer key matrices are widened exactly
for the fused indexer projection. The matching `mmproj.gguf` includes the Pixtral encoder and its FP32 image-break
embedding. All projector weight values are preserved. Its separate MTP file still requires integration.

```sh
python tools/convert/convert.py --gguf NemoChonk-Nano-95B-A7B-Abliterated-APEX-Quality.gguf --mmproj mmproj.gguf --out models/NemoChonk-Nano-APEX-Quality.basalt
bin/basalt serve --model models/NemoChonk-Nano-APEX-Quality.basalt --gpu 0 --expert-cache auto --kv fp8 --spec 0 --vision dynamic
```

For a text-only pack omit `--mmproj` or use `--no-vision`. The GGUF has its own expert routing distribution. If using an expert profile, provide one with the text trunk's 28 expert layers.

The port targets sm_86 and sm_89. GPU parity, model quality, peer transfers, image parity and performance are pending
hardware validation. See [precision](../precision/mistral5.md).
