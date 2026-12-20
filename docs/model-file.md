# `.basalt` model file

[简体中文](zh/model-file.md)

A model is one file. It holds everything the engine, the server and the vision sidecar load: the weights, the
tokenizer and chat template, the MTP drafter, the 8-bit hyper-connection copies, the vision projector, and the GGUF
metadata with the default sampling. It carries nothing that is engine policy: no flags (those come from `--config` or
the command line) and no expert profile (the engine's own).

- **Layout:** a 64 KiB header (magic `BASALTMF`, version 2, up to 511 named sections with offset, size and SHA-256), then sections aligned
  to 2 MiB. Authoritative: [model_format.hpp](../include/basalt/core/model_format.hpp).
- **Versions:** the engine reads version 2 only. Version 1 files convert with
  [tools/migrations/basalt_v1_to_v2.py](../tools/migrations/README.md), without a download. What changed:
  [file format changes](basalt-file-changelog.md).

## Build a pack from a GGUF

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` describes every input. `--compat-bf16` converts GGUF projections stored as BF16 in another type. A pack built this way
without the official tuned drafter is slower than the official file.

A single file cut out of a split download keeps that download's `split.count` and `split.tensors.count`, which describe
the model it came from rather than the file. It opens as a whole model when every tensor it declares lies inside it,
and is refused as cut short otherwise; the shards of a split model are still checked against those keys.

## Packs

- `dense`: F32 and BF16 tensors. `gguf`: quantized non-expert tensors. `experts`: routed experts per layer.
- `engram` holds the DeepSeek table alone, aligned to 2 MiB. Each row has 256 values. Q8_0 uses 272 bytes,
  scaled MXFP8 264, Q6_K 210, Q5_K 176, IQ4_NL 144 and MXFP4 136. The loader checks the type and stride
  against the tensor and section size.
- `vision/mmproj`: present only when built with `--mmproj`; the engine and `basalt-vision --model FILE.basalt` read it in place.

## DeepSeek-V4.1-Flash 1214

Use a complete split GGUF with one Engram tensor. For a replacement table, assemble the matching shard
and split metadata first. The converter preserves the supplied blocks. This text-only example uses
the local build and disables speculation.

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-00005.gguf --no-vision --out MODEL.basalt
build-iq3-main/bin/basalt serve MODEL.basalt --gpu 0 --max-context 131072 --kv fp8 --spec 0 \
    --ram-reserve-mib 6144 --vram-reserve-mib 512
```

The context setting is a capacity. The engine reads Engram rows directly from storage and sizes the
expert tiers at startup. Experts that do not fit stay in the file. See [precision](precision/ada.md#deepseek-v41-flash).

### DeepSeek expert placement

Adamant counts actual expert selections during prefill and decode. It stores aggregate counts in
`MODEL.basalt.heat` beside the model on clean shutdown and at the next prefill after ten minutes of changes.
The file contains no tokens or prompt text. On the next start, each layer with at least 1,024 routed tokens
uses its most frequently selected experts first for GPU placement, then RAM. Ties keep the shipped order.
`--no-expert-learning`, an explicit `--expert-profile` or frozen placement skips reading and writing counts.
A read-only model directory can prevent saving.

`--expert-spill-cache DIR` copies the experts left on disk at startup to a persistent directory on a faster
drive. The first load builds the cache. Subsequent loads reuse files under the expert section's SHA-256,
remove copies now assigned to memory and fill missing entries while leaving 1 GiB free. Uncached experts
come from the pack. The pack is still required for normal loading and Engram reads. Use a private directory
and keep its contents unmodified. A new ranking can add startup time while the cache copies newly spilled
experts. Delete the model's cache directory while idle to rebuild it.

See the [DeepSeek performance plan](models/deepseek41-performance.md) for optional expert retention,
predictive read-ahead and larger prefill chunks.

## Flash-Next NVFP4 pack

The official file is NVIDIA's checkpoint ([nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4),
revision `fc694b54`) with dense projections as Q6_K. The converter reads the safetensors directly: experts move bit for bit, dense
tensors are quantized once from BF16.

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54 --local-dir nvidia

# 6-bit dense (the official file)
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"

# 8-bit dense variant
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia --dense-q8-0 \
    --out Qwen3.8-FN-NVIDIA-NVFP4-Q8.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

`--mtp-dense FILE` (the `mtp/dense` bytes of an official NVFP4, UD-IQ1_M, UD-IQ2_XS or UD-IQ3_XXS pack) swaps in a tuned drafter layer; the converter
records it in `meta.mtp.dense`. Output is about 122 GiB (123 GiB for the 8-bit variant). The base's vocabulary must be NVIDIA's.
