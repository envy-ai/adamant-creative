# Hy4-flash Q3_K

[简体中文](../zh/models/hy4-flash.md)

Adamant accepts text and images in one session on a single GPU. The 42 transformer blocks include one dense block and
41 routed blocks. Each routed block selects 16 of 512 experts. The pack retains the next-token prediction
block and optional projector. Speculative decoding is opt-in.

## Build a pack

Place both Q3_K shards, the directions, the projector and the license from
[alesha-pro](https://huggingface.co/alesha-pro/Hy4-flash-Uncensored-GGUF) in the same directory.
Add `config.json` from [Tencent](https://huggingface.co/tencent/Hy4-flash).
Run from the repository root with `SRC` set to that directory.

```sh
python tools/convert/convert.py \
  --gguf "$SRC/Hy4-flash-Q3_K-00001-of-00002.gguf" --hf-dir "$SRC" \
  --ablation "$SRC/Hy4-flash-refusal-directions.bin" \
  --mmproj "$SRC/mmproj-Hy4-flash-bf16.gguf" \
  --name "Hy4-flash Uncensored Q3_K" --out Hy4-flash-Uncensored-Q3_K.basalt
```

The GGUF contains stock weights. Including `--ablation` enables the [residual projections](../precision/hy4-flash.md)
whenever the pack loads. Omit that option for stock behavior. Adamant reads the tokenizer and chat template
from the first shard. The standalone tokenizer has different special-token suffixes.

## Serve

```sh
basalt serve --model Hy4-flash-Uncensored-Q3_K.basalt --gpu 0 --spec 0 \
  --vision dynamic --max-context 32768 --kv int8-convrot --vram-reserve-mib 2048 --ram-reserve-mib 10240
```

The engine places the highest-ranked experts in available VRAM after allocating the context.
It loads the remaining experts into RAM as capacity allows and reads overflow from the pack.
Keep `data/profiles/hy_v4_flash-43x512.prof` beside the installed engine under its installation root.
The filename counts all GGUF blocks, including the prediction block. Engram lookups read
individual rows from disk. Use a fast SSD. Increasing context trades GPU expert capacity for KV and indexer storage.

Use `"chat_template_kwargs": {"enable_thinking": false}` for direct answers. The template supports
`high` and `max` reasoning and its own tool-call format.

## Images and prompt caching

With `--vision dynamic`, the built-in encoder reads `vision/mmproj` from the pack and reserves VRAM
before expert placement. Omit the flag for text only. Use OpenAI chat `image_url` content parts.
A turn can contain multiple images. Each image is resized to a 32-pixel grid and takes 4 to 4096
merged patches plus one newline embedding per row.

Prompt caching is on by default. The live session reuses the longest exact prefix, keeping the last
prompt token for the next logits. Changing the question can reuse a preceding image. A different
grid or different embedding bytes end reuse before that image. Inspect
`usage.prompt_tokens_details.cached_tokens` for the count. Use `--prompt-cache 0` to disable reuse.
Set `--conversation-cache-mib` to budget additional RAM for switching between conversations.

The engine places ranked experts in VRAM by their actual byte sizes. It requests Engram rows for all
layers at the start of each input group and waits for each layer's rows only when needed. Image rows
skip lookups and count as padding in the following text's hashes.

## Prompt speed

For a long uncached span, Adamant groups the chunk's tokens by expert. It transfers one group while
the GPU processes another. Attention uses tiles of up to 128 rows. The working buffers use free VRAM
above the reserve or borrow the end of the expert cache. A pinned RAM copy supplies the borrowed
experts during prefill and restores the slots before generation. The engine also tries to pin resident
experts for direct transfers when there is room for driver bookkeeping.

Automatic sizing starts at up to 16,384 rows and reduces the chunk to fit. Short spans below 192 rows
and requests without enough workspace use the small eight-row path. To cap the chunk, set
`--prefill-chunk-limit` to `512`, `1024`, `2048`, `4096`, `8192` or `16384`. Use `8` for a small-path control.
See the [comparison plan](../benchmarks/hy4-prefill.md) and [precision notes](../precision/hy4-flash.md).

## Generation speed

The CPU processes misses while the GPU runs resident experts. These options keep every route
and the original packed weights.

- `--expert-retention` tracks recent prompt and decode routes. It exchanges hot pinned RAM experts
  for less used GPU experts of the same layer when the estimated savings cover the wait. Placement
  persists across requests in one process. Verification teaches it only the committed anchor.
- `--expert-prefetch` stages up to two pinned misses per layer on single-row decode. It uses measured
  PCIe copy time and CPU wait. Both options apply to seeded requests when explicitly enabled.
  For fixed placement use `--exp hy4_fixed=1` from startup with a ranked pack.
- `--spec 2` uses the embedded prediction block to propose one token. Windows of 2–8 include
  the anchor. `0` and `1` use ordinary generation. To trade draft residency for trunk slots,
  `--exp hy4_mtp_slots=128` keeps a complete pinned draft copy and stages missing experts on demand.
  The range is 0–512. Zero uses 16 reusable working slots. The default keeps all 512 on the GPU.
  The pinned copy counts toward `--resident-budget-gib`.
- `--exp hy4_cpu=1` enables AVX2 gate/up and multi-row down optimizations on compatible CPUs.
  Add `hy4_profile=1` to the comma-separated experiment list for cumulative timing and transfer counters.

### Long context

For the text-only Q3_K pack, start with automatic expert sizing and budget for pinned RAM.
This example uses one GPU context. Use the path to your own pack.

```sh
basalt serve --model Hy4-flash-Uncensored-Q3_K.basalt --gpu 0 --spec 0 --vision off \
  --max-context 131072 --kv int8-convrot --vram-reserve-mib 2048 --ram-reserve-mib 10240 \
  --conversation-cache-mib 8192 --expert-retention \
  --exp hy4_compact=1,hy4_cpu=1,hy4_graph=1,hy4_l2=1
```

`hy4_compact=1` uses 5.72 GiB of pinned history at this length, separate from the conversation
cache. The default is `--kv int8-convrot`. Use `--kv fp16` for FP16 in both attention types
or `--kv f32` for full-width cells. The table lists the compressed formats.

| Option | Indexed cache row | Sliding window | Indexed bytes per row |
| --- | --- | --- | ---: |
| `--kv fp8` | Scaled FP8 | FP16 | 656 |
| `--kv int8-convrot` | Rotated INT8 | FP16 | 656 |
| `--kv int4-convrot` | Rotated INT4 | FP16 | 416 |

The rotated formats are experimental. They work with or without compact storage. The model file
stays unchanged. INT8 uses the same space as FP8. INT4 frees another 360 MiB at 131,072 tokens
for this pack with speculation off. Lower precision can change the generated text. Use fixed
expert placement, equal slot counts and matching prompt chunks to compare [precision](../precision/hy4-flash.md).
See the [measurements](../benchmarks/hy4-decode.md).
