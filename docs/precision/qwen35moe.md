# Qwen3.5 MoE precision

[简体中文](../zh/precision/qwen35moe.md)

Qwen3.5 MoE packs store the complete source GGUF verbatim in `gguf` and, for vision, the
original vision projector in `vision/mmproj`. The converter exports the source tokenizer and
chat template. The text weights and projector retain their source quantization.

The optional llama.cpp backend reads the embedded GGUF with CUDA on one GPU and places a
subset of the routed expert layers in system RAM. Set `BASALT_LLAMA_CPP_SOURCE` to the llama.cpp
source tree and `BASALT_LLAMA_CPP_LIBS` to its matching shared-library directory. The libraries
must include CUDA and mtmd and be built for the GPU's compute capability.

The adapter uses the standard Adamant sampler. It supports one slot, plain decode and
`--kv fp16` or `--kv int8`. It reads each prompt from the beginning because it does not
export conversation checkpoints. With `"vision": "dynamic"`, image embeddings use the
projector's spatial grid for the model's multimodal rotary positions.

Build a pack using the normal converter.

```sh
python3 tools/convert/convert.py --gguf MODEL.gguf --mmproj PROJECTOR.gguf --out MODEL.basalt
```
