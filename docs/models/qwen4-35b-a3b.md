# Qwen4-35B-A3B

[简体中文](../zh/models/qwen4-35b-a3b.md)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) has 40 layers, a hidden width of 2,048, and 256
routed experts per layer with 8 selected per token. It uses 30 gated delta-net layers, 10 sparse attention
layers, and a per-layer n-gram table. Its native context is 1,048,576 tokens. The engine allocates the
context requested via `--max-context`.

## Convert and serve the Heretic Q6_K GGUF

Run these commands from the repository root.

```sh
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-Heretic-Q6_K.gguf --out Qwen4-35B-A3B-Heretic-Q6_K.basalt --compat-bf16 --no-vision
bin/basalt serve Qwen4-35B-A3B-Heretic-Q6_K.basalt --kv int8 --max-context 8192 --spec 0
```

The GGUF supplies text weights and its chat template. The pack reads hashed n-gram rows on demand from
the SSD. See [precision](../precision/qwen4-35b-a3b.md) for the conversion and inference formats.
