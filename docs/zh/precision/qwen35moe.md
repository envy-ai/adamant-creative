# Qwen3.5 MoE 精度

[English](../../precision/qwen35moe.md)

Qwen3.5 MoE 模型包在 `gguf` 中原样保存完整的源 GGUF。支持图像时，原始视觉投影器保存在
`vision/mmproj` 中。转换器导出源分词器和聊天模板。文本权重和投影器保留原始量化格式。

可选的 llama.cpp 后端在单张 GPU 上通过 CUDA 读取内嵌 GGUF，并将部分路由专家层放在系统内存中。
将 `BASALT_LLAMA_CPP_SOURCE` 设为 llama.cpp 源代码目录，将 `BASALT_LLAMA_CPP_LIBS` 设为对应的共享库目录。
共享库必须包含 CUDA 和 mtmd 支持，并针对当前 GPU 的计算能力编译。

适配器使用 Adamant 的标准采样器，支持一个请求槽、普通解码，以及 `--kv fp16` 或 `--kv int8`。
适配器无法导出会话检查点，因此每次都从头读取提示。启用 `"vision": "dynamic"` 时，
图像嵌入使用投影器提供的空间网格计算模型的多模态旋转位置。

使用常规转换器构建模型包。

```sh
python3 tools/convert/convert.py --gguf MODEL.gguf --mmproj PROJECTOR.gguf --out MODEL.basalt
```
