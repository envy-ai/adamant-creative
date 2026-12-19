# Mistral 5 Nano

[English](../../models/mistral5.md)

Mistral 5 Nano Preview（[NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)）
是一个拥有 950 亿参数、约 70 亿激活参数的混合专家模型。`mistral5` adapter 使用 Basalt 的原生 pack 格式、
Tekken tokenizer、DeltaProduct 混合器、稀疏注意力、捷径潜空间专家和 MTP 模块。

## Pack 与服务

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
bin/basalt serve --model models/Mistral-5-Nano-Preview-MXFP4.basalt --gpu 0 --expert-cache auto --kv fp8
```

图像输入需添加 `--vision dynamic`。如需一块对等专家存储卡，请使用 `--gpu 0,1`。主卡计算其驻留专家，
并计算从映射 RAM 或对等卡暂存的选中专家。文本和图像提示词按块处理，每块最多 2,048 行。显存紧张时加载器会缩小分块。每层的选中专家在每块中只暂存一次。解码使用短窗口。模型目前支持一个会话槽位，
最多三个 MTP 提议（`--spec 4`）。暂不支持会话停放和专家缓存休眠／唤醒。`--spec 0` 关闭 MTP。

运行中的服务器默认保留六个提示词检查点。相同请求只需重读最后一个词元。修改提示词后，可从最靠后的匹配检查点恢复。
若 `[INST]` 前的共享系统前缀达到 `--prompt-cache-root` 设置的长度（默认 2,048 个词元），也可从该处恢复。
缓存仅保存一条前缀链。图像的位置和嵌入内容都必须匹配。重启会清空缓存。

用 `--prompt-cache N` 调整检查点数量，或用 `--prompt-cache 0` 禁用复用。
`--prompt-cache-every N` 默认每新读入 16,384 个词元增加一个检查点，图像块始终保持完整。
将间隔设为零即可仅保留边界检查点。每个 APEX Quality 快照约占 30.2 MiB 主机内存，另需存储词元和图像元数据。
注意力数据行仍保留在原有的设备缓冲区中。

检查点转换器可以直接读取合并发布的模型：

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir Mistral-5-Nano-Preview
python tools/convert/convert.py --checkpoint Mistral-5-Nano-Preview --out models/Mistral-5-Nano-Preview-MXFP4-BF16.basalt --workers 16
```

已发布的 Basalt pack 保留 MXFP4 专家与 MXFP8 稠密权重字节，包含视觉时约为 55 GiB。检查点转换器保留原始
MXFP4 编码和缩放因子以及原始 BF16 稠密投影，因此输出文件更大。模型权重适用检查点中的
Mistral 5 Ecosystem Open-Weight License。

[NemoChonk Nano APEX Quality GGUF](https://huggingface.co/mudler/NemoChonk-Nano-95B-A7B-Abliterated-APEX-GGUF)
也可打包用于文本和图像推理。其 MXFP4 专家、Q6_K 注意力、Q8_0 前馈权重、输出头和嵌入均直接复制，无需重新量化。
FP32 权重保持 FP32；用于融合索引器投影的小型 BF16 键矩阵则精确扩展为 FP32。配套的 `mmproj.gguf` 包含 Pixtral 编码器及其 FP32 图像换行嵌入，
所有投影器权重值均保留。独立 MTP 文件仍待集成。

```sh
python tools/convert/convert.py --gguf NemoChonk-Nano-95B-A7B-Abliterated-APEX-Quality.gguf --mmproj mmproj.gguf --out models/NemoChonk-Nano-APEX-Quality.basalt
bin/basalt serve --model models/NemoChonk-Nano-APEX-Quality.basalt --gpu 0 --expert-cache auto --kv fp8 --spec 0 --vision dynamic
```

若仅需文本 pack，省略 `--mmproj` 或使用 `--no-vision`。该 GGUF 有自己的专家路由分布。若使用专家配置文件，请提供与文本主干的 28 个专家层匹配的文件。

移植目标为 sm_86 和 sm_89。GPU 一致性、模型质量、对等传输、图像一致性和性能仍待硬件验证。
见[精度](../precision/mistral5.md)。
