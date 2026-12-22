# Hy4-flash Q3_K

[English](../../models/hy4-flash.md)

Adamant 支持单卡、单会话文本推理。42 个 Transformer 块中包含 1 个稠密块和 41 个路由块，
每个路由块从 512 个专家中选择 16 个。模型包保留了下一词元预测块和可选的投影器。
本适配器暂不支持推测解码或图像输入。

## 构建模型包

把 [alesha-pro](https://huggingface.co/alesha-pro/Hy4-flash-Uncensored-GGUF)
提供的两个 Q3_K 分片、方向文件、投影器和许可证放在同一目录中。
再加入 [腾讯](https://huggingface.co/tencent/Hy4-flash) 的 `config.json`。
将 `SRC` 设为该目录，然后在仓库根目录执行以下命令。

```sh
python tools/convert/convert.py \
  --gguf "$SRC/Hy4-flash-Q3_K-00001-of-00002.gguf" --hf-dir "$SRC" \
  --ablation "$SRC/Hy4-flash-refusal-directions.bin" \
  --mmproj "$SRC/mmproj-Hy4-flash-bf16.gguf" \
  --name "Hy4-flash Uncensored Q3_K" --out Hy4-flash-Uncensored-Q3_K.basalt
```

GGUF 包含原始权重。使用 `--ablation` 打包后，每次加载都会启用[残差投影](../precision/hy4-flash.md)。
省略该参数即可保留原始行为。Adamant 从首个分片读取分词器和对话模板。独立分词器的特殊词元后缀不同。

## 启动服务

```sh
basalt serve --model Hy4-flash-Uncensored-Q3_K.basalt --gpu 0 --spec 0 \
  --max-context 32768 --kv fp16 --vram-reserve-mib 2048 --ram-reserve-mib 10240
```

引擎分配上下文后，将排名最高的专家放入剩余显存。其余专家尽量载入内存，超出部分从模型包读取。
请保留安装根目录下的 `data/profiles/hy_v4_flash-43x512.prof`。文件名中的块数包含未使用的预测块。
Engram 按行从磁盘读取，建议使用高速固态硬盘。增大上下文会增加 KV 和索引器的显存需求，减少能放入显存的专家数。

使用 `"chat_template_kwargs": {"enable_thinking": false}` 可直接回答。模板支持
`high` 和 `max` 推理级别及专用工具调用格式。
