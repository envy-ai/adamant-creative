# Qwen4-35B-A3B

[English](../../models/qwen4-35b-a3b.md)

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 有 40 层，隐藏层宽度为 2,048。每层有 256 个路由专家，
每个 token 选用 8 个。模型包含 30 层 gated delta-net、10 层稀疏注意力和一个逐层 n-gram 表。原生上下文长度为
1,048,576 个 token。引擎根据 `--max-context` 分配上下文。

## 转换并运行 Heretic Q6_K GGUF

在仓库根目录运行以下命令。

```sh
python3 tools/convert/convert.py --gguf Qwen4-35B-A3B-Heretic-Q6_K.gguf --out Qwen4-35B-A3B-Heretic-Q6_K.basalt --compat-bf16 --no-vision
bin/basalt serve Qwen4-35B-A3B-Heretic-Q6_K.basalt --kv int8 --max-context 8192 --spec 0
```

GGUF 提供文本权重和聊天模板。运行时按需从 SSD 读取哈希索引对应的 n-gram 行。转换和推理格式见[精度](../precision/qwen4-35b-a3b.md)。
