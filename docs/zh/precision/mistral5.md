# Mistral 5 Nano 精度

[English](../../precision/mistral5.md)

Adapter 读取 Mistral 5 Nano Preview 的原生 pack 或无损打包的检查点（见[模型指南](../models/mistral5.md)）。正式发布的专家权重已为
MXFP4。参考基准必须使用这些专家权重以及发布版本的 BF16 稠密权重。

| 部分 | 存储与计算 |
| --- | --- |
| 路由专家（含 MTP） | MXFP4，E2M1 编码与二次幂缩放因子保持不变。Q8_1 激活、FP32 求和，升维和降维之间使用截幅平方 ReLU。 |
| 稠密投影与输出头 | MXFP8，E4M3 编码与二次幂缩放因子。权重编码和 Q8_1 编码扩展为 FP16，张量核心采用 FP32 求和与缩放乘积。检查点中的 BF16 投影也可以直接存储，以 FP32 激活与累加计算。 |
| 路由器、潜空间投影、嵌入 | BF16 权重与 FP32 激活；FP32 点积。 |
| DeltaProduct 状态与残差流 | FP32。 |
| 稀疏注意力 | 默认 FP8 KV，可选 int8 KV；FP8 索引器键与 FP32 累加。MTP 的 KV 行为 BF16。 |
| 视觉 | BF16 矩阵乘法采用 FP32 累加。图像块嵌入使用 FP32；GGUF 的图像块合并也使用 FP32 权重与矩阵乘法。 |

NemoChonk Quality GGUF 的 MXFP4、Q6_K 和 Q8_0 权重块按字节直接复制。Q6_K 与 Q8_0 矩阵乘法使用已有的原生内核，采用 Q8_1 激活及 FP32 求和。
Q8_0 嵌入在读取时扩展为 FP32。路由器和索引器头权重矩阵为 FP32；索引器键的 BF16 权重精确扩展后并入该矩阵，
这些投影使用固定归约顺序的 FP32 MMVF 内核。其残差系数与混合矩阵已经是线性形式，DeltaProduct 则存储带符号的衰减系数和按步骤优先排列的 K/V/beta 行。
Adapter 直接使用这些表示进行计算。该 GGUF 的数值质量需与参考引擎运行同一微调 GGUF 的结果比较。

GGUF 的 Pixtral 投影器保留原有 FP32 图像块嵌入、图像块合并和图像换行张量，Transformer 与适配器的 BF16 权重保持 BF16。
FP32 图像块嵌入和合并矩阵乘法均采用完整 FP32 运算。合并时对 FP32 输入进行归一化和重排，并将输出激活舍入为 BF16 供下一投影使用。
投影器提供 FP32 的 `[IMG_BREAK]` 行；`[IMG_END]` 则从文本嵌入的原始存储格式读取。

移植保留所有源权重值。超过 16 行的提示词分块对支持的 Q6_K 和 Q8_0 投影使用 MMQ。MMQ 为分块乘法打包 Q8_1 激活，其缩放处理和 FP32 归约顺序可能导致与解码 MMVQ 不同的舍入和选词结果。GGUF 的路由器仍使用 FP32。提示词分块按顺序提交递归状态。RAM 和对等卡中的专家暂存到主 GPU，采用与驻留专家相同的
MXFP4 计算内核。完整接受的窗口保留已算出的 FP32 DeltaProduct 状态；部分接受时从上一个状态重放已接受的前缀。MXFP4 的归约顺序与 Basalt 的 Blackwell 内核不同。`mistral5_kernels_parity` 程序包含标量参考及
真实模型尺寸的微基准。

仍待实际 GPU 验证。每次性能分析需记录强制功耗限制，在不同窗口宽度下重复贪心解码，并通过解码路径测量相对于
发布版本参考基准的 PPL、KLD 和 top-1 一致率。上游评分器的参考数据与语料见
[Basalt 的质量数据集](https://huggingface.co/datasets/jesdga/basalt-quality-v2)。Adamant 现有的质量验证工具使用
llama.cpp 基准文件格式，因此需要为此模型准备兼容的参考基准。
