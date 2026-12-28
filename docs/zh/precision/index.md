# 精度

[English](../../precision/index.md)

**Adamant：** 本移植的执行路径及其验证状态见 [Ada 的执行与验证](ada.md)，其中也列出 Ampere（sm_86）上未完成的工作。Adamant 自己的测量结果在
[README](../../../README.zh-CN.md#ada-上的实测)。下面的页面描述的是 Blackwell 上的上游 Basalt；其中的测量环境与数字
不是 Adamant 的结果。

每个模型一页，说明它以什么精度计算、每种舍入要付出多少代价。方法是共用的。

- [Qwen3.8-Flash-Next](qwen38-flash-next.md)：各阶段、prefill、实测成本、起草与有损标志。
- [Flash-Next LoRA](lora.md) 说明批量提示词处理和内存合并的精度代价。
- [Qwen4-35B-A3B](qwen4-35b-a3b.md) 的转换和推理格式。
- [Qwen3.5 MoE](qwen35moe.md) 的 GGUF 打包、运行时与视觉支持。
- [Mistral 5 Nano](mistral5.md)：Adamant 的 MXFP 计算与待完成的验证。
- [质量如何测量](quality.md)：门槛、BF16 参考基准、贪心一致性与复现命令。

## 生成约束

[生成约束](../generation-guards.md)直接复制递归、卷积、PLE 和注意力索引器状态，
不转换格式。按位置存储的 KV 保留在原处。重放使用常规的单词元解码流程及其惩罚历史。
约束纠正分支时会改变词元选择。自适应专家放置和重新处理提示词可能改变后续舍入结果。
验证回退时，应在相同的专家放置方式下与立即替换的结果比较。内核和算术运算保持不变。

[置信度日志](../slop-benchmark.md)在采样调整之前，从计算对数概率所用的完整输出行读取所选词元的 FP32 logit。只有原始 logit 阈值才请求这项额外传输。评分沿用现有归一化，不增加采样次数或舍入步骤，也不改变内核。

[词元熵](../configuration/sampling.md)使用 FP64 累加 softmax 权重及权重与其对数的乘积，最终以 FP32 报告比特数。计算对数概率时，每个线程块的权重和仍按 FP32 舍入。计算熵不会改变采样或词元选择。
