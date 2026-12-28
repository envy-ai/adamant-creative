# 采样与思考

[English](../../configuration/sampling.md)

请求自己的采样字段优先。请求没有给出的字段取同名服务器选项，然后取模型文件的 `sampling` 默认值，最后取引擎的。
`/props` 报告当前生效的值。超出范围的取值会得到 400，并指出是哪个字段。

| 字段 | 类型、取值 | 作用 |
| --- | --- | --- |
| `temperature` | 数字 >= 0 | `0` 是贪婪。贪婪请求在其他任何设置下都保持精确。 |
| `top_p` | (0, 1] | 保留累积概率达到该值的最小集合。`1` 关闭。 |
| `top_k` | 整数 >= 0 | 保留最可能的 K 个 token。`0` 或 `-1` 关闭。 |
| `min_p` | [0, 1] | 丢掉概率低于最高 token 概率乘以 `min_p` 的 token。 |
| `repetition_penalty` | > 0 | 对窗口内 token 的乘性惩罚。`1` 关闭。 |
| `presence_penalty`、`frequency_penalty` | 数字 | 定额惩罚与按次数计数的惩罚。`0` 关闭。 |
| `penalty_last_n` | 0..4096 | 惩罚的窗口（默认 64）。 |
| `seed` | 整数 | 固定抽样，得到可复现的采样回复。 |
| `relaxed_drafting` | [0, 1] 或 `false` | 该请求的宽松 drafting 阈值。`false` 或 `0` 强制精确采样。 |

同时会读取：`max_tokens` / `max_completion_tokens`（`0` 或 `-1` 表示用到上下文剩余部分）、`stop`、`logit_bias`、
`reasoning_effort`、`enable_thinking`、`reasoning_budget_tokens`（`0` 表示不限思考预算）。Anthropic 的
`thinking.budget_tokens` 是同一个预算。

## 生成 token 的对数概率

在 `/v1/chat/completions` 中设置 `"logprobs": true`，即可获取能够与可见文本对齐的采样 token 的分数。
`"top_logprobs"` 可设为 `0` 到 `20`，用于指定候选项数量，默认为零。分数是在应用 logit 偏置、惩罚、
温度和采样筛选之前，对模型完整词表计算的自然对数概率。推测解码的 token 使用对应位置的验证器输出行计算分数。

JSON 和 SSE 均在 `choices[0].logprobs.content` 中返回可见记录，包含 `id`、`token`、`bytes`、`logprob`
和 `top_logprobs`。SSE 中无法与采样 token 一一对应的文本没有分数记录。JSON 对这类文本片段使用空的 ID 和
分数，从而仍可用记录还原原文。可见的候选项仅包含可独立解码、可用于继续生成的 UTF-8 文本。最终的 `logprobs.terminal` 记录给出结束原因。若原因为 `eos_token`，
其中包含实际的 `sample` 和 `stop_token_ids`。EOS 的候选项保留原始字节，无法独立解码的字节使用空文本。
最后一条助手文本消息会原样作为回答前缀，分数涵盖后续生成的内容。

若工作进程声明 `INFO entropy_bits=1`，每条与采样 token 对齐的正文记录还会包含 `entropy_bits`，
即该位置未经修改的完整 softmax 分布的香农熵 `-sum(p * log2(p))`。它衡量所有可能的下一个 token 的
不确定性，与 `top_logprobs` 无关。通过生成防护检查的采样 token 保留熵值。强制替换的内容、无法对齐
的文本、候选项和终止记录均不含此字段。服务器在流式响应中将此元数据与助手正文分开发送。

在单 GPU 的 Qwen4 或 Flash-Next 工作进程中，普通解码（`--spec 0` 或 `1`）支持为所有并行槽位返回 log 概率。
请求评分时会留在同一槽位直到完成。串行解码也支持推测解码评分。流水线分层和结构化 `response_format` 不受支持。

在工作进程协议中，`GEN`、`GENT`、`GENI` 和 `BGEN` 接受 `logprobs=K`。
串行解码的 token 或槽位接纳期间输出的第一个 token 使用
`TL <id> <logprob> [<alternative_id>:<logprob> ...]`。每个带评分的槽位 token 使用
`BTL <slot> <id> <logprob> [<alternative_id>:<logprob> ...]`。

若工作进程支持此功能，服务器会在需要评分的生成请求中添加 `entropy_bits=1`。工作进程在每条
`TL` 或 `BTL` 记录末尾附加 `entropy:<bits>`，若有 `raw:<value>` 则排在其后。未指定此参数时，
工作进程沿用原有记录格式。

[可选的置信度日志](../slop-benchmark.md)可以内部请求评分。单槽工作进程若声明 `INFO raw_logit=1`，同时指定 `raw_logit=1` 和 `logprobs=K` 会在每条 `TL` 记录末尾附加 `raw:<value>`。原始 logit 仅供日志记录器使用。

## 思考

- **预算：** 开启 `answer-room` 且上限至少 1,024 token 时，思考被限制在上限减去 `min(max(512, cap // 4), cap // 2)`。
  8,192 token 的上限允许 6,144 个思考 token，剩下 2,048 个用于收束和答案。预留的空间不保证答案完整。

## 思考循环

- **循环：** 当同一个 token 在思考中连续重复 256 次时，服务器收束思考并让模型作答（`thinking-loop-tokens`）。
  只监视思考部分。`finish_reason` 保持如实。

## 模型文件中的默认值

模型 GGUF 元数据里的 `general.sampling.temp`、`top_p`、`top_k`、`min_p`、`penalty_repeat` 和 `penalty_last_n` 是对应字段的
默认值。取值不合法会让启动停止。生效的默认值会打印在模型那一行（`temp=1.0 top_p=0.95 ...`）。
