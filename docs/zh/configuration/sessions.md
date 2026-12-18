# TinyBrain 与工具调用续写

[English](../../configuration/sessions.md)

## 启用会话

在 JSON 配置的 `server` 对象中设置以下选项并重启 Adamant。
示例启用全服务器共享的 64 MiB 缓存，另外两项采用默认值。

```json
{
  "session-cache-mib": 64,
  "session-cache-count": 32,
  "session-idle-seconds": 600
}
```

命令行选项使用相同名称，前面加 `--`。容量默认值为零，表示禁用。
会话数和空闲超时必须为正数。使用已加载、单槽、关闭推测解码且支持原生
生成约束的文本引擎。约束工作进程可选。匿名会话要求客户端通过回环地址直连。
配置 API 密钥后，共用同一密钥的客户端具有相同身份。请对会话句柄保密。

检查目标模型的 `GET /health` 是否返回 `tinybrain_sessions: 1`。
在 ai-rpg 的 YAML 中将 `ai.adamant_sessions` 设为 `"on"` 以发送增量，
设为 `"shadow"` 以发送完整消息并测算潜在节省量，或设为默认值 `"off"`。
在本地保留完整对话。嵌套程序可使用独立句柄，工具可提供实际调用和结果消息。

## Chat Completions 协议

1. 在完整的 `POST /v1/chat/completions` 中加入 `"adamant_session":{"op":"begin"}`。
   从非流式响应或 SSE 最后一个补全数据块读取 `adamant_session`。
   整个响应成功结束后才保存 `id`、`revision`、`input_count`、
   `messages_digest` 以及可为空的 `reply_digest`。
2. 若之前的输入未变，将新增消息发送到 `POST /v1/adamant/sessions/continue`。
   照常提供当前模型、工具、采样、约束和前缀提示。前缀提示和用量统计均基于
   完整输入。示例字段如下。

```json
{
  "adamant_session": {
    "op": "continue", "id": "<id>", "revision": 1,
    "base": "input_and_reply", "messages_digest": "<sha256>"
  },
  "messages": [{"role": "user", "content": "Review the concepts."}]
}
```

3. 仅在采纳的助手消息与 `reply_digest` 完全匹配时使用 `input_and_reply`。
   候选消息仅含 `role` 和可见的 `content`。如有工具调用、编辑或额外字段，
   请使用 `input` 并在增量中附上实际采纳的消息。若更早的消息已改变，请重新开始。
4. 收到 HTTP 409 且 `error.code` 为 `adamant_session_miss` 时，重发一次完整的
   普通请求。此错误发生在推理之前。流中断或缺少元数据时丢弃状态不明的句柄。
   切勿为恢复句柄而重复执行工具操作。程序退出时向
   `POST /v1/adamant/sessions/release` 发送 `{"id":"<id>"}`。重复释放是安全的。

对完整消息数组或单条回复的紧凑 UTF-8 JSON 计算 SHA-256，使用小写十六进制。
按 JSON.stringify 规则转义字符串，递归按 UTF-16 顺序排列对象键，保留数组顺序。
消息中的数值必须为安全整数。图像或不支持的值请使用普通请求。

## 内存和延迟

每个版本只允许一个写入者推进。预算包括已序列化的对话、待提交的输入以及
可选的普通文本片段和词元 ID 缓存。空间不足时优先清除词元数据。
访问注册表时清理过期的空闲会话。卸载或替换模型以及重启服务器均会使句柄失效。

Adamant 渲染完整提示词，并在匹配共享前缀时重新检查特殊词元边界。
原生引擎根据实际词元 ID 判断能否复用。仅在解码阶段应用控制向量时，
可能需要重读上一条回复。[生成约束](../generation-guards.md)每轮重新初始化。

会话不预留 GPU 槽位。如需在嵌套提示期间保留被替换的状态，请为独立的
[会话缓存](index.md#会话缓存)配置内存预算、槽位上限和空闲内存下限。
若未启用暂存或状态已被逐出，Adamant 可重读父提示词。无需磁盘缓存。
