# 运行服务器

[English](../running.md)

设置：[配置](configuration/index.md)。诊断标志：`bin/basalt --help`。多个模型：[模型与路由](configuration/models.md)。

## 启动

页面立刻就绪，模型在它后面加载。加载权重时顶部显示 `Loading` 和进度条上的百分比；在选择器里选一个模型就是加载它。
`/health` 和 `/metrics` 显示加载状态。启动时加载失败会结束服务器。加载期间请求会等待，失败则得到 503。引擎从可执行文件自身的位置找到安装根目录，因此 `data/` 必须在 `bin/` 旁边（或传入 `--expert-profile`）。

## 后台推理

如果已加载的服务器在 `/health` 中返回 `background_priority: 1`，空闲时运行的任务可以向
`POST /v1/chat/completions` 发送以下请求体。请将模型名替换为服务器的别名。

```json
{"model":"basalt","priority":"background","stream":true,"max_tokens":256,"seed":428,"messages":[{"role":"user","content":"Summarize the last scene."}]}
```

玩家操作省略 `priority` 或使用 `"foreground"`。请使用独立的 HTTP 连接，并持续读取后台流。
排队的前台请求全部完成后，原请求会自动恢复。客户端需允许长时间暂停，并处理 SSE 保活消息。
关闭流会取消任务。第二个后台任务会等待。非流式请求使用相同的调度方式。

如果 `/health` 返回 `background_hold: 1`，客户端可向 `POST /v1/adamant/background/hold` 发送请求体 `{}`，
为当前显示的模型暂缓后台任务。使用独立的 HTTP 连接，保持响应开启，直至整个玩家回合结束。
HTTP 200 SSE 响应头确认暂缓已登记，之后服务器发送保活注释。新的后台请求会等待，正在运行的后台请求
会在下一个安全边界暂停。前台请求照常执行，后台任务在多个前台请求之间仍保持暂停。
每个开启的暂缓连接独立计数，关闭其响应只会解除相应的暂缓。所有暂缓和前台请求都结束后，后台任务才会恢复。
暂缓连接不会占用引擎执行权。在暂缓期间，关闭后台生成流仍然会取消该生成任务。

使用单 GPU、单会话的 Flash-Next，不启用批处理槽位或对等 GPU。后台任务接受文本。
请将 `strata_prefix` 留给前台请求。前台固定的检查点和提示词缓存单独保留。
后台任务仍可能改变共享的专家布局。优先级无效、引擎不支持后台任务或后台请求包含图片或固定前缀时，服务器会在开始流式输出前返回 HTTP 400。

开启 `--prompt-cache` 后，下一次后台请求可以从内存复用上一次已完成的后台提示词。
提示词完全相同时只需处理最后一个词元。后缀变化时可复用词元 ID 和控制向量模式匹配的最深检查点。
引擎在已完成的预填充分块边界保留最多八个检查点。分块越大，检查点越少。
若整个提示词只用一个分块，后缀变化时就没有可复用的中间检查点。
取消或未命中可能丢弃旧条目。未完成的任务不会成为可复用的缓存。设置 `--prompt-cache 0` 可同时关闭前后台提示词缓存。

后台预填充使用与前台相同的分块策略。玩家请求可能需要等待当前分块或成对处理的两个分块完成，有时需数秒。
解码时引擎在每个窗口提交后检查前台请求。
切换时会完成待处理的传输，并在唯一的 GPU 上下文与系统内存之间复制活动状态。
切换时，场景、已暂停的请求（含生成保护回滚存储）和可复用前缀共享 12 GiB 上限。
其中前缀最多使用 4 GiB，包含最多 1 GiB 的检查点。普通会话缓存有独立的槽位数和字节上限。
配置 `--conversation-cache-mib 12288 --conversation-cache-slots 3` 后，两项预算合计最多 24 GiB，
活动检查点和其他进程内存另计。两项均按需分配。可用显存和内存预留还会限制容量。
内存紧张时引擎先释放可选的后台缓存，若压力持续才会丢弃已暂停的任务。
任务被丢弃或空间不足时，后台请求会报错结束。
请丢弃不完整的回复。设备传输失败会停止引擎。进程重启后无法续接。

计时和一致性检查请参阅[验证步骤](precision/qwen38-flash-next.md#后台推理)。

### 后台流式进度

当 `GET /health` 返回 `background_progress: 1` 时，可为每个后台流式聊天请求单独启用进度报告。
前台或非流式聊天请求将 `include_progress` 设为 true 会返回 HTTP 400。

```json
{"model":"basalt","priority":"background","stream":true,"stream_options":{"include_progress":true},"messages":[{"role":"user","content":"Summarize the last scene."}]}
```

从同一连接读取普通 SSE `data:` 数据块。进度块使用相同的补全 `id`，`choices[0].delta` 为空对象，
`finish_reason` 为 null，另含以下顶层字段。

```json
{"adamant_progress":{"state":"paused","phase":"prefill","prompt_tokens":56227,"completed_tokens":32768,"cached_tokens":16384,"fresh_tokens":16384}}
```

- `prompt_tokens` 是原始输入渲染后的词元总数，包含模板词元。后续内部续写保持该总数不变。
- `cached_tokens` 是引擎实际恢复的精确前缀词元数，保持不变。`fresh_tokens` 是新处理的输入词元数。
- `completed_tokens` 是两者之和。除以 `prompt_tokens` 即可得到填充比例。生成的文本不计入该数值。
- `state: prefill` 报告初始缓存命中数（未命中时为零）和已完成的分块。第一个解码窗口处理最后一个提示词元。
  首次采样或成功完成时，`state: decode` 表示输入全部处理完毕。
- `state: paused` 表示引擎已暂停该请求并保存状态。`state: resumed` 表示服务器已发出继续指令。
  两者都保留计数及 `phase`（`prefill` 或 `decode`）。之后仍可能发生恢复错误。

忽略保活注释。只有普通的最后一个数据块包含用量。照常处理错误和 `[DONE]`。
流可能在暂停期间结束。省略该选项时流的行为保持不变。

## 实时输出词元数

向 `POST /v1/chat/completions` 发送任意优先级的请求时，可设置 `stream: true` 和
`stream_options.adamant_token_counts: true`。输出数据块将包含 `adamant_completion_tokens`，
表示服务器发出增量时累计的补全词元数。多个增量可能共用同一个计数，一个增量也可能包含多个词元。
可用相邻采样的差值测量近期输出速度。最终的 `usage.completion_tokens` 包括可能存在的终止词元。
输出计数独立于输入进度。

## 文本判定

向 `POST /v1/systemone` 发送请求，包含从 `GET /v1/models` 获取的模型名、文本或 JSON 格式的
`state`，以及具名问题。Flash-Next 在单槽模式和普通批处理槽位中提供此 API，批处理时可与生成请求同时运行。
需要调用模型的问题会占用一个槽位来读取提示词并计算分数。流水线验证器和流水线批处理分组模式不支持评分。

```json
{
  "model": "my-model",
  "state": "I was charged twice for the same order.",
  "questions": {
    "billing": {"type": "noul", "instructions": "Is this a billing issue?"},
    "team": {"type": "choice", "criteria": {"payments": "Charges and refunds", "shipping": "Delivery"}},
    "urgency": {"type": "score", "criteria": ["Can wait", "Needs attention today"]}
  }
}
```

响应中的 `answers` 以问题名为键。`noul` 返回肯定答案的概率。`choice` 返回概率最高的选项、概率分布和置信度。
`score` 返回从零开始计数的期望等级、概率分布、置信度和评分等级说明。这些概率来自允许的答案 token，尚未校准。
API 最多接受 16 个问题。每个选择问题支持 1 到 52 个选项，每个评分问题支持 2 到 52 个等级。
标签区分大小写（先 `A–Z`，再 `a–z`）。如果只有一个选项，直接返回该选项，概率和置信度均为 1，无需调用模型。
`usage.input_tokens` 是各个已求值提示词的长度之和。`usage.output_tokens` 为零。

将相同请求发送到 `POST /v1/systemone/sequence`，每个选择问题最多可提交 512 个选项。选项不超过 52 个时，
使用与 `/v1/systemone` 相同的单 token 评分方式。选项更多时，服务器将每个 `choice` 键作为完整的 JSON 字符串，
将包括结束引号在内的各 token 的条件对数概率相加，再在选项之间归一化。每个共享 token 前缀只求值一次。
较长的名称可能需要更多模型步骤，联合概率也可能更低。每个请求的所有问题最多可对 512 个序列前缀评分。
响应与用量字段的格式相同。

## 并发请求：`--parallel N`

`--parallel N`（1 到 8）在批处理槽位里同时服务 N 个请求。更多请求按到达顺序等待。`--max-context` 是共享的：
每个槽位持有 `max-context / N` 个 token（`--parallel 4 --max-context 262144` 得到四个 65,536 的槽位）。比槽位更长的请求
会以 400 拒绝，并指出长度。`--slot-full-context` 让每个槽位都持有完整的 `--max-context`，代价是 N 倍的 KV 缓存。

每个槽位保留两个 checkpoint（系统提示词末尾、最后一轮），因此共用长系统提示词的请求只读一次。

显式启用后，两个槽位也可对同一回答进行[双槽模式编辑](tandem.md)。

### 与解码槽位并行的提示词

16,384 个 token 以内的提示词一次读完，槽位等待几秒。更长的提示词在自己的线程上与它们并行读取，槽位继续解码。期间到达的
短请求排在当前块的末尾先执行。

## 控制台日志

每行都以 `[server]` 开头，值是 `key=value`。启动时打印一份图例、每个模型一行，以及 `ready`、`loaded`、`kv`、`slots`。
读取提示词时，槽位打印 `pp=<已读>/<总数>` 和速率。请求生成时每 2 秒出现一行 `live`。每个请求以一行 `done` 结束：

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<提示词 token>/<缓存>c`：速率只统计新读的 token。
- `acc`：被接受的 draft 除以提供的 draft。`dl`：每个窗口的 token 数。请求没有 draft 时两者都不出现。
- `end`：`stop`、`length`、`cancelled`、`disconnect` 或 `error`。
- `hit`：专家缓存命中率。`pcie`：路由专家中经 PCIe 读取的比例。

引擎自己的 `basalt ...` 行写入 `~/.cache/basalt/<id>/engine.log`，每个模型文件一个目录（`<id>` 是从文件中取出的 16 位
十六进制数）；引擎启动失败时 `[server] engine log: PATH` 会指出它。该目录也存放会话缓存。不会从模型文件解包任何
内容：服务器从文件 section 读取分词器，引擎与 `basalt-vision` 就地读取其中的 vision projector。

## 统计页面

服务器地址提供一个页面，每秒从 `/metrics`、`/slots` 和 `/api/logs` 更新：GPU 负载、功耗、VRAM 和温度、RAM 与磁盘、
带 60 秒图表的 decode 与 prefill 速率、槽位、最新请求，以及控制台行。

## 固定共享提示词前缀

对于发往 `/v1/chat/completions` 的纯文本请求，用 `strata_prefix` 标记共享前缀的末尾。
例如，发送 `"strata_prefix": {"messages": 1}` 可以固定第一条消息。
`{"message": 0, "chars": 1200}` 固定到第 0 条消息的前 1,200 个字符，
`{"tokens": 12345}` 则直接指定格式化提示词中的 token 边界。

引擎在边界创建检查点，并在现有检查点数量上限内保留一个固定点。成功创建的新固定点会取代旧固定点。
只有 token 前缀完全相同时才能复用。
当请求从其固定点恢复时，引擎跳过将上一条问题的后缀暂存到内存的步骤。后续请求省略 `strata_prefix` 时，
也可以复用匹配的检查点。

固定前缀需要串行服务，且 `--prompt-cache` 至少为 3。无效字段返回 HTTP 400。
对于格式有效但无法确定可用边界或当前模式不支持的提示，引擎记录原因后忽略。
如果提示词从指定边界之后恢复，较早的边界需要已有检查点。启用 RAM 会话暂存时，固定点可以随会话一起暂存，
并在常规淘汰时保留。固定点保护适用于当前运行的引擎中的内存会话。

## 磁盘上的会话：`--conversation-cache-disk-mib`

`0` 表示关闭。给定预算后，至少 8,192 个 token 的会话在离开 RAM、离开会话或退出时写入模型缓存目录下的 `conversations`。
只存系统提示词和最后三轮的状态。文件与创建时的模型和设置绑定，并按哈希校验；坏文件会被删除。目录受预算限制
（最久未用的先删），并且每次写入总是给卷留下 4 GiB 空闲。重启后，以已存会话开头的提示词会把它读回来。

## 出借 VRAM

对于单 GPU Flash-Next 服务器，`--vram-elastic` 允许通过 `POST /v1/vram` 在请求之间调整
专家缓存。发送 `{"reserve_mib": 12288}` 这样的 JSON 请求体，目标是留出 12 GiB，或发送
`{"reserve_mib": null}` 恢复启动时的保留量。响应中的 `vram_free_mib` 给出实际空闲量。

使用 `--vram-elastic-ssd` 可以启用调整并以文件作为淘汰后的后备。它适用于文件映射专家源，
包括 `--resident-experts` 使用的紧凑 RAM 层。现有 RAM 副本仍可使用。已释放槽位中的专家如果
没有 RAM 副本，就在需要时从模型文件读取，包括缓存重新扩张时。保留并借给 prefill 的槽位仍会
获得提示词读取所需的 RAM 副本。出借期间和重新扩张时，冷文件读取可能增加延迟。操作系统可以缓存文件页。

## 睡眠：`--idle-sleep`

在没有请求达到给定秒数后，引擎释放它的 VRAM（驱动把 GPU 状态移到主机内存）。进程和它在 RAM 里的专家副本保留。下一个请求
几秒内唤醒它。仅 Linux。当 GPU 状态放不进空闲 RAM（还要留 8 GiB）时，服务器保持清醒。`--idle-unload` 改为结束进程。

## 内存下限

Basalt 会拒绝让机器没有内存可用的设置，并且绝不会缩小你要求的量：

- `--vram-reserve-mib` 低于 256 时在 Windows 和 WSL2 上被拒绝（Linux 上 128）：空闲 VRAM 更少会让驱动把 GPU 内存换页。
- `--ram-reserve-mib`（默认 2048）是留给系统其余部分的空闲 RAM。引擎先分配自己的 host 缓冲，或者在之后页锁定时占住它们的
  RAM；专家层随后取得空闲 RAM 减去保留量、再减去驱动对其 pin 住页面的跟踪（启动日志里的 `RAM floor ...`）。当一部分专家仍留在文件里时，
  专家层还会给读取这些专家所经过的操作系统文件缓存留一个下限：一个提示词 chunk 的文件读取量，加上这些专家中两层的份额，
  至少 4 GiB。在很小的保留量旁边闲置的程序可能被换出。
- 服务期间 RAM 守卫守住保留量：低于它时，把会话停放到磁盘或丢弃。请求最多等 30 秒让 RAM 回来。只有在 RAM 危急时（空闲低于
  1 GiB，或在内存压力下低于保留量）运行中的请求才会以错误停止。`--ram-reserve-mib 0` 关闭守卫。
- SSD 上的专家给出一条警告，所有模型相同：`N experts on SSD (X GiB) · free X GiB RAM`。控制台重复它，统计页面把它的
  Experts 块变为琥珀色。
- 磁盘层保持比保留量高 1 GiB 的下限。
- 会让空闲低于该下限的 `--resident-budget-gib` 会被拒绝，并给出最大的安全值。

## 视觉：`--vision`

`--vision off | dynamic | cpu | <GPU 编号>`（配置：`server` 中的 `"vision"`）。编码器是 Basalt 自己的，所有模式给出的嵌入
逐位相同。所有模式都就地读取模型文件 `vision/mmproj` section 中的 projector。文本仍可能因模式而不同：sidecar 的 VRAM
开销会缩小专家缓存，而哪些专家在 GPU 或 CPU 上运行会改变 logits 的最后几位，所以贪心答案可能在某些 token 后分叉
（`dynamic` 以不同的缓存大小也是如此）。

| 模式 | 编码器运行在 | VRAM 开销 |
| --- | --- | --- |
| `off` | 不运行 | 无 |
| GPU 编号 | 那张卡上的 sidecar `bin/basalt-vision` | 约 2.2 GiB 的专家缓存 |
| `dynamic` | 引擎内，主 GPU 上 | 静息时不占（0.85 GiB pinned RAM） |
| `cpu` | CPU 上的 sidecar | 无 |

`dynamic` 为每张图借用缓存的最后几个槽位，之后再填回（约 70 ms），所以之后缓存完全一致。请求可以命名哪些图像：
[图像来源](configuration/image-sources.md)。图像不能放在系统提示词里。
