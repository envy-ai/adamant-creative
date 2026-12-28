# 实时生成约束

[English](../generation-guards.md) · [SillyTavern 内置过滤](sillytavern.md)

[Adamant 套话基准](slop-benchmark.md)介绍可选的服务器报告，包括单词、正则、N 元词组、替换和连续置信度记录。[创意解码说明](creative-decoding.md)介绍用于构思的词首掩码与拟议的软性短语限制。

## 设置

Adamant 可在一次 Chat Completions 请求中运行 ai-rpg 的文本与 XML 检查。
在本机安装 ai-rpg 及其 Node.js 依赖，确保 PATH 中有兼容的 Node.js 运行时。
在模型配置中设置 `server.generation-guard-worker`，或传入对应的服务器选项。

```sh
--generation-guard-worker /absolute/path/to/ai_rpg/GenerationGuardWorker.js
```

工作进程执行由服务器管理员选定的可信代码。仅对可信客户端启用此功能。
请求可以携带正则表达式和游戏历史。每轮生成启动一个独立的 Node 进程，
老生代堆上限为 512 MiB，每条 JSON 命令上限为 16 MiB，响应超时为 10 秒。

使用单设备、单会话的 Qwen4 或 Flash-Next，设置 `--spec 0`，使用常驻 KV
或以主机内存为后备的流式 KV。请为检查点预留额外显存。模型加载后，
通过 `GET /health` 确认 `generation_guards: 1`。所选模型不支持或显存分配
失败时请求会报错。不支持图像、强制工具调用、停止字符串或结构化响应格式。
普通请求跳过工作进程和检查点分配。

## 请求

在流式或非流式 OpenAI Chat Completions 请求中加入以下字段。
可任意组合 XML 检查、正文检查和触发式词首掩码。此例检查单个文本元素中的内容，并在其结束标签处停止。

```json
{
  "generation_guards": {
    "mode": "verify",
    "lookahead_words": 100,
    "prefill": "",
    "xml": {
      "mode": true, "allowToolCalls": false,
      "schema": {
        "name": "root", "min": 1, "max": 1, "children": [],
        "allowText": true, "markup": false
      }
    },
    "prose": {
      "proseMode": "structured", "proseTags": ["root"],
      "wordThresholds": [["crimson", 0]],
      "regexDefinitions": [{"name": "stock phrase", "pattern": "a silent testament", "flags": "i", "ppm": 0}],
      "includeNgrams": true,
      "ngramEntries": [{"normalizedTokens": ["velvet", "shadow"], "normalizedNgram": "velvet shadow", "allowedPpm": 0}],
      "historySegments": [], "npcNameStopwords": [],
      "baseSegments": [], "supplementalSegments": []
    }
  }
}
```

在 ai-rpg 中，将 `ai.adamant_generation_guards` 设为 `verify` 可保留本地
检查并记录差异，设为 `on` 由服务器执行，设为 `off`（默认值）仅在本地检查。
两种启用模式在 Adamant 中执行相同的规则。可通过
`ai.adamant_guard_lookahead_words` 调整默认的 100 词窗口。客户端解析 YAML
规则与 XML 模式引用，每次请求都发送完整的 JSON 定义。逻辑前缀 `prefill`
不可修改，提示词应已包含相应内容。

## 触发式词首掩码

在单次请求中设置 `generation_guards.creative_decoding`，可以单独使用，也能与 XML 和正文检查同时使用。确认 `/health` 同时返回 `creative_decoding: 1` 和 `token_prefix: 1`。工作进程会在初始化时确认支持。省略此项时生成行为不变。

```json
{
  "generation_guards": {
    "creative_decoding": {
      "beginnings": "verbs",
      "seed": 427,
      "triggers": [
        {"literal": "<action>"},
        {"pattern": "^Idea [0-9]+: ", "flags": "im", "beginnings": ["Ru", "Wa", "Mo"]}
      ]
    }
  }
}
```

示例中的 `<action>` 使用共享的 `verbs` 预设。以 `Idea 12: ` 这类编号开头的行从三个自定义词首中选取一个。所需空格应显式给出。只提供一个词首即可固定开头。

若词元 `>R` 补全了 `<action>`，服务器会回退该词元，仅重新编码 `>`。若匹配恰好结束于词元边界，则无需重放。选择 `Ru` 后，下次采样可选取任何以这组字节开头的合格词元，包括 `Ru` 本身。随后立即恢复正常采样。按 `R` + `ush` 拆分的单词在 `Ru` 掩码下无法使用这种拆分方式。服务器排除停止词元和被完全禁用的词元后，会移除无普通词元可匹配的词首，若列表为空则拒绝请求。

掩码先于 `top_k`、`top_p` 和 `min_p` 生效。采样器仅对合格词元排名，在保留的列表上计算累积概率，并以概率最高的合格词元为基准计算 `min_p` 阈值。最终抽样使用经温度调整后的剩余权重。[API 返回的对数概率](configuration/sampling.md#生成-token-的对数概率)仍反映原始分布。

- 提供 1–256 条触发规则。每条指定非空、区分大小写的 `literal` 或 ECMAScript 正则 `pattern`，长度上限为 4,096 个 UTF-16 码元。可选的正则 `flags` 使用已安装的 Node 运行时。默认全局搜索，不支持粘滞匹配，忽略零长度匹配。
- 触发规则自己的 `beginnings` 优先于共享的 `creative_decoding.beginnings`。两处都可以填写预设名称或自定义列表。列表可含 1–4,096 个非空白字符串，每个最多 256 个 UTF-16 码元。工作进程从去重且未使用的词首中等概率抽取。同一请求中的所有触发规则共享使用记录。某条规则的列表用尽时，仅重置该列表中的词首。回退不会撤销抽取记录。可选的 `seed` 是独立于模型种子的 32 位无符号整数。
- 匹配新增的可见输出，包括标记。匹配可从预填内容开始，但必须在新采样的文字中结束。隐藏思考和原生工具参数不参与匹配。请使用明确的分隔符，可选尾随空白到来之前就可能完成匹配。多条规则命中时取结束位置最靠前的一条，位置相同则按配置顺序选择。
- 服务器核对重放的字节并为下一次采样预留空间。空间不足时保留原词元。重放的文字占用输出额度，没有采样概率。
- XML 和正文纠正优先执行，并检查改写后的文字。强制替换不会触发下一次掩码。重放时同一边界不会重复触发。应选择自由文本的标记，避开 ID 或数值等受限字段。

工作进程自带的 `data/recoding-prefixes.json` 提供四种预设。两处都省略 `beginnings` 时使用 `verbs`。预设名称表示来源词表的词性。掩码只约束前两个字母，因此模型仍可选用其他词性的单词。

| 预设 | 来源词表 | 词首数 |
| --- | --- | ---: |
| `general` | 以下三类各取前 2,000 个，合并去重后共 5,394 个词 | 164 |
| `verbs` | 前 1,000 个动词 | 84 |
| `nouns` | 前 1,000 个普通名词 | 90 |
| `adjectives` | 前 1,000 个形容词 | 97 |

词频排名采用[美国国家语料库](https://anc.org/data/anc-second-release/frequency-data/)的书面语和口语数据，按词性分别汇总同一原形的词频，修正明显的标注错误，同频词按字母顺序排列。每种预设按首次出现顺序保留至少四个不同单词共用的双字母词首，首字母大写。无需运行时下载。

在 ai_rpg 中按提示词标签设置触发规则。下例让地区和地点的 NPC 构思使用通用词首，让行动建议使用动词词首。

```yaml
ai:
  adamant_generation_guards: "on"
  adamant_creative_decoding:
    region_npc_generation:
      beginnings: general
      triggers:
        - literal: "<concept>"
    location_npc_generation:
      beginnings: general
      triggers:
        - literal: "<concept>"
    action_suggestions:
      beginnings: verbs
      triggers:
        - literal: "<action>"
```

## 检查与回退

工作进程先检查 XML，再按纯文本、结构化文本或描述模式检查已确定的正文。
它处理跨词元的 UTF-8 字符，等到单词边界明确后再判断。规则将每百万词中的
出现次数与给定阈值比较。近期重复检查最多使用 20 条基础片段和 80 条助手片段。
隐藏的推理和原生工具参数不参与正文检查。

Adamant 通过本地管道发送采样词元和概率最高的 20 个候选项。工作进程可选择
替代项、保留词元中未违规的前缀，或在模式规定的文档边界精确结束。服务器暂存
末尾词窗、未完成的标记和仍可修改的标量。若需修改已发布内容，服务器会明确报错。
跨度很大的正则表达式或 XML 作用域可能需要更大的窗口。

当 ai-rpg 工作进程能确定唯一的 XML 根元素时，它会暂存可见输出，直到出现
该根元素的开始标签。若模型先采样到 EOS，工作进程可丢弃一次草稿，在同一次
请求中从所需的开始标签继续生成。助手前缀须为空或仅含空白字符，且至少还剩
两次操作预算。隐藏的推理会保留，原生工具调用仍按原有方式处理。存在多个可选
根元素时，工作进程不会自行选择。已丢弃的词元仍计入预算，应用会验证新的响应。

在描述模式下，词窗仅适用于当前尚未闭合的描述字段。结束标签通过验证后，服务器
即发布该字段，其他 XML 内容也会在安全时立即发送。未启用正文规则的具名模式仅执行
XML 检查。基础 XML 纠错仍可能需要之前的词元。

缓冲期间，若至少两秒没有发布词元或发送进度注释，Adamant 会在一次检查完成时
发送 SSE 注释（`: generation-guard-progress`）。对于已协商启用约束的请求，
ai-rpg 收到该信号后会重置流式超时计时器。普通保活消息不会重置计时器。

GPU 保留提示词检查点，每隔 16 个词元保存一个滚动检查点，覆盖 160 个词元，
显存分配总上限为 1536 MiB。更远的回退从提示词检查点开始重放。重放时重建词元与
惩罚历史，不发布中间采样结果。每次分支消耗一次操作预算，丢弃的采样词元也计入
预算。最终输出仍受词元上限约束。达到长度上限时 XML 可能不完整，应用仍应验证最终
文档。参见[精度说明](precision/index.md)。
