# Adamant 套话日志与长篇故事基准

[English](../slop-benchmark.md) · [创意解码提案](creative-decoding.md) · [生成约束](generation-guards.md)

Adamant 可按需为每次生成写入报告。用普通的 Chat Completions 客户端即可在长篇故事中发现惯用表达，无需游戏、存档或 ai_rpg 源码。启用实时过滤时，报告还会列出约束尝试修改的内容，以及最终保留的替换。

## 启用日志

1. 为 `bin/basalt serve` 添加 `--slop-log-dir /path/to/private/logs`，或在服务器 JSON 中设置 `slop-log-dir`。这样会允许记录日志，`/health` 也会返回 `slop_log: 1`。片段可能包含故事或游戏细节，请限制目录访问权限。保留期限由运营者管理。
2. 可选的 `--slop-log-rules FILE` 指向 JSON 文件，内容为下例的 `rules` 对象，不含外层请求。正则规则要求 PATH 中有 Node.js。实时过滤还需支持观察功能的[约束工作进程](generation-guards.md)。
3. 调用 `POST /v1/chat/completions` 时省略 `slop_log` 或设为 `false` 即为普通生成。设为 `true` 时优先使用当前正文约束规则，否则使用服务器配置。两者均无时只发现重复短语。显式提供的 `rules` 对象优先于服务器配置，仍会包含当前约束规则，同一标签的 PPM 限额以当前约束为准。日志阈值不会启用过滤。
4. 在 ai_rpg 中将 `ai.adamant_slop_log` 设为 `true` 或 `{confidence_breaker: true}`，供协商成功的正文约束请求使用。普通游戏保持关闭。ai_rpg 继续管理 YAML，并将解析后的 JSON 发给 Adamant。

## 请求示例

选择服务器提供的模型 ID，并根据上下文容量设置词元预算。进行过滤对照时，另传常规 `generation_guards` 设置。每组对照使用相同的提示词、模型、采样设置和种子。

```json
{
  "model": "story-model",
  "messages": [
    {"role": "user", "content": "Write a long mystery set in a riverside town. Follow the investigation through the spring flood. Write continuous prose with dialogue and a complete ending."}
  ],
  "max_tokens": 12000,
  "slop_log": {
    "rules": {
      "wordThresholds": [["tapestry", 100]],
      "regexDefinitions": [
        {"name": "testament", "pattern": "\\b(?:a|the) silent testament to\\b", "flags": "i", "ppm": 50}
      ],
      "ngramEntries": [
        {"normalizedTokens": ["velvet", "shadow"], "normalizedNgram": "velvet shadow", "allowedPpm": 0}
      ]
    },
    "discover_ngrams": [3, 4, 5, 6],
    "min_occurrences": 2
  }
}
```

## 读取报告

下列元数据在 JSON 响应对象或 `[DONE]` 前最后一个 SSE 数据块中出现一次。路径相对于服务器配置的目录。文件名仅由服务器决定。

```json
{
  "slop_log": {
    "run_id": "run_42",
    "status": "complete",
    "files": {
      "events": "run_42/events.jsonl",
      "summary": "run_42/summary.json"
    }
  }
}
```

- `summary.json` 记录模型、UTC 完成时间、用量、采样字段、提示词与规则哈希、结束原因、归一化版本和设置。`rules` 包括零命中的已配置规则。各行先按尝试出现次数、再按最终次数排序。
- `events.jsonl` 记录草稿观察、已发布命中和可选的置信度候选。草稿偏移量以可见分支的 UTF-16 码元计，工作进程提供字节偏移量时也一并记录。已发布偏移量以指定正文片段内的 Unicode 码点计。置信度偏移量以助手可见内容中的码点计。结束偏移量不包含在范围内。
- 缺少权限、选项无效或评分能力不可用会报错。取消后没有完整报告。最终扫描或写入失败时，保留回复并返回 `status: incomplete` 和错误信息。只处理已生成正式 `summary.json` 的目录。
- 每次生成的限制包括 4 MiB 可见输出、524,288 个评分片段、各一百万个发现窗口和归一化窗口、200,000 个事件和 64 MiB 事件数据。正则扫描超时为十秒。实时工作进程在达到 65,536 个草稿事件或 8 MiB 匹配文本和键的限制时停止观察，过滤继续执行，报告标为不完整。

## 统计范围

普通请求扫描助手新增的可见内容。有约束的请求使用工作进程提取的正文片段，排除预填内容。提示词、隐藏思考和工具参数均不计入基准。同一段文字可命中多条规则，只有获选的干预规则才计入替换。

| 类别 | 统计方法 |
| --- | --- |
| 单词 | 英文单词忽略大小写，内部可有一个撇号。计入全部命中，包括 PPM 限额内的命中 |
| 正则 | 删除星号后按 ECMAScript 全局匹配。`variants` 和 `attempted_variants` 保留原文形式。`zero_width` 与正长度命中分开统计 |
| 已配置或历史 N 元词组 | 按归一化词窗口匹配，去掉常用词和 `npcNameStopwords`。草稿事件在可用时保留配置与历史来源 |
| 自动发现的 N 元词组 | 对包含功能词在内的连续单词使用重叠窗口。默认长度为 3–6，至少出现两次。`discover_ngrams` 可指定 2–16 之间互不相同的长度，或用 `[]` 禁用。`min_occurrences` 只过滤自动发现项。已配置标签优先 |

### 解读过滤统计

- `attempted` 统计抑制前观察到的独立出现次数。多次重试的同一草稿 `occurrenceId` 只计一次。`regenerated` 统计重新生成的文本中的观察次数。`attempts` 统计实际纠正尝试次数，含重复尝试。草稿事件的 `selected` 标记获选规则。
- `allowed` 统计通过工作进程最终检查的命中。`replaced` 只统计修改后的分支保留且原命中消失的纠正。`final` 独立扫描发布的正文。若 `observed_draft: false`，该规则只有最终证据，尝试出现和允许次数均等于最终次数。
- `attempted_ppm` 和 `final_ppm` 使用符合条件的已发布词数。`replacements_per_10k` 使用相同分母。`suppression_rate` 为替换次数除以独立出现次数。N 元词组的 `repeats` 不计首次出现，`window_ppm` 以该长度的全部有效窗口为分母。未定义的比率为 `null`。历史数据可另外影响执行阈值。

### Confidence Breaker

将 `slop_log.confidence_breaker` 设为 `true` 启用被动检测，或提供设置对象。默认 `min_hits: 8`、`max_span_tokens: 32`、`context_chars: 0`，概率上下界为 0.5 和 0.999。可独立设置 `lower` 和 `upper`，例如 `"lower": {"metric":"raw_logit","value":18}` 和 `"upper": {"metric":"probability","value":0.999}`。这些数值仅供试验。

所选词元高于上界时暂停当前序列。否则，达到或超过下界则计一次命中。低分、无法对齐或强制生成的片段以及正文边界会结束序列。事件包括短语、命中、暂停、词元 ID、概率和可选的原始 logit。增大 `context_chars` 可保留周围正文。候选项供人工复核，不会调整采样或修改规则。

置信度评分要求单槽、支持对数概率且未使用结构化响应格式。原始阈值还要求重新构建的引擎声明 `raw_logit=1`。评分可能增加延迟。纯文本报告无需评分。要向客户端返回词元分数，仍需设置 `logprobs: true`。

## 报告示例

假设一篇故事包含 20,000 个符合条件的词，没有历史且关闭过滤，下表展示已发布视图。单词出现一次即 50 PPM，低于 100 PPM 的允许值。正则命中率超过参考阈值。报告中两者均可见，且都没有触发替换。

| 类别 | 短语或规则 | 命中次数 | 按故事词数计算的 PPM | 配置 PPM | 替换次数 |
| --- | --- | ---: | ---: | ---: | ---: |
| 单词 | tapestry | 1 | 50 | 100 | 0 |
| 正则 | testament | 3 | 150 | 50 | 0 |
| 已配置的二元词组 | velvet shadow | 2 | 100 | 0 | 0 |
| 自动发现的四元词组 | at the edge of | 8 | 400 | — | 0 |

## 比较模型

采用多个提示词和种子，记录模型构建和控制向量，先汇总命中与分母再相除。除 PPM 外还要比较受影响的独立故事数。每次生成独立计数。研究跨章节匹配时另行拼接连续正文。

启用过滤的运行可揭示被拒短语和重试成本。第一次改写后，故事可能与使用相同种子的未过滤版本分叉。另行运行未过滤基准来估计自然频率。把替换数加到最终命中数上无法重建原故事。
