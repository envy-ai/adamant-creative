# 在 SillyTavern 中使用 Adamant Creative

[English](../sillytavern.md)

Adamant 可在生成回复时过滤常见的英文套话。SillyTavern 只需发送普通的文本聊天请求，无需安装扩展、外部约束工作进程或其他服务。

## 1. 启动 Adamant

解压适用于你所在平台的[发布包](https://github.com/envy-ai/adamant-creative/releases/latest)。需要 [CUDA 13、受支持的 GPU 和 Python 3.10 或更高版本](platforms.md#发布归档)。另行下载 [Qwen3.8-Flash-Next 模型包](models/qwen38-flash-next.md)。在解压目录中运行以下命令，将模型路径替换为实际路径。

**Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bin/basalt serve "/path/to/model.basalt" --alias creative --gpu 0 --spec 0 --slop-filter --vram-reserve-mib 2048
```

**Windows**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\bin\basalt.exe serve "C:\models\model.basalt" --alias creative --gpu 0 --spec 0 --slop-filter --vram-reserve-mib 2048
```

以后启动只需运行最后一条命令。保持终端开启。模型加载完毕后，打开[健康检查页面](http://127.0.0.1:8080/health)，确认显示 `"slop_filter": 1`。独立的 `generation_guards` 和 `slop_log` 两个字段都可以为零。

## 2. 连接 SillyTavern

在同一台电脑上打开 **API 连接**，按下表配置[自定义端点](https://docs.sillytavern.app/usage/api-connections/openai/)。

| 设置 | 值 |
| --- | --- |
| API | Chat Completion |
| 聊天补全来源 | Custom (OpenAI-compatible) |
| 自定义端点（基础 URL） | `http://127.0.0.1:8080/v1` |
| 自定义 API 密钥 | 使用上述命令时留空 |
| 模型 ID | `creative` |

点击 **Connect**，再点击 **Test Message**。支持流式输出。请关闭自定义停止字符串、工具、图像和结构化输出。如果短回复的词元预算被思考过程耗尽，可在 **Additional Parameters → Include Body Parameters** 中添加 `enable_thinking: false`。

## 选择过滤规则

在上面的启动命令中任选一种方式即可启用服务端过滤。

| 选项 | 启动时加载的规则 |
| --- | --- |
| `--slop-filter` | 安装目录中的 [default_slop_filter.yaml](../../default_slop_filter.yaml)，复制自 ai_rpg 的 `defs/slopwords.yaml` |
| `--slop-filter-file mine.yaml` | 仅使用自己的文件 |
| `--slop-filter-add story.yaml --slop-filter-add names.yaml` | 先加载随附规则，再依次合并两个文件 |
| `--slop-filter-file mine.yaml --slop-filter-add story.yaml` | 先加载自己的基础文件，再合并补充文件 |

例如，将以下内容保存为 `story.yaml`，并在命令中加上 `--slop-filter-add story.yaml`。

```yaml
slopwords:
  shimmer: 0
ngrams:
  "velvet shadow": 0
regexes:
  - pattern: '/a silent testament/i'
```

后加载的文件会覆盖相同的单词、归一化后的 N 元词组和同名正则表达式。未命名的正则表达式以模式本身为名称。各文件的 `ngram_whitelist` 列表会与 N 元词组匹配时跳过的常用词合并。文件可通过 `default` 设置单词默认阈值，通过 `ngram_default` 设置 N 元词组默认阈值。值为 `default` 的条目使用本文件中的默认值，未指定时继承上一个默认值。先前条目的阈值保持不变。修改后请重启。

## 过滤范围

Adamant 在流式生成时检查可见文本。当匹配项在当前回复中的出现频率超过每百万词允许的次数时，Adamant 会进行替换。阈值为零时，首次匹配就会触发过滤。省略 `ppm` 的正则表达式使用零。回复较短时，正阈值也可能在第一次匹配时触发过滤。过滤可能缩短回复或丢失细节，即使引文也会受到影响。

随附的规则包括英文单词、角色名和一条会屏蔽汉字的正则表达式。中文聊天请使用自己的基础文件。正则表达式采用 `/pattern/flags` 语法，使用 Python 的 `regex` 包，匹配时忽略文本中的星号，并在待发送文本之前最多回看 512 个字符。`forbidden_tropes` 在 ai_rpg 中提供提示词素材，不参与这里的匹配。

此功能适用于关闭推测解码的单槽位 Qwen4 或 Flash-Next 文本聊天补全。上述命令为回退检查点及其他临时分配预留 2,048 MiB 显存。如果遇到 `decode rollback: out of memory`，请增大预留值或释放显存。移除上述所有过滤选项并重启即可关闭过滤。[套话日志](slop-benchmark.md)是独立的报告功能。
