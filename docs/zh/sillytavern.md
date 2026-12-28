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

## 过滤范围

[内置列表](../../serve/engine/slop_filter.py)包含“the air was thick with”和“with practiced ease”等英文短语。匹配时忽略 ASCII 字母大小写和连续空白的差异。Adamant 在发送前替换即将构成套话的最后一个词元。这可能缩短句子或丢失细节，即使是引文也会受到影响。如果剩余词元预算内没有合适的替代项，回复可能提前结束。

此功能适用于关闭推测解码的单槽位 Qwen4 或 Flash-Next 文本聊天补全。上述命令为回退检查点及其他临时分配预留 2,048 MiB 显存。如果遇到 `decode rollback: out of memory`，请增大预留值或释放显存。重启时去掉 `--slop-filter` 即可关闭过滤。[套话日志](slop-benchmark.md)是独立的报告功能。
