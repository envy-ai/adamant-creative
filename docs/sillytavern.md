# SillyTavern with Adamant Creative

[简体中文](zh/sillytavern.md)

Adamant can filter stock English phrases as it generates a reply. SillyTavern sends a normal text chat request. No extension, external guard worker or extra service is needed.

## 1. Start Adamant

Extract the [release archive](https://github.com/envy-ai/adamant-creative/releases/latest) for your platform. You'll need [CUDA 13, a supported GPU and Python 3.10+](platforms.md#release-archives). Download a [Qwen3.8-Flash-Next pack](models/qwen38-flash-next.md) separately. Run these commands from the extracted folder, replacing the model path with your own.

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

Only the last command is needed on later starts. Keep the terminal open. After the model loads, open [the health page](http://127.0.0.1:8080/health) and check for `"slop_filter": 1`. The separate `generation_guards` and `slop_log` fields can both be zero.

## 2. Connect SillyTavern

On the same computer, open **API Connections** and use these [custom endpoint settings](https://docs.sillytavern.app/usage/api-connections/openai/).

| Setting | Value |
| --- | --- |
| API | Chat Completion |
| Chat Completion Source | Custom (OpenAI-compatible) |
| Custom Endpoint (Base URL) | `http://127.0.0.1:8080/v1` |
| Custom API Key | Leave blank for the command above |
| Model ID | `creative` |

Click **Connect**, then **Test Message**. Streaming works. Leave custom stop strings, tools, images and structured output off. If short replies use up their budget on reasoning, add `enable_thinking: false` under **Additional Parameters → Include Body Parameters**.

## Choose the rules

Use one of these options in the launch command above. Each enables server-side filtering.

| Option | Rules loaded at startup |
| --- | --- |
| `--slop-filter` | [default_slop_filter.yaml](../default_slop_filter.yaml) from the installation folder, copied from ai_rpg’s `defs/slopwords.yaml` |
| `--slop-filter-file mine.yaml` | Only your file |
| `--slop-filter-add story.yaml --slop-filter-add names.yaml` | Bundled rules, then both additions |
| `--slop-filter-file mine.yaml --slop-filter-add story.yaml` | Your base, then the addition |

For example, save this as `story.yaml` and add `--slop-filter-add story.yaml` to the command.

```yaml
slopwords:
  shimmer: 0
ngrams:
  "velvet shadow": 0
regexes:
  - pattern: '/a silent testament/i'
```

Later files replace matching words, normalized n-grams and regex names. Unnamed regexes use the pattern as their name. The `ngram_whitelist` lists combine with the common words skipped during n-gram matching. A file can set `default` for word thresholds and `ngram_default` for n-grams. An entry set to `default` uses the value in that file or inherits the preceding value. Earlier entries keep their thresholds. Restart after editing.

## What gets filtered

Adamant checks visible text as it streams. It replaces a match when its frequency in the current reply exceeds the allowed occurrences per million words. Zero blocks the first match. A regex without `ppm` uses zero. A positive threshold can also block the first match in a short reply. Filtering can shorten replies or omit details, even in quotations.

The bundled rules include English words, character names and a regex that blocks Han characters. Use your own base for Chinese chat. Regexes use `/pattern/flags` syntax with Python’s `regex` package, ignore asterisks in the text and look back up to 512 characters before the pending text. The `forbidden_tropes` section supplies prompt ideas in ai_rpg and has no effect on matching here.

This applies to text Chat Completions on one Qwen4 or Flash-Next slot with speculation off. The command reserves 2,048 MiB of VRAM for checkpoints and other temporary allocations. If you see `decode rollback: out of memory`, increase the reserve or free GPU memory. Remove all three filter options to turn filtering off. [Slop logging](slop-benchmark.md) is a separate reporting feature.
