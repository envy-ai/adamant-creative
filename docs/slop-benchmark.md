# Adamant slop logs and long-story benchmarks

[简体中文](zh/slop-benchmark.md) · [Creative decoding proposal](creative-decoding.md) · [Generation guards](generation-guards.md)

Adamant writes optional per-completion reports. Use an ordinary Chat Completions client to discover expressions in a long story without a game, save, or ai_rpg checkout. With live filtering, the same report also shows what the guard tried to change and which replacements survived.

## Enable logging

1. Add `--slop-log-dir /path/to/private/logs` to `bin/basalt serve`, or set `slop-log-dir` in the server JSON. This permits logging and advertises `slop_log: 1` on `/health`. Keep the directory private. Snippets can reveal story or game details. The operator manages retention.
2. Optionally set `--slop-log-rules FILE` to a JSON file containing the `rules` object shown below, without the outer request. Regex rules require Node.js on PATH. Live filtering additionally requires the [guard worker](generation-guards.md) with observation support.
3. On `POST /v1/chat/completions`, omit `slop_log` or use `false` for normal generation. Use `true` to scan with the active prose guard rules, otherwise the operator profile. With neither, Adamant only discovers repeated phrases. An explicit `rules` object takes precedence over the profile. Active guard rules remain included and their PPM limits take precedence for shared labels. Logging thresholds never enable enforcement.
4. In ai_rpg, set `ai.adamant_slop_log` to `true` or `{confidence_breaker: true}` for negotiated prose guards. Leave it off for ordinary play. ai_rpg still owns the YAML and sends resolved JSON to Adamant.

## Example request

Choose the served model ID and a token budget that fits its context. For a filtered comparison, also send the ordinary `generation_guards` settings. Preserve the prompt, model, sampling and seed for each pair.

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

## Read the report

The response includes this metadata once, in the JSON object or the final SSE data chunk before `[DONE]`. Paths are relative to the configured server directory. Only the server chooses filenames.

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

- `summary.json` identifies the model, UTC completion time, usage, sampling fields, prompt and rule hashes, finish reason, normalization version and settings. `rules` includes configured rules with zero hits. Rows sort by attempted count, then final count.
- `events.jsonl` contains draft observations, published hits and optional confidence candidates. Draft offsets use UTF-16 in the visible branch, with byte offsets when supplied by the worker. Published offsets count Unicode code points in the indicated prose segment. Confidence offsets count code points in visible assistant content. End offsets are exclusive.
- Missing permission, invalid options and unavailable scoring capabilities are errors. Cancellation produces no completed report. A final scan or write failure returns `status: incomplete` with an error and preserves the reply. Only process directories with a finalized `summary.json`.
- Limits per completion include 4 MiB of visible output, 524,288 scored spans, one million discovery windows and one million normalized windows, 200,000 events and 64 MiB of event data. Regex scanning runs with a ten-second timeout. The live worker stops observation at its draft limit of 65,536 events or 8 MiB of matched text and keys. Filtering continues and the report is marked incomplete.

## What gets counted

Plain requests scan new visible assistant content. Guarded requests use the worker’s extracted prose segments, excluding prefill. Prompt text, hidden reasoning and tool arguments are outside the benchmark. A span can match several rules. Only the winning intervention gets replacement credit.

| Kind | Measurement |
| --- | --- |
| Word | Case-insensitive English words with an optional internal apostrophe. All matches count, including those within the PPM allowance |
| Regex | Global ECMAScript matches after removing asterisks. `variants` and `attempted_variants` preserve exact surface forms. `zero_width` is separate from positive-length totals |
| Configured or history n-gram | Normalized word windows with common words and `npcNameStopwords` removed. Draft events retain configured and history sources when available |
| Discovered n-gram | Overlapping windows of consecutive words including function words. Defaults to lengths 3–6 and at least two occurrences. Choose distinct `discover_ngrams` lengths from 2–16 or `[]` to disable. `min_occurrences` only filters discoveries. Configured labels take precedence |

### Interpret filtered counts

- `attempted` counts distinct observed occurrences before suppression. Each draft `occurrenceId` contributes once across retries. `regenerated` counts observations in regenerated text. `attempts` counts actual correction attempts, including repeated tries. `selected` marks the winning rule in draft events.
- `allowed` counts matches surviving the worker’s final check. `replaced` counts resolved corrections whose changed branch survives and whose original occurrence disappears. `final` independently scans the published prose. A rule with `observed_draft: false` has only final evidence, so its attempted and allowed counts equal its final count.
- `attempted_ppm` and `final_ppm` use eligible published words. `replacements_per_10k` uses the same denominator. `suppression_rate` divides replacements by distinct attempts. For n-grams, `repeats` excludes the first occurrence and `window_ppm` uses all eligible windows of that length. Undefined rates are `null`. History can affect enforcement thresholds separately.

### Confidence Breaker

Set `slop_log.confidence_breaker` to `true` for the passive detector, or supply an object. Defaults are `min_hits: 8`, `max_span_tokens: 32`, `context_chars: 0` and probability bounds 0.5 and 0.999. Set `lower` and `upper` independently, for example `"lower": {"metric":"raw_logit","value":18}` and `"upper": {"metric":"probability","value":0.999}`. These are trial values.

A selected token above the upper bound pauses an active run. Otherwise a token at or above the lower bound counts as a hit. Lower scores, unaligned or forced spans and prose boundaries end runs. Events contain the phrase, hits, pauses, token IDs, probabilities and optional raw logits. Increase `context_chars` to include nearby prose. Candidates are for manual review. No sampler adjustment or rule edit occurs.

Confidence scoring requires a single slot with logprob support and no structured response format. Raw thresholds additionally require a rebuilt engine advertising `raw_logit=1`. Scoring can add latency. Text-only reports require no scores. Public token scores still require `logprobs: true`.

## Example report

For a story with 20,000 eligible words, no history and filtering off, the following rows illustrate the published view. The word appears once at 50 PPM under a 100 PPM allowance. The regex exceeds its reference threshold. Both remain visible in the report and neither produces a replacement.

| Kind | Phrase or rule | Hits | PPM per story word | Configured PPM | Replacements |
| --- | --- | ---: | ---: | ---: | ---: |
| Word | tapestry | 1 | 50 | 100 | 0 |
| Regex | testament | 3 | 150 | 50 | 0 |
| Configured pair | velvet shadow | 2 | 100 | 0 | 0 |
| Discovered four-word phrase | at the edge of | 8 | 400 | — | 0 |

## Comparing models

Use several prompts and seeds, record model build and control vectors, and pool hits and denominators before dividing. Compare distinct stories affected alongside PPM. Each completion is independent. To study cross-chapter matches, assemble the continuous text separately.

Filtered runs expose rejected phrases and retry cost. After the first rewrite the story can diverge from an unfiltered run with the same seed. Use separate unfiltered runs to estimate natural frequency. Adding replacements to final hits cannot reconstruct that story.
