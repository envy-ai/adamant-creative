# Tandem pattern editing

[简体中文](zh/tandem.md) · [Concurrent requests](running.md#concurrent-requests---parallel-n) · [Numerics](precision/qwen38-flash-next.md#tandem-decoding)

Tandem lets the same model inspect its proposed continuation in another slot. The editor sees the original instructions and the committed answer. Its system prompt asks it to break unwanted repetition in wording, syntax or ideas while preserving intentional patterns, numbering, markup, refrains and style. It can change one token per decision. This experimental mode can introduce errors and costs additional inference time.

## Setup

Use Flash-Next on one GPU with a compatible additive control vector. Set the following fields on the model entry. The file and peak strength come from the server operator.

```json
{
  "parallel": 2,
  "max-context": 131072,
  "spec": 0,
  "kv": "int8",
  "tandem-vector": "/path/to/creativity.gguf:0.07030174"
}
```

Use the normal divided context with two slots. The engine flag is `--tandem-vector FILE:SCALE`. Leave the other control-vector settings unset. Check for `"tandem": 1` on `GET /health` after loading. Ordinary requests can run concurrently and never apply this vector. A tandem request waits for both slots, takes them exclusively and discards their live prompt state. Requests that arrive during editing wait until the pair is released. Single-slot features such as generation guards and TinyBrain sessions are unavailable with this configuration.

## Request

Send a collected text request to `POST /v1/chat/completions`. Supply the model alias when routing among models.

```json
{
  "messages": [
    {"role": "user", "content": "Write four numbered sentences. Start each with the words \"At dawn\"."}
  ],
  "max_tokens": 150,
  "temperature": 1,
  "top_p": 0.95,
  "top_k": 20,
  "seed": 2171,
  "tandem": {
    "mode": "lookahead",
    "writer_curve": false,
    "editor_curve": false,
    "trace": false,
    "verify_state": false
  }
}
```

| Mode | Decision |
|---|---|
| `off` | Writer alone through the same manual decode path. Only the writer may use the curve. |
| `token` | Judge one proposed token. The editor emits a single verified ✓ token (with or without one leading space) to approve or supplies its first replacement token. |
| `lookahead` | Judge up to eight indexed tokens, stopping at a completed `</concept>`. The editor emits ✓ or a one-based position and the first replacement token. The writer replays the accepted prefix and drops the suffix after an early veto. |

Both contexts use non-thinking prompts. Text messages, a positive token limit, temperature, top-p, top-k, min-p and seed are supported. The editor uses greedy decoding. The server rejects streaming, tools, images, stop sequences, additional filters and other sampling interventions. Both prompts need room for the answer, and the editor also needs room for the temporary input.

Each curve switch starts the selected context at peak during prefill. At concept i, starting at one, the multiplier is `(max(0, 60 - i) / 59)^5`. The closing tag advances the following prediction. Only committed tags count. Without these tags a selected curve stays at peak. Leave both switches off for unsteered editing.

The server retains the proposal on malformed or unchanged replacements. It protects line breaks, numbering, markup, and matching quoted phrases on a best-effort basis. This is a model judgment with local checks. It does not enforce a schema. Check format compliance on the resulting text.

## Diagnostics

The response's `usage` counts writer prompt tokens and committed answer tokens. The `tandem` object includes editor prompt and temporary token counts, decisions, approvals, overrides, protected and invalid attempts, writer rollbacks, discarded suffix tokens, replay work and elapsed seconds. A replacement at the last draft position can change the answer without rewinding the writer. Editor verdicts and temporary input never enter its retained answer history.

Enable `trace` only for debugging. It returns prompt and answer token IDs and the decision history, which can expose sensitive prompt content. `verify_state` performs extra pre-generation checkpoint and replay checks on each admitted slot and returns digests. Both options default to false.
