# Live generation guards

[简体中文](zh/generation-guards.md) · [Built-in SillyTavern filter](sillytavern.md)

The [Adamant slop benchmark](slop-benchmark.md) documents optional server reports for words, regexes, n-grams, replacements and confidence runs. The [creative decoding notes](creative-decoding.md) cover word beginnings for brainstorming and proposed soft phrase limits.

## Setup

Adamant can run ai-rpg's prose and XML checks during a Chat Completions request.
Install ai-rpg and its Node.js dependencies locally. Put a compatible Node.js
runtime on PATH. Set `server.generation-guard-worker` in the model configuration
or pass the equivalent server option.

```sh
--generation-guard-worker /absolute/path/to/ai_rpg/GenerationGuardWorker.js
```

The worker is trusted executable code chosen by the server operator. Enable it
only for trusted clients. Requests can supply regexes and game history. Each
generation pass uses a fresh Node process with a 512 MiB old-space limit,
a 16 MiB JSON command limit and a ten-second reply timeout.

Use a single Qwen4 or Flash-Next session on one device, `--spec 0`, and resident
or host-backed streamed KV. Reserve extra VRAM for checkpoints. Check
`GET /health` for `generation_guards: 1` after the model loads. The request
fails if the selected model lacks support or allocation fails. Images, forced
tool calls, stop strings and structured response formats are unsupported.
Normal requests skip the worker and checkpoint allocation.

## Request

Add this field to a streaming or collected OpenAI Chat Completions request.
Choose any combination of XML, prose and triggered word beginnings. The example checks prose inside a single
text element and stops at its closing tag.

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

In ai-rpg set `ai.adamant_generation_guards` to `verify` to keep local
enforcement and log discrepancies, `on` for server enforcement, or `off`
(the default) for local checks alone. Both active modes enforce the same rules
in Adamant. Set `ai.adamant_guard_lookahead_words` to change the default of 100.
The client resolves its YAML rules and XML schema references into JSON. It
sends full definitions on each request. The logical `prefill` is immutable and
must already be accounted for in the prompt.

## Triggered word beginnings

Set `generation_guards.creative_decoding` on an individual request. It works alone or with XML and prose checks. Check for both `creative_decoding: 1` and `token_prefix: 1` in `/health`. The worker confirms support at initialization. Omission leaves generation unchanged.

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

Here `<action>` uses the shared `verbs` preset. A numbered line such as `Idea 12: ` selects from three custom beginnings. Supply any spaces you need. A single entry fixes the beginning.

A token like `>R` that completes `<action>` is rewound and only `>` is re-encoded. A match at a token boundary needs no replay. With `Ru` selected, the next sample can be any eligible token starting with those exact bytes, including `Ru` itself. Normal sampling resumes immediately. A word split as `R` + `ush` cannot use that split under a `Ru` mask. The server removes prefixes with no matching ordinary token after stop IDs and hard bans, and rejects an empty pool.

The mask applies before `top_k`, `top_p` and `min_p`. The sampler ranks only eligible tokens, computes cumulative probability over the retained list and measures `min_p` relative to the strongest eligible token. The final draw uses the surviving weights after temperature. [API log probabilities](configuration/sampling.md#generated-token-log-probabilities) still describe the original distribution.

- Supply 1–256 triggers. Each takes one nonempty `literal` (case-sensitive) or ECMAScript `pattern` of up to 4,096 UTF-16 code units. Optional regex `flags` use the installed Node runtime. Global search is implicit, sticky matching is unsupported and zero-length matches are ignored.
- A trigger's `beginnings` overrides the shared `creative_decoding.beginnings`. Either field accepts a preset name or a custom list of 1–4,096 nonblank strings of up to 256 UTF-16 code units. The worker draws uniformly from unused distinct entries. All triggers share the request's used set. When a trigger exhausts its pool, only that pool resets. A rollback does not refund a draw. Optional `seed` is an unsigned 32-bit integer independent of the model seed.
- Match new visible output, including markup. A match may start in the prefill but must finish in newly sampled text. Hidden reasoning and native tool payloads are excluded. Match unambiguous delimiters. The first complete match can fire before optional trailing whitespace arrives. Among matching triggers the earliest end wins, with ties in configuration order.
- Adamant checks replay bytes and reserves room for another draw. If the correction cannot fit, the original token stays. Replayed text counts toward the output limit and has no sampled probability.
- XML and prose corrections take priority and check the revised text. Forced replacements do not trigger further masks. Replay cannot trigger the same boundary twice. Choose markers for free text, avoiding constrained fields like IDs or numbers.

The worker bundles four presets in `data/recoding-prefixes.json`. With both `beginnings` fields omitted, it uses `verbs`. The preset names describe the source words. The mask constrains only the first two letters, so the model may still choose a different part of speech.

| Preset | Source words | Prefixes |
| --- | --- | ---: |
| `general` | Top 2,000 in each category below, combined into 5,394 distinct words | 164 |
| `verbs` | Top 1,000 verbs | 84 |
| `nouns` | Top 1,000 common nouns | 90 |
| `adjectives` | Top 1,000 adjectives | 97 |

The rankings use written and spoken [American National Corpus](https://anc.org/data/anc-second-release/frequency-data/) counts summed by lemma within each part of speech, with obvious tagging errors corrected and ties sorted alphabetically. Each preset keeps capitalized two-letter beginnings shared by at least four distinct words in its pool, in first-seen order. No runtime download is needed.

In ai_rpg, scope triggers to prompt labels. This example varies NPC concepts for regions and locations and uses verb beginnings for suggested actions.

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

## Checks and rollback

The worker checks XML first, then stable prose in plain, structured or
description mode. It handles split UTF-8 characters and waits for word
boundaries. Rules compare occurrences per million against the supplied limits.
Recent repetition checks use up to 20 base and 80 assistant segments. Hidden
reasoning and native tool arguments stay outside the prose checks.

Adamant sends the sampled token and top 20 alternatives over local pipes.
The worker can select a replacement, preserve a partial token's clean prefix,
or finish a schema at its exact boundary. The server withholds the trailing
word window, incomplete markup and revisable scalars. A rewrite across the
released boundary fails explicitly. A regex or XML scope that can reach far
back may require a larger window.

When the ai-rpg worker can identify a single XML root, it buffers visible
output until that root opens. If the model samples EOS first, the worker can
discard the draft once and resume from the required opening tag in the same
request. This needs a blank assistant prefill and at least two remaining
actions. Hidden reasoning is preserved. Native tool calls keep their existing
handling. The worker never chooses between alternative roots. Discarded tokens
still count toward the budget, and the application validates the new response.

In description mode the word window applies only to the open description.
After its closing tag passes validation, the server releases the field and
streams unrelated XML as it becomes safe. Named schemas without prose rules
use only the XML checks. Basic XML recovery can still require earlier tokens.

While buffering, Adamant sends an SSE comment (`: generation-guard-progress`)
when a guard step finishes after at least two seconds without released tokens
or another progress comment. ai-rpg refreshes its stream timeout on this
signal for negotiated requests. Ordinary keep-alives do not reset the timeout.

The GPU stores the prompt checkpoint and a rolling set every 16 tokens for a
160-token rewind window, with a total allocation cap of 1536 MiB. Longer rewinds
replay from the prompt checkpoint. Replay rebuilds token and penalty history
without publishing intermediate samples. Each branch costs one action.
Discarded sampled tokens count toward the budget. The output also stays within
the token cap. A length stop may leave incomplete XML, so validate the final
document in the application. See [precision](precision/index.md).
