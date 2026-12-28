# Running the server

[简体中文](zh/running.md)

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/basalt --help`. Several models: [models and the router](configuration/models.md).

## Start-up

The page is up at once and the model loads behind it. The header reads `Loading` with the percent over a progress bar while weights load; choosing a model in the picker loads it. `/health` and `/metrics`
show the load. A failed start-up load ends the server. Requests wait during a load and get a 503 if it fails. The engine finds its install root from the executable's own location, so `data/` must sit beside `bin/` (or pass `--expert-profile`).

## Background inference

On a loaded server with `background_priority: 1` in `/health`, an idle task can send the following body to
`POST /v1/chat/completions`. Replace the model name with the server's alias.

```json
{"model":"basalt","priority":"background","stream":true,"max_tokens":256,"seed":428,"messages":[{"role":"user","content":"Summarize the last scene."}]}
```

Omit `priority` or use `"foreground"` for player actions. Use independent HTTP connections and keep reading the background stream.
The same request resumes automatically after queued foreground requests finish. Allow for long pauses and SSE keep-alives.
Closing the stream cancels the task. A second background task waits. Nonstreaming requests use the same scheduling.

When `/health` reports `background_hold: 1`, a client can send `POST /v1/adamant/background/hold` with body `{}`
for the currently shown model. Use a separate HTTP connection and keep the response open until the entire player
turn ends. The HTTP 200 SSE headers confirm the hold is registered, and the server sends keep-alive comments.
New background requests wait and a running background request parks at its next safe boundary. Foreground requests
proceed normally, and a parked request stays parked between them. Each open hold counts independently, and closing
its response releases only that hold. Background work resumes when all holds and foreground requests have ended.
The hold never takes an engine turn. Closing a background generation stream still cancels that generation during a hold.

Use one GPU and one Flash-Next session, without batch slots or a peer. Background tasks accept text.
Keep `strata_prefix` on foreground requests. Their pinned checkpoints and prompt cache remain separate.
Background work can still change the shared expert placement. Unsupported priorities, engines, image prompts and pin
requests for background work return HTTP 400 before streaming.

With `--prompt-cache` enabled, the next background request can reuse the last completed background prompt from RAM.
An identical prompt skips all but its final token. A changed suffix can reuse the deepest checkpoint with matching
token IDs and steering mode. The engine keeps up to eight checkpoints at completed prefill boundaries.
Larger chunks leave fewer checkpoints. A single chunk has no intermediate checkpoint for a changed suffix.
Cancellation or a miss can discard the old entry. Partial work never becomes reusable. Set `--prompt-cache 0` to
disable prompt caching for both priorities.

Background prefill uses the foreground chunk planner. A player request can wait for the current chunk or paired
group to finish, which can take several seconds. During decode the engine checks for foreground work at each
committed window. Switching finishes pending transfers and copies live state between the single GPU context and RAM.
The scene, suspended request including guard rollback, and reusable prefix share a 12 GiB ceiling during a switch.
The prefix may use up to 4 GiB of that, including up to 1 GiB of checkpoints. The ordinary conversation cache has
its own slot and byte limits. With `--conversation-cache-mib 12288 --conversation-cache-slots 3` the two budgets
can total 24 GiB, in addition to live checkpoints and other process memory. They allocate on demand.
Available VRAM and the RAM reserve can reduce capacity. The engine sheds the optional background cache before
dropping suspended work under continuing RAM pressure.
A dropped task or failed admission ends the background request with an error. Discard any partial reply.
A failed device transfer stops the engine. There is no resume after a process restart.

See [the validation procedure](precision/qwen38-flash-next.md#background-inference) for the timing and parity checks.

### Background stream progress

When `GET /health` reports `background_progress: 1`, opt in on each streaming background chat request.
Setting `include_progress` to true on a foreground or nonstreaming chat returns HTTP 400.

```json
{"model":"basalt","priority":"background","stream":true,"stream_options":{"include_progress":true},"messages":[{"role":"user","content":"Summarize the last scene."}]}
```

Read ordinary SSE `data:` chunks on this connection. Progress chunks share the completion `id` and have
an empty `choices[0].delta`, a null `finish_reason` and this extra top-level field.

```json
{"adamant_progress":{"state":"paused","phase":"prefill","prompt_tokens":56227,"completed_tokens":32768,"cached_tokens":16384,"fresh_tokens":16384}}
```

- `prompt_tokens` counts the original rendered input, including template tokens. Later internal continuations keep that total.
- `cached_tokens` counts the exact prefix the engine restored. It stays fixed. `fresh_tokens` counts newly processed input.
- `completed_tokens` is their sum. Divide by `prompt_tokens` for the fill fraction. Generated text never increases it.
- `state: prefill` reports the initial cache hit (zero on a miss) and completed chunks. The first decode window
  processes the last prompt token. `state: decode` reports full input on the first sampled row or successful completion.
- `state: paused` means the engine parked this request. `state: resumed` means the server sent the command to
  continue. Both preserve the counts and `phase` (`prefill` or `decode`). A restore error can still follow.

Ignore keep-alive comments. Only the ordinary final chunk carries usage. Handle errors and `[DONE]` as usual.
The stream can end while paused. Omitting the option leaves the stream unchanged.

## Live output token counts

For either priority on `POST /v1/chat/completions`, set `stream: true` and
`stream_options.adamant_token_counts: true`. Output chunks then include `adamant_completion_tokens`,
the cumulative completion count when the server emitted the delta. Several deltas can share a count and
one delta can represent multiple tokens. Use differences between samples to measure recent output speed.
The final `usage.completion_tokens` includes any terminal token. Counts are independent of input progress.

## Text decisions

Send `POST /v1/systemone` with a model from `GET /v1/models`, a text or JSON `state`, and named questions.
Flash-Next serves this API in solo mode and alongside generation in regular batch slots. A question that needs
model scoring uses one slot for its prompt and score. Pipelined verifier and batch-group modes do not support scoring.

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

The response groups `answers` by question name. `noul` returns the probability of yes. `choice` returns the
highest-probability option, the distribution and confidence. `score` returns the expected zero-based level, its
distribution, confidence and the rubric legend. These probabilities come from the allowed answer tokens and are
uncalibrated. The API accepts up to 16 questions, 1 to 52 choices per choice question, and 2 to 52 levels per
score question. Labels are case-sensitive (`A–Z`, then `a–z`). A choice with one option returns it with
probability and confidence of 1 without model inference.
`usage.input_tokens` sums the evaluated prompt lengths. `usage.output_tokens` is zero.

Send the same request to `POST /v1/systemone/sequence` for choice lists of up to 512 options. Questions with
up to 52 options use the same single-token scorer as `/v1/systemone`. For larger lists, the server scores each
`choice` key as a complete JSON string, sums conditional token log probabilities including the closing quote,
and normalizes across choices. Each shared token prefix is evaluated once. Longer names can take more model
steps and have lower joint probabilities. Each request can score up to 512 sequence prefixes across its
questions. The response and usage fields have the same format.

## Concurrent requests: `--parallel N`

`--parallel N` (1 to 8) serves N requests at once in batch slots. Further requests wait in arrival order. `--max-context` is shared:
each slot holds `max-context / N` tokens (`--parallel 4 --max-context 262144` gives four slots of 65,536). A request longer than its slot
is refused with a 400 that names the length. `--slot-full-context` gives every slot the whole `--max-context`, at N times the KV cache.

Each slot keeps two checkpoints (end of the system prompt, last turn), so requests that share a long system prompt read it once.

Two slots can also run [tandem pattern editing](tandem.md) on a single answer when enabled explicitly.

### Prompts beside decoding slots

A prompt of up to 16,384 tokens is read at once, and the slots wait a few seconds. A longer one is read beside them, on its own thread,
while the slots keep decoding. A short request that arrives meanwhile goes first at the end of the current chunk.

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`.
While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s.
Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
- `acc`: drafts accepted over drafts offered. `dl`: tokens per window. Both are absent when the request did not draft.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.
- `hit`: expert cache hit rate. `pcie`: share of routed experts read over PCIe.

The engine's own `basalt ...` lines go to `~/.cache/basalt/<id>/engine.log`, one folder per model file (`<id>` is 16 hex digits
taken from the file); `[server] engine log: PATH` names it when the engine fails to start. The folder also holds the conversation
cache. Nothing is unpacked from the model file: the server reads the tokenizer from its sections, and the engine and `basalt-vision`
read the vision projector inside it.

## The stats page

The server's address serves a page, updated every second from `/metrics`, `/slots` and `/api/logs`: GPU load, power, VRAM and temperature,
RAM and disk, decode and prefill rates with 60 s charts, slots, the newest requests, and the console lines.

## Pinning a shared prompt prefix

For text requests to `/v1/chat/completions`, use `strata_prefix` to mark the end of the shared prefix.
For example, send `"strata_prefix": {"messages": 1}` to pin the first message. Use
`{"message": 0, "chars": 1200}` to pin through the first 1,200 characters of message 0, or
`{"tokens": 12345}` to give the boundary in tokens of the formatted prompt.

The engine checkpoints at the boundary and keeps one pin within the existing checkpoint limit.
A successful new pin replaces the previous one.
Reuse requires an exact token prefix. When a request resumes from its pin, the engine skips parking
the outgoing question's suffix. A matching checkpoint can also be reused by subsequent requests
that omit `strata_prefix`.

Pinning requires serial serving and `--prompt-cache` of at least 3. Invalid fields receive HTTP 400.
Valid hints that give no usable boundary or are outside the supported mode are logged and ignored.
An earlier boundary needs an existing checkpoint if the prompt resumes beyond it. A pin can follow
its conversation into the configured RAM parking cache and is kept there during ordinary eviction.
Pin protection applies to in-memory conversations in the running engine.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens are written to `conversations` in the model's cache folder when they leave
RAM, a session, or at exit. Only the system prompt's and the last three turns' states are stored. Files are bound to the model and settings
they were made with, and checked by hash; a bad file is deleted. The folder is capped by the budget (least recently used first), and a
write always leaves 4 GiB of the volume free. After a restart, a prompt that starts with a stored conversation reads it back.

## Lending VRAM

For a single-GPU Flash-Next server, `--vram-elastic` allows `POST /v1/vram` to resize the expert cache between
requests. Send a JSON body such as `{"reserve_mib": 12288}` to target 12 GiB free, or `{"reserve_mib": null}`
to restore the startup reserve. The response gives the actual free memory in `vram_free_mib`.

Use `--vram-elastic-ssd` to enable resizing with file-backed eviction. It works with the file-mapped expert
source, including the compact RAM tier used by `--resident-experts`. Existing RAM copies stay available. Experts
in released slots that have no RAM copy are read from the model file as needed, including when the cache grows
back. Kept slots that are loaned to prefill still get the RAM copies that the prompt path needs.
Cold file reads can add latency while VRAM is lent out and during regrowth. The OS can cache the file pages.

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees its VRAM (the driver moves the GPU state to host memory). The process and its
RAM copy of the experts stay. The next request wakes it in seconds. Linux only. The server stays awake when the GPU state would not fit in
free RAM with 8 GiB to spare. `--idle-unload` ends the process instead.

## Memory floors

Basalt refuses settings that would leave the machine without memory, and never shrinks what you asked for:

- `--vram-reserve-mib` below 256 is refused on Windows and WSL2 (128 on Linux): less free VRAM makes the driver page GPU memory.
- `--ram-reserve-mib` (default 2048) is the RAM left free for the rest of the system. The engine allocates its host buffers
  first, or holds their RAM when it page-locks them later; the expert tiers then take the free RAM less the reserve and less
  the driver's tracking of the pages they pin (`RAM floor ...` in the start log). When some experts stay in the file, the
  tiers also leave the OS file cache they are read through a floor: one prompt chunk's file reads and two layers' share of
  those experts, at least 4 GiB. Programs left idle beside a small reserve may be swapped out.
- While serving, the RAM guard holds the reserve: below it, it parks conversations to disk or drops them. A request waits up to 30 s
  for RAM to return. A running request stops with an error only when RAM is critical (under 1 GiB free, or below the reserve under
  memory pressure). `--ram-reserve-mib 0` turns the guard off.
- Experts on the SSD give one warning, the same for every model: `N experts on SSD (X GiB) · free X GiB RAM`. The console
  repeats it and the stats page turns its Experts block amber.
- The disk tier keeps its floor a GiB above the reserve.
- `--resident-budget-gib` that would leave less than the floor is refused with the largest safe value.

## Vision: `--vision`

`--vision off | dynamic | cpu | <GPU number>` (config: `"vision"` in `server`). The encoder is Basalt's own, and all modes give bitwise
identical embeddings. All of them read the projector in place from the model file's `vision/mmproj` section. The text can still
differ between modes: the sidecar's VRAM cost shrinks the expert cache, and which experts run on the GPU or the CPU shifts the
last bits of the logits, so a greedy answer can fork after some tokens (`dynamic` does the same with a different cache size).

| Mode | Encoder runs | VRAM cost |
| --- | --- | --- |
| `off` | none | none |
| GPU number | sidecar `bin/basalt-vision` on that card | about 2.2 GiB of its expert cache |
| `dynamic` | inside the engine, on the main GPU | none at rest (0.85 GiB pinned RAM) |
| `cpu` | sidecar on the CPU | none |

`dynamic` borrows the cache's last slots per image and refills them afterwards (about 70 ms), so the cache is identical after. Which
images a request may name: [image sources](configuration/image-sources.md). An image may not sit in a system prompt.
