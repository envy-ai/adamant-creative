# TinyBrain and tool continuations

[简体中文](../zh/configuration/sessions.md)

## Enabling sessions

Set these options in the JSON configuration's `server` object and restart Adamant.
The example enables a 64 MiB server-wide cache. The other two values are defaults.

```json
{
  "session-cache-mib": 64,
  "session-cache-count": 32,
  "session-idle-seconds": 600
}
```

The equivalent command-line flags take the same names with a leading `--`.
The byte budget defaults to zero, disabling the feature. The count and idle
timeout must be positive. Use a loaded, single-slot, non-speculative text
engine with the native generation guard capability. The guard worker is optional.
Anonymous sessions require a direct loopback client. With a configured API key,
clients sharing that key share one identity. Treat handles as secrets.

Check for `tinybrain_sessions: 1` in `GET /health` for the intended model.
Set `ai.adamant_sessions` in ai-rpg's YAML to `"on"` for deltas, `"shadow"` to
send full messages and measure possible savings, or `"off"` (default).
Keep the full conversation locally. Nested programs can use separate handles
and tools can supply their actual call and result messages.

## Chat Completions protocol

1. Add `"adamant_session":{"op":"begin"}` to a full `POST /v1/chat/completions`.
   Read `adamant_session` on the collected response or final SSE completion chunk.
   Save its `id`, `revision`, `input_count`, `messages_digest` and nullable
   `reply_digest` only after successful completion of the whole response.
2. For an unchanged input, send the suffix to `POST /v1/adamant/sessions/continue`.
   Include current model, tools, sampling, guards and prefix hints as usual.
   Hints and usage refer to the complete input. Example fields follow.

```json
{
  "adamant_session": {
    "op": "continue", "id": "<id>", "revision": 1,
    "base": "input_and_reply", "messages_digest": "<sha256>"
  },
  "messages": [{"role": "user", "content": "Review the concepts."}]
}
```

3. Use `input_and_reply` only when the accepted assistant message matches
   `reply_digest` exactly. The candidate contains just `role` and visible
   `content`. For tools, edits or extra fields, use `input` and include the
   accepted turn in the suffix. Begin again if earlier messages changed.
4. On HTTP 409 with `error.code` equal to `adamant_session_miss`, resend the
   full ordinary request once. This error precedes inference. Discard uncertain
   handles after interrupted streams or absent metadata. Never repeat tool
   effects to recover a handle. Release with `POST /v1/adamant/sessions/release`
   and `{"id":"<id>"}` at program exit. Repeated releases are safe.

Compute lowercase SHA-256 hex over compact UTF-8 JSON of the complete message
array or individual reply. Use JSON.stringify string escaping, sort object
keys recursively in UTF-16 order and preserve array order. Numeric message
fields must be safe integers. Use ordinary requests for images or unsupported values.

## Memory and latency

One writer can advance a revision. The budget covers serialized transcripts,
pending inputs and optional cached ordinary text segments and token IDs.
Token data yields first under pressure. Idle entries expire on registry access.
Model unload, replacement and server restart invalidate handles.

Adamant renders the full prompt and rechecks special-token boundaries for
shared prefix matching. The native engine checks actual token IDs for reuse.
Decode-only steering may require reading the previous answer again.
[Generation guards](../generation-guards.md) start fresh each turn.

Sessions reserve no GPU slots. To retain displaced state during nested prompts,
configure the independent [conversation cache](index.md#conversation-cache)
with a RAM budget, slot limit and free-memory floor. With parking disabled or
evicted, Adamant can reread the parent prompt. No disk cache is required.
