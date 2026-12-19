# TinyBrain continuation sessions — implementation plan

See [configuration and protocol](configuration/sessions.md) for usage.

## Implementation status

Adamant and ai-rpg support opt-in transcript deltas, scoped handles for TinyBrain
and tool loops, and exact token reuse within Python shared-prefix processing.
The engine still checks the full rendered prompt. Each program releases its
handle, including when the local transcript continues into another program.
The existing RAM conversation cache handles displacement independently.

A CPU-only development replay reconstructed the second region NPC checkpoint
from its prompt log using Unbound 1.4’s packed template and tokenizer. The
message array fell from 129,664 to 7,691 bytes. Across 21 trials median server
preparation including shared-prefix resolution went from 16.3 to 7.7 ms.
Rendered text, ordinary spans, all 30,451 tokens and the pin matched.
This excludes client overhead, other request fields, network and GPU work.
Live measurements of prefill, steering and nested parking remain open.
Defer native protocol changes until those measurements justify them.

## Goal and baseline

Make the usual sequence of TinyBrain checkpoints cheap. Keep the model ready for
the next step, send only new turns when possible, and let a nested prompt run
without destroying its parent's logical conversation. One stage still needs one
completion request because game code parses the answer and chooses the next task.
Avoid separate open, commit, park and resume round trips on the common path.

The native runner already reserves the ai-rpg prompt queue, freezes the system
and task prefix, and rerenders the remaining program after each accepted stage.
Adamant already matches live token IDs, prompt checkpoints and parked conversations.
In the region NPC trace, checkpoint 2 reused 28,192 of 29,965 input tokens.
The validation retry reused 45,610 of 51,673. These counts measure input reuse.
They do not establish how much time a new API will save.

Measure three costs separately before adding engine machinery.

1. Request construction, serialization, transfer and parsing.
2. Template rendering, tokenization and exact prefix matching.
3. Restoring state, reading uncached tokens and generating the first visible word.

Compare against normal requests with the existing shared prefix hint enabled.
Record guard buffering separately so it cannot be mistaken for prefill latency.

## Scope and invariants

- Start with one loaded text model, one serving slot, speculation off and
  streaming or collected Chat Completions. Keep existing guards optional.
  Leave simultaneous guarded slots, speculative decoding, image sessions and
  durable session storage for separate work.
- ai-rpg owns the accepted conversation, game state, tool receipts and retries.
  A session is an expendable optimization. Keep the full transcript locally.
  Preserve queue ownership, nested permissions and the manual restart journal.
- Each request supplies its current sampling settings, tools, guard definitions,
  history and output budget. Never inherit mutable checker state, tried branches,
  penalties or random draws from another request. Never cache rejected guard text
  as the accepted answer.
- A session handle identifies a transcript revision. GPU residency is independent.
  A session holds no slot, lock or rollback ring while the caller is idle.
  Do not reserve VRAM per logical session or copy the full KV after every step.
- Preserve normal rendering, tokenizer boundaries, control-vector policy,
  context checks, cancellation, usage reporting and final application validation.
  No automatic context trimming or summarization.

## Proposed wire contract

Advertise `tinybrain_sessions: 1` on health for compatible loaded models.
Begin with an opt-in `adamant_session` field on the existing chat endpoint.
Older servers and unsupported routes receive ordinary full requests. Send
deltas only after negotiation and only to a dedicated endpoint such as
`POST /v1/adamant/sessions/continue`. Require valid session metadata there.
This prevents a stripped extension or a stale capability from turning a suffix
into an unintended standalone prompt. Both routes share the chat handler.

1. **Begin.** Send full messages and `{"op":"begin"}`. On normal completion
   return an opaque, unpredictable ID and revision with the final SSE event or
   collected response. Include the exact request message count and a digest of
   the proposed assistant message. ai-rpg saves these only after successful
   stream termination. No separate create request.
2. **Continue.** Send the prior ID and revision plus a suffix of messages.
   The server stores the prior input and proposed assistant turn separately.
   Explicitly select the prior input alone or the input plus that turn as the
   base. ai-rpg compares its final outbound messages against that base after all
   hooks and provider transformations. Use the proposed turn only on exact
   structured equality. Otherwise send the authoritative assistant turn in the
   suffix, or start again with full messages if the earlier input changed.
3. **Validate.** Include a digest of the intended complete message sequence.
   Specify one deterministic cross-language encoding and test Unicode, empty
   fields, tools and object ordering. Reconstruct before normal request validation,
   check the digest and enforce limits on the expanded request. Prefix hints
   and usage counts refer to the expanded prompt. No suffix-only inference on
   a missing or mismatched base.
4. **Advance.** Allow only one writer per revision. Stage changes privately.
   Atomically publish the next revision on successful completion. A cancelled,
   interrupted or failed request cannot advance a usable client cursor. If the
   final event is lost, discard the uncertain cursor and rebuild from local state.
   Never rerun a game tool to recover a session.
5. **Release.** End the handle when the program finishes, fails or is abandoned.
   Use a best-effort idempotent release outside the critical path plus server
   expiry. Keep cross-program continuation opt-in and tied to the existing
   explicit continuation state.

Example after a successful checkpoint, omitting ordinary request fields.

```json
{
  "adamant_session": {
    "op": "continue", "id": "<opaque>", "revision": 1,
    "base": "input_and_reply", "messages_digest": "<digest>"
  },
  "messages": [{"role": "user", "content": "Review the proposed concepts."}]
}
```

Bind records to the authenticated caller, model, endpoint and server generation.
For unauthenticated local use treat handles as bearer secrets. Restrict anonymous
access to trusted deployments. Never log handles or message bodies in metrics.
Bound idle lifetime, session count, transcript bytes and parked RAM independently.
Invalidate on model unload, incompatible template/tokenizer changes or restart.
Return a typed stale/missing/conflict error before opening SSE or decoding. Permit
one full resend for a confirmed pre-dispatch cache miss. For ambiguous outcomes
use existing transport recovery rules. Never silently retry a partial stream.

## Engine and cache strategy

**First milestone — exact reconstruction.** Rebuild the complete request in
Python and use the existing renderer, tokenizer and engine protocol. This isolates
wire savings and provides the correctness reference. A registry hit alone must
never authorize reuse of GPU state.

**Second milestone — verified suffix processing.** Instrument the actual reused
position. Cache rendered text, special-token spans and token IDs. Initially
rerender in full and compare the exact prefix including spans. Retokenize from
a proven safe boundary before the join. If no boundary is proven, tokenize the
full prompt. Skip rendering earlier turns only for templates with a tested
append contract. Changed system text, tool schemas, reasoning settings, chat
delimiters, normalized XML or assistant-prefill formatting can change prior IDs.

Extend the native protocol only if profiling justifies it. A continuation command
must verify the model generation, session revision, actual consumed prefix and
compatible state before taking a suffix. Under the engine lock, feed the missing
tail exactly once. The final sampled head may never have been consumed. Handle
EOS, exact XML clipping, forced replacements and length stops separately. Never
infer the consumed length from visible output or usage. Preserve the existing
last-prompt-token rule and shared prefix pin.

**Important constraint.** When decode-only steering is active, Qwen's finish
path restores a clean checkpoint near the prompt end. Reusing the steered reply
as ordinary prompt state would change the next stage. Reuse the clean prefix and
read the accepted answer under normal prompt settings. Measure that cost with
steering on and off. Any change to steering semantics needs a separate decision
and quality validation.

## Interruptions and retries

| Situation | Handling |
|---|---|
| Normal next checkpoint | Append the new user segment to the accepted transcript. Reuse matching live state. |
| Nested prompt | Keep the parent cursor in the runner's nested scope. Give the child an independent cursor or ordinary request. Park only when the child would displace useful state. Restore lazily on parent continuation. |
| Nested child fails or is cancelled | Unwind scope in a finally block. Preserve the parent's accepted transcript. Do not hold the engine lock while awaiting child work. |
| Unrelated request | Use the existing scheduler and normal cache eviction. No permanent slot reservation. |
| Tool turn | Retain exact call IDs, arguments and results. Send the actual accepted messages. Rebuild if cleanup changed an earlier turn. |
| Validation failure | Retry only the affected stage with the runner's chosen rejected answer and feedback. After cleanup, rebase on the cleaned transcript. |
| Manual restart | Invalidate the interrupted cursor. Let the existing effect journal restore the program and start from its original input. |
| Eviction or model switch | Resume from compatible live, parked or pinned state if available. Otherwise reconstruct from the full transcript. |
| Base-context refresh | Treat the rewritten first task as a new base. Keep authoritative receipts in order. |

Use the existing RAM conversation cache within its configured capacity and
free-memory floor. When parking is disabled or too expensive, allow displacement
and ordinary prefix reconstruction. Do not silently enable disk storage.
Measure parent save and restore time against rereading the parent before
introducing a separate parking policy.

## Implementation order and ownership

1. **Baseline and fixtures.** Capture sanitized request sequences for region NPC
   generation, player-action drafts, nested work and parser retries. Record
   prompt bytes, token counts, cache source, per-phase times and first output.
2. **Adamant server.** Add capability checks, a bounded session registry,
   revision validation and response metadata around `serve/handler.py`,
   `serve/api/openai.py` and `serve/service.py`. Test with a mock engine first.
3. **ai-rpg.** Add an off-by-default per-route setting. Keep the cursor on the
   runner's execution scope in `TinyBrainPromptRunner.js`. Compare the actual
   prepared transcript in `LLMClient.js` and preserve full request logging for
   replay. Start with shadow comparisons that still send full messages.
4. **Enable deltas in tests.** Verify reconstruction, nested scopes, cleanup,
   cancellation and fallback under the existing scheduler. Reuse ordinary
   cache behavior before adding explicit engine commands.
5. **Optimize measured costs.** Add safe token suffix reuse and, if warranted,
   native continuation in `serve/engine/process.py` and `src/program/serve/`.
   Keep model-specific clean-state handling in the Qwen backend. Validate
   parking with and without RAM cache. Reprofile after each change.
6. **Roll out.** Enable one prompt family in a test profile, then expand after
   parity and performance checks. Publish English and Simplified Chinese
   Adamant usage docs and update ai-rpg configuration and runner docs.
   Disabling the feature restores ordinary full requests immediately.

## Acceptance checks

- Compare reconstructed messages, rendered bytes, special spans and token IDs
  against a full-request oracle at every stage. Cover hidden reasoning, tool
  results, split Unicode, template changes and guarded XML completion.
- Check fixed-placement greedy output and scores against normal full requests,
  including decode-only steering. Compare functional guard decisions separately.
  Run the project's BF16 quality gate for arithmetic or precision changes.
- Exercise parent → child → grandchild → parent, child cancellation, zero RAM
  cache, eviction, stale and duplicate revisions, wrong caller, model restart,
  disconnect before final metadata, parser cleanup and manual restart.
- Assert no duplicate tool effects, no leaked cursor or checkpoint allocation,
  no partial transcript accepted, and no change to unguarded clients.
- Measure warm and cold stage latency, p50/p95 time to first visible output,
  total program time, bytes transferred, tokens reread, cache misses, peak
  VRAM/RAM and nested recovery cost. Record GPU power limit for each GPU run.
  Require a repeatable improvement on representative uninterrupted programs
  before enabling by default. If gains are negligible, keep the existing path.
