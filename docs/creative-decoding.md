# Creative decoding, cliché control and ai_rpg integration in Adamant

[简体中文](zh/creative-decoding.md) · [Live generation guards](generation-guards.md) · [Novelty search](novelty-search.md)

**Implementation status.** [Triggered word beginnings](generation-guards.md#triggered-word-beginnings) and [slop reports with optional Confidence Breaker logging](slop-benchmark.md) are available. Soft suppression and noun priming remain proposals.

A game can repeat the same character idea across worlds while using fresh wording every time. It can also express ten different ideas with the same stock phrase. Measure and address these problems separately.

| Goal | Mechanism | Trigger | Effect on output |
| --- | --- | --- | --- |
| Find recurring expressions for human review | Confidence Breaker logging | A sustained run of selected tokens in a confidence band | None |
| Identify stock language by model | [Adamant slop logs](slop-benchmark.md) | Word, regex and n-gram matches, including allowed occurrences | None |
| Make a familiar expression rare while keeping it possible | Soft phrase rule | A full match in revisable prose | One probability-limited retry |
| Explore different ideas across generations | Recoding-Decoding (RD) | A designated brainstorming stage or field | One-token prefix mask |

**Recommended first trials.** Collect passive confidence data on descriptions. Test prefix masking on the initial region NPC concept list, with review and expansion unchanged. Introduce soft rules for a small set of manually approved phrases once the sampler can enforce a probability ceiling. Run each experiment separately before combining them.

## Integration and ownership

The [existing guard](generation-guards.md) uses one inference request. Adamant sends sampled token records to a local ai_rpg worker. The worker checks XML first and extracts stable prose in plain, structured or description mode. It may replace an unreleased suffix. The client validates the result. The default 100-word holdback and the engine's 160-token rolling checkpoint window serve different purposes. Longer rewinds can replay from the prompt checkpoint, but released text is immutable.

| Component | Proposed responsibility |
| --- | --- |
| ai_rpg prompt profiles, YAML and `LLMClient.js` | Choose features per stage, resolve lists, add priming cues, negotiate capabilities and display returned log locations |
| Adamant server | Optionally collect matches, confidence candidates and replacement outcomes, write local logs and summaries, return file locations |
| `GenerationGuardRules.js`, `LiveDeslop.js`, `GenerationGuardWorker.js` in ai_rpg | Identify eligible text, stable matches, exact token spans and XML insertion points. Track branch state |
| [HTTP handler](../serve/handler.py) and [guard transport](../serve/engine/guards.py) | Validate limits, carry request-local actions and metadata, preserve SSE and collected response behavior |
| [Native guard loop](../src/models/qwen4exp/serve/qfn_decode.cpp) and [sampler](../src/kernels/cuda/sampler.cu) | Restore the prefix, enforce legal choices, apply caps at the draw, advance forced prefixes and report scores |

The [standalone long-story benchmark](slop-benchmark.md) uses top-level `slop_log` for passive measurement without ai_rpg.

Keep the existing single-slot, non-speculative guard restrictions for the first implementation. Advertise each extension separately. The existing `generation_guards: 1` capability alone cannot establish support. Reject an unsupported requested feature before generation. Omitted features should leave the current protocol, allocations and random draws unchanged.

### Request format

[Triggered word beginnings](generation-guards.md#triggered-word-beginnings) includes JSON and ai_rpg YAML examples. Set `beginnings` for the request or a single trigger to `general`, `verbs` (the default), `nouns`, `adjectives` or a custom list. Configure [Adamant logging](slop-benchmark.md) independently.

Each [TinyBrain checkpoint](configuration/sessions.md) selects its configuration by prompt label. When stages share a label, choose a specific marker such as `<concept>` to leave review and expansion alone. Resuming a session does not inherit the previous request’s triggers.

## 1. Confidence Breaker as a passive detector

The [ExLlamaV2 proposal](https://github.com/turboderp-org/exllamav2/pull/657) associates familiar continuations with a run of moderately high scores. The original sampler tries to change the choice preceding that run. Our detector would retain that preceding token for context and leave generation untouched.

### Scores and state

Look at the **sampled token**, even when it was not the most probable choice. For each eligible position, let `z` be its raw output logit and `p = exp(logprob)` its full-vocabulary model probability. Select the score for each threshold independently.

```text
if upper_score > upper:    pause an active run
else if lower_score >= lower: count one hit
else:                      close and reset the run
```

The [reference code](https://github.com/turboderp-org/exllamav2/pull/657/files) interprets a threshold at or below 1 as a probability and a larger one as a logit. The proposed fields name units explicitly. The original example uses eight hits, a lower logit of 18 and an upper probability of 0.999 for Gemma 2 9B. These numbers are a comparison point only.

- A pause keeps the run alive without contributing a hit. With a three-hit threshold, `hit, pause, hit, hit` qualifies. A low score between those hits resets the count. A pause before the first hit starts nothing.
- Mark the run once at the threshold. Extend it until reset, end of field, end of response or the configured span limit. Keep intervening paused text, trim trailing pauses and avoid emitting every overlapping window. Limit the span even when nearly certain tokens keep arriving.
- Reset at independent prose fields, hidden reasoning, markup, tool payloads, unscored or forced text and discontinuities. Buffer split UTF-8 bytes before displaying snippets. Never infer a score for a synthetic replacement.
- Use a request-local record of offsets and score provenance. On rollback discard abandoned spans and restore detector state at the retained prefix. Persist only candidates from the accepted response, once per logical completion. A retry or resumed stream must not inflate frequency.

Adamant's [log probabilities](configuration/sampling.md) are computed before penalties, bias, filtering and temperature. They already support a probability-only experiment on scored requests. A log probability alone cannot recover an absolute logit because normalization removes an additive constant. The mixed version needs one more scalar for the chosen token from the [head scoring path](../src/models/qwen4exp/decode/verify/sampling.cpp). Label this as raw model confidence. The reference implementation computes scores from its own sampler buffer, so equivalent thresholds need empirical checking.

### Review workflow

Illustrative record with synthetic token IDs and scores for a four-hit trial. Keep sample arrays aligned. Store the exact matched byte range, preceding token and adjacent context separately in a real record.

```json
{
  "candidate": "a silent testament to",
  "context": "The empty stalls stood … the cost of the blockade.",
  "prompt_family": "location_description",
  "model": "unbound-1.4",
  "run_id": "run_42",
  "hits": 4,
  "paused": 1,
  "threshold_profile": "trial_4",
  "token_ids": [11, 22, 33, 44, 55],
  "raw_logits": [18.4, 20.1, 26.0, 19.7, 18.1],
  "probabilities": [0.35, 0.74, 0.9996, 0.62, 0.41]
}
```

1. Use bounded local logs with an explicit retention policy. Default to the candidate and minimal metadata. Make surrounding game text opt-in. Exclude hidden reasoning, whole prompts and unrelated save contents.
2. Group by model build, quantization, control vector, threshold profile and prompt family. Normalize whitespace and case for grouping while retaining the exact spelling for inspection. Merge overlapping variants for presentation only.
3. Rank by distinct generations and worlds, then occurrences per million eligible words. Show representative contexts, including counterexamples. Repeated names, idioms, fixed setting terminology and required wording often score highly.
4. A reviewer can dismiss a candidate, keep observing it, or author a soft or hard YAML rule. Never modify rules automatically. Evaluate approved rules on different prompts from those used for discovery.

Calibrate by measuring score distributions on actual Unbound prose. Compare several run lengths and lower thresholds at a fixed daily review budget. Track the fraction of reviewed candidates worth keeping and recall against a held-out set of known clichés. Existing hard filters hide rejected text, so use a separate offline corpus for recall. Verify identical sampled IDs, finish reasons and random state with logging enabled and disabled on otherwise identical requests.

### N-gram replacement attribution

[Optional Adamant logging](slop-benchmark.md) covers both naturally occurring n-grams and actual replacements. Enabling logging leaves generation unchanged. Replacements require active repetition filtering.

**Attribution.** In ai_rpg's `LiveDeslop.js`, a correction has a winning `matchType` and `matchLabel`. Count only a winner of type `ngram`. Use its normalized label as the phrase key and the number of normalized words as N. These are words after ai_rpg normalization, which can differ from the surface text and from tokenizer IDs. The `slopNgrams` list includes other candidates, and the diagnostic summary deduplicates it. Counting either list would misattribute some rewrites and lose repeated occurrences.

Preserve the source when `GenerationGuardRules.js` combines matches. Distinguish the base history index (minimum three words), supplemental assistant history (minimum six), and configured PPM entries. A phrase found by several sources gets multiple source labels and one count. Keep automatically discovered phrases separate from already configured rules in the review view.

**Counting contract.**

1. Capture the normalized label, optional original phrase, field, matched span and rule sources before rewind. Assign an occurrence ID scoped to the logical completion and retained branch. A rewind may start before the offending words, so the rejected token alone cannot identify the phrase.
2. Track candidate corrections as pending. In server mode the worker's `replace` acknowledgement checks bytes. [The transport](../serve/engine/guards.py) may combine several corrections before the engine receives a branch. Count a replacement only when the changed branch survives into accepted output and the original occurrence is gone. Keep a pending record through partial-token prefix repair until the new continuation resolves the match.
3. Count once per resolved occurrence. Merge repeated attempts at the same occurrence. Drop superseded branches, cancelled completions, skipped matches, failed alternatives and unchanged retries from the replacement total. Track attempts separately for diagnosing loops. Count a second independent occurrence of the same phrase again.
4. Adamant persists one idempotent summary per completed response, including zero-replacement runs. In `verify` count server actions once. Client-only corrections are outside Adamant’s view. Return log locations in response metadata only.

**Review report.** Aggregate across runs by normalized phrase, model and prompt family. Show replacement count, distinct completions affected, independent worlds, source labels and replacements per 10,000 accepted eligible prose words. Sum counts and words before dividing. A zero denominator has no rate. The rate measures intervention frequency under the active guard settings. It cannot estimate how often an unfiltered model would use the phrase.

| Illustrative phrase | N | Replacements | Completions affected | Worlds | Per 10,000 words |
| --- | ---: | ---: | ---: | ---: | ---: |
| a silent testament to | 4 | 12 | 9 | 6 | 6.0 |
| the brass guild | 3 | 15 | 13 | 1 | 7.5 |

Both examples use 20,000 eligible words. The first phrase merits review across games. The second could be a recurring faction name. Let reviewers sort by raw count or breadth and compare against Confidence Breaker candidates without requiring both signals. Use the same privacy limits and manual approval process as above.

**Acceptance test.** A draft has two independent occurrences of one phrase, one of which takes three attempts to change. Expect two replacements, one affected completion and one world. Add an overlapping regex winner, a replayed summary and a cancelled branch. None should increase those totals. Check identical counts for streamed and collected responses and unchanged output with logging disabled or enabled.

## 2. Soft phrase suppression

A hard parts-per-million (PPM) rule checks frequency against history and the draft. A soft rule makes a single local intervention when a phrase occurs. Its ceiling is a conditional token probability on retry. It gives no guaranteed long-run PPM rate.

### From a full match to a retry

1. Detect a **complete** phrase with stable boundaries, including an end-of-response boundary. Keep the first word and any partial token unrestricted during the initial generation. A prefix of a longer word is insufficient.
2. Map the matched text back to the original sampled token IDs and byte ranges. Include leading whitespace belonging to the first token. Retain all clean bytes outside the match. Never assume one word equals one token.
3. Within the unreleased window, rewind to just before the first affected choice. Restore model state, grammar, penalty history, worker state and visible offsets. Save the original token sequence as a request-local retry constraint. Use a fresh draw for the retry.
4. While the regenerated IDs match the saved prefix, cap the probability of **only the next original ID**. Clear the constraint immediately on divergence. Ordinary sampling continues for every subsequent position.
5. If the complete phrase survives, accept it once. Key the exemption by rule, retained branch and occurrence span. Expire it on an earlier rewind or after the occurrence leaves the revisable window. A later occurrence gets its own retry.

For example, suppose each row below is a single token. The numbers are illustrative probabilities after normal sampling filters.

| Original continuation | Probability on retry before cap | With ceiling 0.1 |
| --- | ---: | ---: |
| ` a` | 0.32 | 0.10 |
| ` silent` | 0.46 | 0.10 |
| ` testament` | 0.92 | 0.10 |
| ` to` | 0.98 | 0.10 |

If ` a` survives and the next draw is ` battered`, the retry ends there. If ` a silent` survives, ` figure` is still available. With four effective caps the probability of reproducing that exact ID sequence on retry is at most `0.1^4 = 0.0001`, or 0.01%. This bound is conditional on reaching the retry, having alternatives at each step and using that tokenization. A uniform cap can almost eliminate long phrases. It can also suppress useful common openings.

### Sampling math and limits

Apply the cap **after** penalties, top-k, top-p, min-p, temperature and all required masks, immediately before drawing from the normalized distribution. Let `c` be the ceiling.

```text
p = probability of the next matched token t among legal survivors
q(t) = min(p, c)
q(i) = p(i) * (1 - q(t)) / (1 - p)    for i != t and p < 1
```

Leave the distribution unchanged when `p <= c`. Preserve relative odds among the other survivors. For probabilities `[0.60, 0.30, 0.10]` and a cap of 0.10 on the first, the result is `[0.10, 0.675, 0.225]`. Compute the alternative mass directly from surviving weights when subtraction would lose precision. A cap must never promote a rare token, reopen an illegal choice or turn an eligible phrase token into a hard ban.

| Policy | At 0.60 | At 0.02 | Use |
| --- | ---: | ---: | --- |
| Ceiling 0.10 | 0.10 | 0.02 | First trial |
| Multiply probability by 0.10, redistribute the rest | 0.06 | 0.002 | Test only if rare tokens still dominate retries |
| Position-dependent ceilings | Varies | Varies | Try `[0.5, 0.25, 0.1, 0.05]` for common openings, repeating the last cap for longer sequences |

The returned top 20 records cannot reconstruct the final sampling distribution. Today's `GCHANGE` supplies replacement IDs. The new action must allow a rewind with **no forced replacement** and carry the expected ID sequence and cap. Recompute the first affected distribution at the restored prefix. Replaying an old choice would defeat the cap. Keep model scores separate from retry probabilities in diagnostics.

### Edge cases and priorities

- **No choice.** Reject greedy soft-mode requests. If a legal sampled step has a single survivor, retain it and record an unenforceable cap. Never relax XML, grammar or a hard rule to meet a soft target.
- **Token boundaries.** Start with complete, token-aligned literals and whole words. If a token straddles unrelated text, a masked opening or immutable prefill, skip and count the case unless clean bytes can be preserved exactly. Treat leading space as part of the token when safe. Never block a token solely because it begins a phrase.
- **Equivalent text.** Token IDs constrain one path. If another tokenization reproduces the same literal at the same offset, consume the occurrence exemption. Track the original text independently until resolved. Defer regex support until variants, zero-length matches and matches spanning markup have explicit tests. A future regex rule should target the concrete matched text.
- **Overlaps.** XML and hard prose rules win. For competing soft matches choose the earliest start, then longest stable match, then rule ID. Allow one active retry and re-evaluate the new draft. A hard rewind invalidates conflicting retry state. Bound attempts per occurrence and request.
- **Streaming and cost.** Charge discarded samples and retry actions to the existing budgets. Never retract released output. For an overlong soft match or insufficient retry budget, retain legal output and report a skipped intervention. Existing hard guard failures keep their current behavior.

## 3. Recoding-Decoding for brainstorming

[Algorithm 1 of the paper](https://arxiv.org/html/2603.19519v2#S3) samples a noun cue and a word beginning for each sentence. It places the cue before the original prompt, appends prior generated text and the chosen stem, and asks the model to finish the sentence. Only the stem and continuation enter the answer. The next iteration draws fresh cues. The paper uses 2,000 common English nouns and three-letter beginnings from 5,000 common English words, sampled uniformly from the respective sets.

The noun shifts the subject matter. For a port economy, *glass* might suggest currency made from broken windows, while *sleep* might suggest a trade in dreams. A stem constrains the opening while leaving the model free to elaborate. The stem is a string and may need several tokenizer IDs.

### Evidence and limits

- [Appendix E](https://arxiv.org/html/2603.19519v2#A5) reports that both interventions alone improved diversity on GPT-5.1. Combined RD achieved the highest cluster count. Reported relevance was 99.80% for stems, 99.60% for priming and 99.11% for both.
- [Appendix G](https://arxiv.org/html/2603.19519v2#A7) reports 98.7% relevance for RD versus 92.0% at temperature 1.6 on GPT-3.5. Its 333-cluster figure needs clarification against the nominal 50 runs of five ideas in [Appendix C](https://arxiv.org/html/2603.19519v2#A3). The authors extract ideas from generated text, so the actual number of extracted units matters. Avoid treating that number as a count of usable ideas per 250 requested.
- The study uses grammatical cleanup, roughly doubling token cost according to the authors. [Appendix K](https://arxiv.org/html/2603.19519v2#A11) groups partially relevant and fully relevant responses together for binary evaluation. Cluster distance and relevance leave narrative quality, playability and setting consistency open. None of these results establish an effect on Unbound 1.4.

### Word beginnings in TinyBrain

[Triggers](generation-guards.md#triggered-word-beginnings) match a literal or regular expression in visible text. Each match restricts one sampled token and preserves the shared prompt prefix. The paper’s noun priming changes the beginning of the input and could invalidate cached prefixes.

Start with `region_npc_generation` when it actually requests new proposals. Its initial XML list has direct plain-text `concept` children. Skip supplied concepts. Keep concept review, duplicate repair and profile expansion on ordinary decoding. For example, prefix masks `Fo` and `Bo` allow these openings.

```text
<regionNpcConcepts>
  <concept>Former toll collector who can identify a forgery by its smell.</concept>
  <concept>Borrowing a childhood memory is the only fee this archivist charges.</concept>
</regionNpcConcepts>
```

Use ordinary XML validation and review to track malformed words, forced names, repeated openings and repair costs. Set a separate seed on the request to reproduce the sequence of choices. Keep trigger and pool order fixed.

| Stage | Suggested policy |
| --- | --- |
| Region and location NPC proposals, quest seeds, faction and setting ideas | First candidates for per-entry trials |
| Event ideas and proposed technique concepts | Test after confirming that mechanics and continuity survive review |
| Ordinary narration, dialogue, canonical facts, rolls, technique mechanics and repair | Leave RD off |

## Validation and rollout

1. **Establish a baseline.** Freeze representative saved contexts, game settings and prompt templates. Record model build, tokenizer, quantization, control vector, sampler chain, seeds and guard configuration. Include repeated runs in independent worlds and within one long session. Keep player text private.
2. **Test detection alone.** Verify threshold equality, pauses, field boundaries, UTF-8 splits, rewinds, EOS and duplicate delivery. Compare raw-score and probability-only profiles. Check output identity and measure added scoring, transfer and logging cost.
3. **Test soft rules alone.** Compare unfiltered, hard PPM and soft policies on the same prompts. Count complete phrases per million eligible words, legitimate uses of the first word, alternate clichés, skipped caps, replay depth and time to first visible text. Check the math against a CPU reference and repeated draws on fixed distributions. Force an exact retry in a test to verify acceptance.
4. **Test idea generation.** A possible pilot uses 20 varied settings, 10 seeds per setting and 10 proposed concepts per list. Compare ordinary sampling, a temperature-only baseline, stems, priming and both. Use the same review and expansion rules. Retain rejected proposals with reasons for offline analysis. Score first-pass and accepted output separately.
5. **Judge results blind.** Shuffle lists without method labels. Count genuinely distinct ideas that fit the setting and could be used with minimal editing. Two merchants with different names and the same secret count once. Report usable distinct ideas per minute, novelty as lists accumulate, review rejection rate, XML retries, latency percentiles, generated tokens and cached prefix reuse. Report uncertainty by setting.
6. **Check interactions.** Compare the best RD variant with and without soft rules. Keep forced tokens out of confidence statistics. Separate ordinary and retried samples. Confirm that XML and hard checks still win and that nested prompts, cancellation, resume and concurrent independent requests cannot leak state.

Before shipping, apply [the contribution gates](../CONTRIBUTING.md) to any engine changes. Include kernel parity, profiling, matched power limits and pinned expert placement. Check greedy identity on unaffected paths and run the [precision quality gate](precision/quality.md) if numerics change. Report deliberate sampling changes separately from model precision.

Enable a feature for a prompt family only when its own objective improves without unacceptable losses in coherence, latency or validity. Keep thresholds and rollout decisions independent. Automatic promotion of logged phrases and adaptive penalties learned from prior generations remain outside this proposal.
