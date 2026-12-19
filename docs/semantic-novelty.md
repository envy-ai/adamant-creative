# Semantic novelty detection for NPC concepts

[Novelty search](novelty-search.md) · [Creative decoding](creative-decoding.md) · [Generation guards](generation-guards.md)

**Implementation proposal, English NPC concepts first.** Start with a replayable detector in `ai_rpg`. Run it on complete one-sentence concepts before the model spends tokens expanding them. The first release should show which earlier idea a new NPC may repeat, with the evidence side by side. Enable automatic replacement only if it improves the number of distinct NPCs a GM would use per minute.

## 1. Define the decision

Would a player who has already met A get essentially the same encounter from B? Record the two texts, the shared premise, and any difference that changes what the player can do. Compare the actual identity, claimed identity, action, target, motive, constraint and payoff where present. Never infer a missing motive just to make a match.

| Pair | Expected decision | Reason |
| --- | --- | --- |
| A beggar pretends to be a lost prince / a traveler claims to be a disguised king and everyone knows he's a beggar | Repeat | Same imposture despite different titles and wording. These are paraphrases of two filtered trial outputs. |
| A beggar pretends to be a prince / a prince hides among beggars | Distinct | Reversing the deception changes what discovery means. |
| Two fishmongers sing to their fish, with different names and species | Repeat | The same unusual behavior supplies the entire hook. |
| A ferryman hides refugees / a ferryman deliberately strands tax collectors | Shared motif | Same occupation and some politics. The player faces different choices. |
| Two guards with no detail beyond their jobs | Insufficient evidence | The existing job policy can still act. |
| Pip the Pickle versus a conventional village roster | Potentially novel | A setting or tone failure is a separate judgment. |

Label pairs **repeat**, **shared motif**, **distinct** or **insufficient**. Give the last three no automatic novelty penalty. Independently label each concept usable, needs editing or unusable for its setting. A strange string can be far from every neighbor. Never pay a bonus for extra distance once a candidate is distinct enough.

Track three comparison sets separately.

- **Siblings** are other surviving concepts from this generation. These catch duplicate slots.
- **World history** contains eligible saved concepts and existing NPCs in this game. Track saved ideas and instantiated actors separately. A reviewed idea may never have appeared in play.
- **Independent runs** measure the model's favorite premises across fresh starts. Use a separate benchmark archive. Never silently import another campaign's ideas or discarded drafts into a live world.

A world-only detector cannot identify a stock idea on the first turn of a new game. If repeated openings across games are the real problem, evaluate an opt-in, curated list of overused premises as a separate experiment.

## 2. Build the replay set before choosing a threshold

1. Import the available Qwen 3.8 Flash trials as immutable local inputs. Preserve exact prompt, condition, seed, run ID, position, text and available model, vector and filter settings. Record missing fields explicitly. Mark tail-only runs so slots 13–15 never masquerade as full histories.
2. Reconstruct the six prompt variants and three seeds where available. Compare direct three, last three of fifteen and promised explanation separately. Keep simulated prior answers separate from a real prefix. Exclude explanations. In the long-list test, use the first twelve as context only for the within-list analysis. They are absent from the retained world.
3. Add representative in-game concepts and actual reference snapshots with the same exclusions as production. Include dense professions, homogeneous settlements, repeated motifs, swapped agents, negation, changed stakes, renamed duplicates and legitimate recurring characters. Keep raw world data local.
4. Build a small exhaustively judged pool for retrieval recall. Include all pairs within selected lists and all candidates against a fixed, manageable world snapshot. For larger worlds sample lexical hits, semantic hits, disagreements and random misses. Keep the biased challenge set separate from natural-rate evaluation.
5. Hide generating condition and scores during labeling. Record a short reason for each disputed case. A solo reviewer can re-label a shuffled subset after a delay. Freeze a test partition by premise family and campaign before tuning. Keep paraphrases and variants of one source together. Reserve a fresh setting for the final check.

A useful regression fixture is the filtered seed 427 pair from the standard list at 14 and random-inspiration list at 15. The beggar and false royalty survived with zero shared normalized word trigrams. A detector should retrieve this pair and spare its reversed counterpart. Two examples can expose a bug. They cannot set a cutoff.

**Deliverable** — proposed `ai_rpg/tools/novelty/replay.py`, a small synthetic fixture, a label guide and a run manifest. Emit per-pair ranks, scores and decisions plus per-condition summaries. Keep the previous lexical ranker and exact keys as reproducible baselines. This step needs no live generation or Adamant changes.

## 3. Retrieve candidates cheaply

### Reference records and scope

In `LocationNpcConceptReview.js`, extract a typed collector behind `collectNpcConceptReferenceCandidates`. Preserve the existing string-returning API and ordering for current callers. Carry game ID, source kind, entity ID, slot, visible text and text revision. Keep the current exclusions for the target area, hostile actors and ineligible entities. Apply visibility and secret filtering before encoding, logging or rendering.

Use the current saved location and region concepts plus the existing actor summary projection. Deduplicate identical `conceptKey` values for retrieval while retaining every source ID for exclusion and explanation. Exclude the same entity by ID before deciding whether any eligible provenance remains. A recurring named NPC is allowed to remain itself. Avoid counting an actor and its source idea as independent votes.

Snapshot eligible records for the request. Distinguish an empty world from an unavailable index. Start with no persistent vector database. Rebuild from game state on load. Cache by game, source revision, visible text hash, preprocessing version and pinned encoder revision. Reuse unchanged rows, evict removed sources and drop game-scoped state on unload. Keep drafts request-local. No changes to save files.

### Encoder and search

Benchmark two CPU baselines on the same pairs. Use the model's documented sentence pooling and L2 normalization for both sides.

| Encoder | Initial configuration |
| --- | --- |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 384 dimensions, attention-masked mean pooling |
| [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) | 384 dimensions, CLS-token pooling, symmetric inputs without a query-only prefix |

Pin weights, tokenizer, runtime and maximum length. Preinstall weights locally. No downloads during play. Preserve negation, word order, roles and punctuation. Normalize Unicode and whitespace. Start with the whole concept. Test removing known display names and separating job metadata as ablations. Preserve identity claims inside the story. Log truncation and exclude incomplete evidence from automatic action.

For a batch of unit-length vectors Q and a world matrix H, compute `Q @ H.T` and the off-diagonal sibling matrix `Q @ Q.T`. Use exact float32 search initially. Ten thousand 384-dimensional vectors take about 14.6 MiB before metadata. Break ties by stable source ID. Block the matrix calculation if temporary score memory becomes significant.

Run lexical and semantic retrieval independently over **all eligible references**. Searching only the lexical top 50 would hide the misses we want to recover. Start with five neighbors per proposal from each method, union by source and retain both ranks. Compare K of 1, 3, 5 and 10 against the exhaustively judged pool. Compare every sibling pair for the ten-row regional stage, only 45 pairs. Exact keys keep their existing precedence.

### Runtime boundary

Implement a proposed `SemanticNovelty.js` adapter and a long-lived local CPU worker under `tools/novelty/` using the same scoring library as replay. Start one child per application process on demand, with bounded CPU threads, queue length, batch size and timeout. Use framed JSON lines over standard pipes for internal messages. All model-facing responses remain XML. No new listening service or GPU allocation.

| Operation | Inputs | Result |
| --- | --- | --- |
| `sync` | Game scope, snapshot revision, added or changed rows, removed IDs | Acknowledged revision and indexed count |
| `score` | Request ID, revision, numbered concepts, exclusions, K | Per-row source IDs, sibling pairs, ranks, similarities, evidence status and timings |
| `drop` | Game scope or cancelled request ID | Released state or discarded result |

Validate revisions, IDs, counts, dimensions, finite numbers and nonzero norms. Accept only results matching the active request and snapshot. A restarted worker must acknowledge a full sync before scoring. Record cold start, indexing and warm scoring separately. Keep a fake adapter for deterministic tests and a real-encoder parity fixture for offline checks.

## 4. Decide whether a neighbor repeats the hook

Keep retrieval, adjudication and action independently switchable. A cosine score ranks neighbors. It does not establish who is deceiving whom.

1. Leave existing exact duplicate checks in control of exact matches. Mark them separately in metrics.
2. On calibration data choose a retrieval floor for high recall. Below it, record no semantic evidence. Above it, record the nearest pair and its provenance. Inspect score distributions separately for short concepts, longer actor summaries and siblings. A score from one encoder cannot be transferred to another.
3. Compare cosine-only decisions against a focused verifier on difficult neighbors. Start offline with a single batched, non-thinking Qwen call using the existing XML completion path. Give each pair an opaque ID and the two escaped texts. Hide retrieval scores, names of conditions and world metadata unrelated to the premise. Compare both orders on a held-out subset to detect positional bias.
4. Ask for the common action or trick, the material difference, and one of the four labels. Require exactly one result for every requested ID and no extras. Treat missing, contradictory or malformed evidence as unresolved. Test whether the verifier adds enough precision to justify its latency. If neither method clears the action gate, ship retrieval and diagnostics only.
5. Calibrate an action threshold on candidate-level results after the nearest-neighbor search. More history means more chances for accidental high scores. Report performance by archive size. Restrict automatic semantic repair initially to verified repeats with a concrete shared hook against an instantiated actor or surviving sibling. Saved-only matches remain advisory. Freeze thresholds and verifier version before the held-out run.

The reversed deception fixture should produce a verdict like this.

```xml
<pairReviews>
  <pairReview>
    <id>p7</id>
    <shared>One person presents a false social identity.</shared>
    <difference>The second person is actually royal and is hiding it.</difference>
    <label>distinct</label>
  </pairReview>
</pairReviews>
```

Bound verification to one batch per review. Start with at most two eligible world neighbors per row plus qualifying siblings, subject to a measured input budget. Prioritize one pair per row before filling by score. Record dropped pairs as unverified. Never penalize an unverified row. Cache verdicts only for identical visible texts, prompt version, model and settings. Log the model prompt through `LLMClient.logPrompt` under existing visibility rules.

## 5. Integrate one stage at a time

Add a proposed `semanticNovelty.mode` setting with `off` as the default. Run each experiment against the same stored proposals. Enable the following modes independently so changes in reference selection can be distinguished from changes in repair.

| Mode | Behavior |
| --- | --- |
| `off` | Existing prompts, ordering, calls and persistence. No worker startup. |
| `shadow` | Record candidate matches and timings. Keep the generation conversation and RNG untouched. Replay verifier calls offline. |
| `references` | Change only the evidence presented to the existing reviewer. Measure how often it replaces a useful concept. |
| `repair` | Keep baseline reference ordering initially. Verify residual matches after review and add eligible rows to the focused repair. Test combining modes separately. |

### Region proposals and reference selection

In `RegionNpcGenerationProgram.js`, preserve `prepareRegionNpcConceptReview` precedence, including supplied, stored and layout concepts. If the proposal stage was skipped, do not introduce semantic rewriting of those inputs. Keep `parseRegionNpcConceptProposal` synchronous and strict about ten unique plain concepts. Use the awaited `region_npc_concept_proposal` callback in `runRegionNpcGenerationProgram` for scoring after validation.

Keep `rankLocationNpcConcepts` intact as the baseline. For the references experiment, take turns across proposal rows, taking the best unseen eligible semantic hit for each, up to ten reserved slots. Fill from the existing lexical order to the existing cap of 50. Backfill unused slots. Deduplicate, preserve stable ordering and build the final one-based reference map only after selection. Measure lexical matches displaced and changes in prompt tokens.

The reviewer in `prompts/_includes/npc-concept-review.njk` already treats jobs and, under some conditions, races as reasons for replacement. Adding neighbors with matching jobs may amplify that behavior. Keep those policies unchanged in the baseline. In a separate prompt arm show only verified shared-hook evidence, XML-escaped and tied to the correct row. Count job, race, banned trope and semantic decisions independently when attributable. Mark ambiguous decisions unknown.

### Review and bounded repair

Use the existing `region_npc_concept_review` parser and `afterParse` boundary. The comparison target is the actual `reviewedConcepts` array, including both kept originals and reviewer-written replacements. A reviewer can introduce a fresh duplicate while fixing another one.

1. Parse the existing XML and preserve the exact `duplicates` list. Reserve those rows for the existing repair. Exclude their rejected drafts from sibling evidence.
2. Score the remaining decisions against the world and each other. Exclude a row's own draft and prior attempts. Precompute verified pairs, then walk in proposal-number order. A verified world repeat goes to repair. Otherwise compare only with earlier survivors. Keep the first survivor in a conflict and record its number as evidence.
3. For A similar to B and B similar to C, with A distinct from C, keep A and C if B is removed. Never collapse a connected component by transitivity. If A already needs replacement, allow B to survive.
4. In `LocationNpcConceptReview.js`, merge exact and verified semantic repair requests by row number. Preserve exact evidence. Extend `buildDuplicateRepairPrompt` to print the shared hook and the relevant escaped example. Use `reference`, `proposal` or `review` numbers only when those numbers actually exist in the conversation. For unseen world hits supply a short visible excerpt without inventing a reference number.
5. Invoke `repairDuplicateNpcConcepts` once with the existing queue reservation, nested prompt scope and `location-npc-concept-repair.schema.xml`. Keep all unaffected rows fixed. Preserve `parseLocationNpcConceptRepairs` checks for exactly the requested numbers, valid text and exact uniqueness. A verifier failure must leave the original exact repair path available.
6. Rescore repaired text against world, retained rows and other repairs. Record residual suspects as unresolved. Do not trigger a second generation, silently undo a valid exact repair or change rows after the conversation has been assembled. Preserve the existing logged behavior for exhausted repairs, cancellation and fatal errors.
7. Pass the same final array into `reviewedCharacterConcepts`, `stage.parsed.value` and the expansion conversation. Clear transient scores, evidence and pending requests in `onManualRestart`. Discard stale callbacks after a retry or game change.

In `server.js`, follow the existing generation ID check, validation and successful assignment of `region.characterConcepts`. Refresh the derived index only from committed state. Never append rows on proposal, review, repair, cancellation or failed expansion. If parallel generations see the same snapshot, recheck conflicts against newly committed rows at publication for diagnostics. Avoid rewriting an already expanded NPC. Test replaying a commit twice.

### Locations and other generation paths

Start with read-only scoring in `prepareLocationNpcConceptReview` and the `conceptReferences` context in `server.js`. The location path has a different contract. `LocationNpcGenerationProgram.js` produces a `location_npc_plan` with `<npcsPlan>`, validated in `LocationNpcGenerationPlan.js`. Score ordinary new rows only after validation. Exclude existing arrivals, linked identities and required story characters from replacement. Preserve IDs, quantities, relationships and hostile or full-generation rules.

Follow `publishStubs` when determining which concepts were actually saved, including its `!entry.needsFull` condition. Leave location repair disabled until a plan-specific retry can revalidate all invariants. Leave one-shot prose paths alone. Paragraph similarity measures a different problem.

## 6. Observability and failure policy

Emit a structured local event per row with run, attempt, stage, mode, snapshot, encoder and policy versions, row number, nearest source kind and ID, scores, decision, reason, action, unresolved status and latency. Record counts before and after review and repair. Use hashes instead of raw text in ordinary telemetry. Provide an explicit local debug view for authorized visible pairs and their shared hook.

- Reject invalid enabled configurations at startup. Report missing weights, incompatible dimensions and schema errors explicitly.
- In shadow mode surface worker failures as `unavailable` and count them separately. In active modes report a failed novelty stage with an actionable error. Allow an explicitly configured, logged lexical-only continuation for transient outages. Never translate failure into a novelty pass.
- Preserve existing handling of cancellation, restart, provider errors and queue ownership. Release pending requests on timeout. Limit automatic worker restarts and require a fresh sync. Switching to `off` must restore baseline behavior without a save migration.

## 7. Tests and release criteria

### Automated coverage

| Test area | Required assertions |
| --- | --- |
| New `tests/semantic_novelty.test.js` | Empty and singleton worlds, self exclusion, duplicate provenance, removed actors, stable ties, hidden text, reversed pairs, non-transitive chains, cancelled or stale responses, two saves with reused IDs |
| Offline encoder and worker | Golden normalized vectors within tolerance, batch versus single equivalence, exact dot-product ordering, malformed frames, timeout, bad revision, cold restart and full resync |
| `tests/region_npc_concept_review.test.js` | Ten-row contract, skipped proposals, review-created repeat, retained `NO MATCH`, exact plus semantic conflicts, one repair, manual restart, identical expansion and stored decisions |
| `tests/location_npc_concept_review.test.js` | Baseline order, semantic hit outside lexical 50, cap and mapping, visible escaped evidence, invalid repair IDs, unresolved repeat and failure behavior |
| `tests/location_npc_generation_plan.test.js` | No changes to arrivals, linked rows, counts, IDs, hostile rules, publication or required story roles |
| Integration replay | Off and shadow preserve prompt bytes and call counts with a stub model. Failed generations add no history. Repeated commits are idempotent. A worker crash cannot mark a row distinct. |

Run the proposed Node suite from `~/ai_rpg` on shodan once the new test exists.

```sh
systemd-run --wait --collect --pipe -p MemoryMax=16G -p MemorySwapMax=0 -p "WorkingDirectory=$PWD" \
  node --test tests/semantic_novelty.test.js tests/region_npc_concept_review.test.js \
  tests/location_npc_concept_review.test.js tests/location_npc_generation_plan.test.js
```

### Measure the decision and the outcome separately

Use the same frozen candidate pool for retrieval and adjudication comparisons. For end-to-end runs, pair scenario and seed, randomize arm order and hold the model, quantization, vector strength, filters, prefix settings, thinking mode and sampling parameters fixed. Diverging completions consume randomness differently. Save actual texts. Blind the GM to condition and include all wasted proposals, verifier calls and repairs in elapsed time.

| Question | Metric and proposed initial gate |
| --- | --- |
| Did the right neighbor surface? | Fraction of eligible repeat queries with a labeled repeat in the top K. Target at least 90% at K=5 and report change versus lexical-only at equal K and prompt budget. |
| Would the automatic action be justified? | Precision of flagged rows, missed repeats and false actions per 100 distinct rows. Aim for at least 95% precision and at most two false actions per 100 distinct rows. Report raw counts and confidence intervals. |
| Does it fit the runtime? | Measure cold and warm p50/p95 at 100, 1,000 and 10,000 references. Start with a warm p95 budget of 100 ms for indexing deltas and scoring ten rows. Report verifier tokens and time separately. |
| Does it help the game? | Blind-count usable, distinct survivors divided by total generation minutes. Track tone failures, needed edits, lost good ideas, residual repeats and total usable yield per batch. Require a gain over baseline without an increase in the unusable fraction. |

These are proposed engineering targets. Estimate uncertainty by resampling whole scenarios rather than treating correlated pairs as independent. Do not promote automatic action on a handful of positives or when the uncertainty still allows substantial harm. If a larger candidate pool with lexical filtering alone wins on usable ideas per minute, keep that simpler approach.

### Delivery order and stop conditions

1. **Replay and labels.** Deliver the fixtures, manifest and baseline report. Stop if human labels cannot distinguish a repeat from a shared motif consistently. Refine the task definition first.
2. **Retrieval and shadow mode.** Deliver the pinned encoder, worker, adapter, typed collector and diagnostics. Inspect false positives and misses. Keep shadow-only if retrieval adds little over lexical ranking.
3. **Regional experiment.** Compare unchanged review, blended references, and baseline references with verified repair. Combine only after measuring each. Ship the cheapest arm that passes the quality and latency gates. Keep the mode opt-in until tested on fresh worlds.
4. **Location coverage.** Repeat shadow evaluation on validated plans. Add a dedicated repair contract only if location-specific evidence warrants it.
5. **Optional Adamant integration.** Proceed only if profiling shows that detecting completed concepts earlier would save enough work to justify changes to streaming and rollback.

## 8. Optional live detection in Adamant

The regional proposal already has a cheap boundary before expansion. Live rejection could still help when one bad concept steers later siblings. Measure that effect by comparing complete-list repair with regeneration from the first offending row. Keep the encoder in the application service. Never invoke it once per token or reload it in each guard process.

- Negotiate a separate capability in `LLMClient.js` and Adamant's `serve/handler.py`. Existing `generation_guards: 1` support alone cannot promise concept buffering or resampling. Respect current guarded decoding restrictions and the worker response deadline.
- In `GenerationGuardWorker.js` and `GenerationGuardRules.js`, follow XML validation and existing prose guards. Use parsed boundaries, handle split UTF-8 and tags spanning tokens, and score only complete eligible bodies. Track provisional siblings by checkpoint and remove them on rewind.
- In `serve/engine/guards.py`, hold every mutable byte from the concept start through the validated closing tag. A word-based holdback is insufficient. Never retract emitted SSE bytes. On overflow, explicitly defer to application review before releasing the buffered text.
- Check checkpoint coverage and prompt replay in `src/models/qwen4exp/serve/qfn_decode.cpp`. Define a bounded resample action with a changed prefix or RNG state. Existing text-change handling does not guarantee a fresh branch. Start with one retry per row and two per request. Test deterministic seeds and mixed tag/body tokens.
- Extend `tests/generation_guard_worker.test.js`, `tests/adamant_generation_guard_transport.test.js`, `serve/tests/test_guards.py` and `serve/tests/test_creative_guard.py`. Cover disconnects, invalid XML, short and long rewinds, accepted-prefix byte equality, repeated rejection, timeout and capability mismatch. Require parity with application-level decisions and a measured end-to-end gain before enabling this path.
