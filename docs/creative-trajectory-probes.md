# Detecting creative trajectories in IQ3

[Novelty search](novelty-search.md) · [Semantic novelty](semantic-novelty.md) · [Creative decoding](creative-decoding.md)

## What we want to learn

Can a cheap readout of IQ3's internal state, after eight prose tokens, rank the eventual originality of usable NPCs better than a model that reads the same visible prefix? If it can, test whether that advantage survives choosing between branches of a single prompt. A classifier that recognizes a finished joke has different practical value from one that helps choose an unfinished setup.

**First run.** Replay the existing lantern festival lists through unsteered IQ3_S. No new prose, tandem runs, active steering, repairs or live editorial requests. Capture reusable features once, then fit and compare probes offline. Training changes only the readout, never IQ3.

**Primary comparison.** Freeze eight tokens before looking at results. Average the held-out ranking scores over all 48 layers for the main residual result. Show every layer separately for exploration. Compare against a prefix-only baseline on exactly the same examples. Include a position-only control. Do not advertise the highest of hundreds of cells as a validated effect.

## 1. Build the manifest

Use `~/adamant/tmp/critic-router/` on Shodan. The source of truth is `dose-mix/`, checked against `dose-mix.zip`. Keep the experiment under `/d/adamant-experiments/creative-probes/`. Write all large intermediates and caches there.

| Source | Use |
|---|---|
| `dose-mix/runs/*.json` and `*.steps.tsv` | Reconstruct the prompt settings and exact token history for each uninterrupted list |
| `pieces.hex`, `dose-mix/per-item.csv` and the archived text | Cross-check bytes, item positions and fused tokens |
| `dose-mix/results/entries.csv` | Primary blind ratings, including the three votes behind each score |
| `dose/results/entries.csv` and `crossfade/results/entries.csv` | Independent ratings of matching controls only |
| `sensitivity/` | Reference implementation for forced replay and alignment, excluded from the labels |

There are 13 generation conditions for each of seeds 427, 1823, 2171, 3907, 5743 and 8929. Preserve all 78 lists of 60 in order. There are 4,680 items, 4,602 exact texts, 155,498 visible token IDs and 78 terminal decisions. Check the token chain, the rendered prompt, the bytes of each answer and the text of each rated entry. Fail the list on any mismatch.

Key examples by seed, condition and one-based item number. Keep the exact prose hash and original token positions. Map the earlier dose controls `low/step/curve` to `c-low/c-step/c-curve` and leave `off` unchanged. The four reused crossfade controls can be joined by condition. No new crossfade trajectories enter the primary data. Both panels supply 1,440 direct matches each. For the independent vote check, attach only exact-text matches, using one deterministic review set per source and seed. This also finds identical text under a different condition. There are 2,160 primary rows with auxiliary labels. Repeated votes are additional measurements of the same item, never extra examples.

## 2. Set targets before fitting

Use the median of the original three scores per field. The primary ranking task is conditional on a majority keep. Compare an unusually original keeper (O = 2) to another keeper (O = 0 or 1) from its own list. This prevents an easy win from recognizing unusable prose. The uncollapsed pool has 290 positives and 2,507 other keepers. Ten lists have no positive, so they cannot supply positive-negative pairs. Retain them for other evaluations and report coverage. Track exact duplicates and repeat the comparison with one occurrence per text per list.

| Secondary target | Definition and diagnostic purpose |
|---|---|
| Originality | Rank the 0–2 score across all entries, including the 16 rejected O = 2 entries |
| Usability | K = 1 across all entries |
| Strong writing | Q at least 4 on the 1–5 scale |
| Meaningful choice | Rank the 0–2 score across all entries |
| Reviewer stability | Evaluate the same held-out predictions against the matched independent panel votes |

For the 1,440 controls also reviewed in crossfade, 58 cleared both originality and keep in both panels, 33 in the first only and 19 in the second only. Show the sensitivity to label choice. Individual reviews did not measure similarity to earlier items. A highly rated hook can still be a repeat.

## 3. Replay and record

Use a scratch IQ3_S decoder with fixed expert placement, non-thinking template, int8 KV and a fresh cache per list. Reconstruct the same 192-token prompt. Disable steering, adaptive swaps, speculative decoding, generation guards, prefix masks and other interventions. At each prediction force the archived next ID into the history, even if the current model would have selected a different one. Never feed a future ID before reading its checkpoint.

This measures IQ3's response to the **recorded prefix under neutral inference**. The text still reflects how it was produced. These states cannot reconstruct the original steered trajectory or prove that an activation caused the ending.

| Checkpoint | State to read |
|---|---|
| 0 | State predicting the first token that overlaps prose |
| 1, 2, 4, 8, 12, 16 | State after processing exactly that many prose-overlapping tokens |
| End | State after the last token touching the prose, for recognition only |

Use byte intervals inside the tags. If visible token j was predicted on row j, row j+1 processes it. A merged `>A` counts as the first content token. For position 0 stop **before** it. The first token shares markup in 4,359 items and the last in 4,678. Clip structural bytes for the text comparator. Record mixed-token flags. Never use endpoint length, future scores or future markup as early features. Mask the two examples shorter than 16 tokens at that checkpoint. Six other entries share their 16-token state with their end state. The archive supports 37,438 logical checkpoints and 37,432 distinct list positions.

Record post-block residual streams per layer, preferably all four 2,560-coordinate streams at fp16. Keep raw captures so alternate readouts need no replay. Record router top-ten IDs and selection margin if available. Save cheap scalar confidence diagnostics separately. The replay retains full-vocabulary logits only at selected positions, adding about 37 GB. Budget over 100 GB free for the run. Never use the recorded next token's likelihood as an early feature because that would reveal the future. Full fp16 residual storage is about 36.8 GB before metadata. Treat attention and isolated feed-forward captures as later experiments if the residual signal warrants them.

**Pilot checks.** Verify shapes, layer order, finite values, nonzero norms, complete masks, exact replay IDs and no active vector. Replay two lengths of one archived prefix and compare the shared positions byte for byte. Equal histories should give matching states within the measured numerical tolerance. A state difference before the sampled tokens diverge is a reason to inspect alignment or cache reuse.

## 4. Fit the readouts

1. Hold out all 13 lists for one seed at a time. Repeat for all six seeds. Remove exact matches to test text from training, including copies in different conditions. Separate examples sharing an exact prefix when computing a stricter diagnostic. Very short prefixes are often identical, so report how many examples survive.
2. Fit ridge readouts (penalty 0.1 × training count). Center training labels within list and standardize features on the training fold alone. For the first pass apply fixed random signs, then sum scaled groups of 64 coordinates within each stream. Keep 40 features per stream and 160 in total. If the result is weak, retest the eight-token endpoint on the retained full states before concluding that the model lacks an early signal.
3. Score the same folds with hashed words, punctuation, character trigrams and length from the visible prefix. Include item and sequence position alone, then combine them with the text features. A stronger follow-up adds the preceding history and the same confidence features available to IQ3. An earlier exploratory unigram and bigram baseline achieved about 56% at eight tokens. Its weighting and features differ. Use the new paired baselines for the main comparison.
4. Run a negative control by shuffling originality within each list amongst eligible keepers, refitting the readout and repeating the held-out comparison. The three shuffled fits are plumbing checks. If claiming a significant result, repeat the whole selection process under permutations.
5. For each positive, average wins against ordinary keepers in its own list, counting ties as half. Average within list, then give each comparable list equal weight. Give each layer equal weight at the eight-token endpoint. Report seed-level scores, eligible counts and the paired difference versus text. A constant score gives 0.5. Show the full layer × checkpoint grid and held-out metrics per fold. At eight tokens save scores by list, and repeat with disjoint training and test seeds and conditions.
6. Keep the later diagnostic tests separate. Hold out entire steering families, examine late versus early list positions and compare matched ordinary and original examples with similar opening words. Check whether a probe just finds a writer's style, a recycled ordering or a repeated opening. Use only training folds to pick a layer for a deployable probe.

**Matched-opening follow-up.** `diagnostics/same-openings.csv` contains 409 within-list keeper pairs with the first two content IDs identical, 48 at four and six at six. No such pair survived at eight. Pairs overlap and each positive gets total weight one per checkpoint. For this follow-up join predictions on label and item, then compare the two scores without fitting on the held-out seed. A local prefix-only model must tie. The current automated report covers the broader ranking task.

A concrete audit pair is `427-c-curve` items 31 and 56. Both begin “The head of the guild of”. All three reviewers called the grave robbers' guild unusually original and gave the lantern makers' guild the middle originality score. The six identical tokens follow different histories, so success on this pair could reflect the list context. It is a diagnostic, not proof of advance knowledge.

## 5. Run unattended

- Use a detached, resumable process on Shodan. Keep the run manifest, build, logs, validated captures and reports on `/d`. Check space before capture and write completion markers only after validation. Skip a completed list only if its input and capture configuration still match.
- Verify the production service is idle before releasing GPU memory. Run the isolated replay without changing persistent production options. Avoid competing with an active user request. Restore the original loaded state after GPU work or on failure. Verify service health before CPU scoring continues.
- Log the checkpoint and build identity, GPU and power limit, capture rate, job identifier, last validated list, expected count, error details and elapsed time. Use the single named systemd unit to prevent simultaneous launches. On interruption, retain validated captures, fix the recorded failure and resume the same manifest.
- Review the morning artifacts in this order. Check capture counts, validation and missingness first. Then inspect the eight-token per-seed comparison and shuffled control. Finally look at the layer plots, alternative targets and examples where predictions disagree with the text baseline. Label incomplete results explicitly.

### Operations on Shodan

The system service `creative-probes.service` runs as Bart independently of this chat. The launch script is `start.sh` in the experiment directory. The GPU monitor yields if production reloads or takes a request. This stops the job, so leave the host awake and production idle until capture ends. There is no automatic restart after a reboot or a production interruption.

```sh
cd /d/adamant-experiments/creative-probes
cat progress.json
tail -n 8 logs/job.log
```

A successful run ends at `stage=complete`. After the transient service exits, rely on the progress file and log. If it stopped early, check the final log lines, production status and free space before using the same launch script to resume. Verify restored IQ3 in `logs/restored.json` against the timestamp of this run. A previous failure can leave an older restoration record.

| Path relative to the experiment directory | Contents |
|---|---|
| `input/manifest.json`, `input/entries.csv` | Counts, provenance, masks, prefix text and scores |
| `logs/pilot.json`, `logs/checkpoints.jsonl` | Determinism check and validated list timings |
| `captures/<list>/` | Residuals, aligned router and confidence measurements, file checksums |
| `results/report.md`, `results/heatmaps.png` | First read and visual summary after analysis |
| `results/fold_metrics.csv`, `results/cell_metrics.csv`, `results/primary_lists.csv` | Fold, layer and eight-token list comparisons |

## 6. Decision after the first run

| Morning finding | Next experiment |
|---|---|
| Early residuals consistently beat text and position with sane controls | Freeze the readout and test it on unseen settings and real sibling branches |
| Signal arrives only near the ending | Try ranking completed ideas before prose expansion |
| Signal tracks only one steering family, author style or list position | Improve matching and retest before intervention |
| No useful improvement or a suspicious shuffle result | Audit labels, masks and the replay path before investing in more capture |

The decisive follow-up starts several continuations from the **same** saved state and randomizes their sampling seeds. Rank them after four or eight tokens. Finish all of them offline for blind scoring, including the ones the probe would discard. Compare selection to random eligible choice, a visible-text model and log probability on identical candidate sets. Measure distinct usable hooks per minute, coherence and player choice. Require the full cost including replay and rollback to stay within the user's 50% throughput-loss budget.

At the branch point all candidates have the same state. A classifier cannot predict an independent future random draw. After the branches diverge it may detect which continuation is promising. Test causal steering only after predictive value survives these controls. Keep the tandem experiment and its data outside this workflow.
