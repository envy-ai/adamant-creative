# Novelty search for creative decoding

[Semantic novelty implementation plan](semantic-novelty.md) · [Creative decoding](creative-decoding.md) · [Generation guards](generation-guards.md) · [Control vectors](configuration/index.md#control-vectors)

**Design proposal.** Adamant already supports triggered word beginnings, generation guard rollback and control vectors. The semantic scoring, branch selection, idea archive and timed steering described here are experiments. All example outputs and budgets are illustrative.

**First experiment.** Use the existing prefix sampler to propose several NPC concepts. Rank the completed concepts against previously accepted ones in ai_rpg. Check whether that improves the number of distinct, usable NPCs per minute. If it does, test how early Adamant can choose a winner without losing that benefit.

## What the random prefix buys us

[Recoding-Decoding, Algorithm 1](https://arxiv.org/html/2603.19519v2#S3) draws a new noun cue and a word beginning for each sentence. Adamant implements a variant of the word-beginning intervention. Each configured trigger, such as `<concept>`, can restrict one sampled token to a randomly selected prefix. The built-in pools use two letters. The mask applies before top-k, top-p and min-p. Ordinary sampling resumes on the next token.

This intervention can give an otherwise unlikely opening a chance while letting the model choose a plausible continuation. Once the model commits to a premise, that premise conditions every subsequent draw. A new trigger can redirect the next idea even within the same response.

Different openings can still converge on the same premise. “Former guard now running a tavern” and “Behind the bar stands a retired watchman” would pass a prefix diversity check. A player might reasonably see the same NPC twice. The question is where we can first tell those ideas apart, at a cost worth paying.

## Three places to intervene

| Decision point | What we can score or change | Main limitation |
| --- | --- | --- |
| Before one token is sampled | Similarity of candidate token vectors to prior openings | Word fragments often reveal little about the idea |
| After a short continuation | Meaning of a partial or complete premise | Extra decoding and replay |
| Inside the residual stream | An experimentally identified concept direction | A direction may also change style, fluency or adherence |

### 1. Bias the next token

At a trigger, score a limited set of legal candidates. For token `t` and context `C`, try the following before the final draw.

```text
score(t) = log P(t | C) + λ × distance(t, history)
```

Keep hard constraints in force. Set λ to zero for a baseline using the same candidate set. Compare a broad legal shortlist with a shortlist restricted by the existing prefix mask. A shortlist formed solely from the ordinary top few tokens may already exclude the alternatives we want.

For a cheap test, compare normalized token embeddings with prior opening tokens or pooled embeddings of prior concepts from the same embedding table. Do not compare a raw Qwen token vector directly with a separate sentence encoder's output. Matching dimensions alone do not put those vectors in a shared coordinate system.

One likely failure mode is rewarding an unusual spelling or fragment. “The”, “Once” and “Former” could all lead to the same retired guard. Test whether token distance predicts distinct finished concepts before adding this bias to the sampler.

### 2. Generate short alternatives and keep one

Suppose the region already has a soldier turned innkeeper and a traveling spice merchant. These are possible candidates at the next `<concept>` boundary.

| Candidate | Selection rationale |
| --- | --- |
| A retired soldier who now runs a small tavern | Near duplicate despite new wording |
| A merchant selling rare spices from distant ports | Repeats an existing occupation and hook |
| A disgraced noble trying to reclaim her family estate | Plausible fallback |
| A professional mourner who remembers attending her own funeral | Distinct hook if the setting allows it |
| A sentient arrangement of seventeen incompatible philosophical… | Unusual, but too incomplete to judge |

A useful test is to truncate the mourner example after “A professional mourner who remembers”. The detail that makes the idea interesting has yet to appear. Use complete concepts as a reference when deciding how far to generate.

A possible engine design for a single decision follows.

1. At the trigger, retain the shared prefix and hold back all candidate text. Reserve a list of different prefixes once. Give each branch its own reproducible sampler seed.
2. Generate several continuations from that same state. Stop each at the end of the field or a small token budget. Try eight branches of 12–20 tokens as an exploratory upper budget.
3. Reject hard violations. Score coherent candidates against the same frozen history. Give inconclusive fragments a bounded extension or fall back to ordinary decoding.
4. Restore or replay the winner, continue normally and validate the finished field. Publish only committed text. Archive the concept after it survives review.

Eight branches of 16 tokens require up to 128 candidate token draws. Sixteen can contribute to the final output. Count replay, extensions, scoring and discarded work separately. Shared prefill can save prompt processing. Measure latency with serial branches before assuming any gains from batching.

[Guard rollback](generation-guards.md#checks-and-rollback) is a starting point. The live guard does not provide a general branch API. Its used-prefix set survives rewinds. Isolate sampler state, penalties, parser state, guard decisions and logs so an abandoned branch cannot affect the winner. Preserve limits on actions, tokens and released text. Start with independent requests in ai_rpg to measure the value of selection before changing the engine.

For a plausibility diagnostic, record mean raw log probability over the continuation, excluding the deliberately masked draw and forced markup. A low score can reflect a rare proper name. A high score can reward a cliché. Use blind review to test this signal before giving it veto power.

### 3. Apply a temporary control vector

Collect matched examples that differ in one property, such as mundane versus supernatural explanations for the same event. Keep setting, length and phrasing as similar as possible. Capture residual activations at comparable positions and test a normalized difference of group means at each candidate layer. PCA and clustering can suggest patterns to investigate. Label and validate those patterns separately.

```text
v[layer] = normalize(mean(positive activations) - mean(negative activations))
h[layer, step] += strength(step) × v[layer]
```

Choose a direction underrepresented in recent accepted ideas. Apply it near the concept boundary, then decay the strength to zero over a few steps. Test both signs and a zero-strength control on held-out settings. Measure whether the intended trait changes while names, grammar, setting constraints and unrelated traits stay stable.

Adamant's [control vectors](configuration/index.md#control-vectors) provide the residual addition. Trigger-local scheduling and decay would require additional work. The state that predicts the first content token is computed while processing the preceding token. Applying a vector after sampling the opening misses that decision. A vector that favors supernatural hooks can itself become repetitive, so track its effects against the same archive.

## Give selection a memory

Keep accepted concepts by generation type. Compare NPCs with NPCs, quest seeds with quest seeds and actions with actions. Store a short, consistent description of the premise, its normalized embedding, encoder version, scope identifiers and a stable concept ID. Omit XML, boilerplate and incidental names from the comparison text. Preserve details that materially change the hook.

For candidate `x` and a nonempty archive `H`, use the closest previous concept as the reference.

```text
novelty(x, H) = 1 - max(cosine(E(x), E(y)) for y in H)
```

An idea can be far from the archive average and still exactly duplicate one entry. Log the nearest match alongside the score so a reviewer can see why a candidate lost. Skip empty scopes. With no history, use the ordinary selection policy and start the archive with the first accepted idea.

| Scope | Intended effect |
| --- | --- |
| Current list | Avoid offering the same choice twice |
| Region | Diversify nearby NPCs without banning recurring trades |
| Campaign | Reduce repeated plot hooks across regions |
| Across games, opt-in | Surface habits the model repeats in otherwise unrelated worlds |

Start with the current list only. For multiple scopes, assign each prior idea to its most local applicable scope and use a weighted average of the nonempty scope scores. Tune weights independently. A large global archive can make almost anything look familiar. Bound its size or age and keep it separate from campaign facts. Rebuild embeddings when changing encoders.

Apply setting and format requirements first. Among eligible candidates, prefer higher novelty, with a seeded draw among near ties to preserve variety. Keep the existing review and repair steps. Archive only accepted, committed concepts, once per ID. Replace an edited concept and remove a discarded one. Exclude intentional callbacks, supplied characters and canonical facts from novelty pressure.

## How to decide whether it works

Use frozen region prompts and NPC histories. Fix the model, sampler, review rules and prompt templates. Record model and prefix seeds separately. Start with the initial `region_npc_generation` concept stage. Leave character expansion and repair unchanged.

| Trial | What it tests |
| --- | --- |
| Ordinary decoding, one candidate | Baseline |
| Existing prefix mask, one candidate | Benefit of the random intervention |
| Several masked candidates, random eligible winner | Control for extra draws and screening |
| Same candidates, winner ranked by archive distance | Added value of semantic selection |
| Same candidates scored at 8, 16 and 32 tokens, then at field end | Earliest point where useful distinctions survive |

Score the same saved candidate pools offline first. Hide method labels and ask reviewers which NPCs fit the setting, are usable with little editing and offer a genuinely different encounter. Count a renamed duplicate once. Compare a shared fixed history first, then run separate growing histories to expose feedback effects.

Report **distinct usable concepts per minute** alongside usable concepts per list, near-duplicate rate, setting violations, review rejections, time to first visible text, total decoded tokens, replay cost and peak VRAM. Record the GPU power limit for timing comparisons. If the early score consistently misses late hooks, retain full-concept selection. If novelty mainly rewards nonsense or does no better than random eligible selection, keep the current prefix sampler.
