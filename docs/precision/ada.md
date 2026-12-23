# Ada execution and validation

[简体中文](../zh/precision/ada.md)

Adamant's Ada implementation is in early development. The Linux sm_89 Release build
passes with CUDA 13.0.88, GCC 14.3.1, and warnings as errors. Runtime validation
is incomplete; compilation does not establish numerical correctness. Upstream
measurements in [qwen38-flash-next.md](qwen38-flash-next.md) and the pages beside it are not Adamant results.

## Flash-Next placement

Prompt CPU selection uses live expert slots after swaps and KV resizing. A temporary prompt loan keeps its
experts on the GPU. A changed CPU/GPU assignment can change rounding. Check pinned greedy output, then
run decode PPL/KLD with adaptive placement and prompt loans. These checks are pending.

The single-device server accepts `--exp iq3_profiles=1` with `--expert-profile-save PATH`. It appends a
suffix derived from the pack header, adapter contents, scale, merge mode and startup cache byte budget.
The ranking must agree with its inverse table. A missing or invalid ranking leaves the starting profile in place.
For an active LoRA, omitting the save path uses the adapter filename plus `.learned` as the prefix.
Use an explicit writable prefix for read-only model directories. With adaptive swaps disabled a saved ranking can still be read.

For repeated identical prompts, `--exp iq3_exact=1` replaces automatic root and turn cuts on a cold,
single-device, unbatched read when the periodic checkpoint interval equals the prompt length minus one.
Other explicit pins keep their cuts. This trades reuse across different chats for fewer prompt passes.
Check first-read timing, one fresh token on repeats and greedy parity. Chunk boundaries can affect rounding.

The following independent experiments require the mixed IQ3 layout, single-sequence text serving, int8 KV,
default routing, an enabled CPU pool, speculation off and one identified Ada or Ampere GPU. All default off.
Build with `-DCMAKE_CUDA_ARCHITECTURES="86;89"` for a binary covering both targets.

- `--exp iq3_stage=1` lets the device planner stage some single-token misses from mapped RAM while
  the CPU handles the rest. The split uses layer bytes, measured CPU time and the startup link probe.
  It skips unmerged adapters. Check `dec_moe_parity` with mixed formats, then compare per-window time,
  staged entries, CPU time and decode PPL/KLD. The extra launches may cost more than the overlap saves.
- `--exp iq3_predict=1` enables single-token staging unless `iq3_stage=0` is explicit. The staging stream
  applies the next BF16 router to this layer's FFN input and copies the highest-ranked mapped miss among
  its top three into one of two alternating scratch slots. The next real route keeps its original IDs and
  weights. A matching expert uses the staged GPU path, which can round differently from CPU execution.
  No weights are requantized. Fewer than four hits in eight copies pauses transfers for that layer for
  64 tokens. The forecast still runs. Exit logs count hits, unused copies and skipped layer visits.
  On the RTX 4090 at **360 W** with 7,492 fixed slots, greedy output matched staging alone for the
  first 27, 128 and 46 of 128 tokens on conv, struct and prose respectively. The BF16 PPL/KLD gate
  remains open. See the [generation comparison](../benchmarks/qwen38-iq3-plan.md#predicting-expert-transfers-during-generation).
- `--exp iq3_pools=1` shares adaptive slots between layers with exactly equal expert byte counts.
  A smoothed CPU time per missed expert weights recent usage. Check slot ownership through prompt loans,
  KV growth and repeated swaps. Compare misses, transfers and decode quality with the per-layer policy.
  Placement resets match slots by size and clear the CPU cost estimates. The request log counts
  cross-layer swaps and staged experts.
- `--exp iq3_yield=1` periodically yields during worker waits. It accepts Ryzen family 25 or 26, including
  Threadripper, on a single socket with one, two or four L3 groups, each with the same number of physical
  cores (six or eight) and at least 32 MiB of L3. Require both SMT threads of every core, full affinity,
  one processor group and no limiting CPU quota.
- `--exp iq3_l3=1` also requires two or four groups with equal L3 capacity. Workers alternate between groups,
  with one physical core outside their masks. Explicit worker count or affinity skips placement.
  Single-group CPUs and asymmetric V-Cache configurations can still try yielding.
- `--exp iq3_prefill=16384` or `32768` can raise the automatic ceiling for an existing private LoRA merge
  independently of CPU placement. Eligible PCI IDs cover desktop RTX 3090/Ti, 4090/D, RTX A5000/A6000,
  RTX 4500/5000/5880/6000 Ada, A10, A40, L4, L20, L40 and L40S. Require at least 22 GiB reported VRAM,
  free space above the reserve, known RAM headroom, a measured link of at least 20 GB/s and no explicit
  prefill flag. Host staging and the KV-aware loan bound the chunk. This option never enables a merge.

Chunk changes can affect rounding. Compare matched runs and check greedy output and decode quality before
drawing performance conclusions. See the [IQ3 plan](../benchmarks/qwen38-iq3-plan.md).

`--exp iq3_avx2=1` selects the packed Q8_K activation path when CPU expert dispatch uses AVX2.
It keeps first-maximum tie order, nearest-even rounding and per-block sums. Exceptional blocks use the
original path. Weight bytes are unchanged. Byte parity and speed are unverified.

## Ampere (sm_86)

`include/basalt/cuda_target.hpp` accepts compute capability 8.6 alongside 8.9;
`CMAKE_CUDA_ARCHITECTURES` takes `86`, `89` or `86;89` (default `89`), anything else is a
configure error. `gpu "auto"` selects every visible Ada or Ampere card; an explicit card of
another capability stops the start. No kernel uses FP8 or FP4 tensor instructions (NVFP4 runs
as integer MMQ), so no weight pack or KV format is excluded on 8.6 by design.

Ampere is not yet validated. The sm_86 build compiles; still open on Ampere hardware:

- Kernel parity tests against the current and CPU reference kernels.
- Decode-path PPL/KLD against the BF16 reference (`basalt-bench --quality`).
- Memcheck of the `cp.async` copy paths.
- Fast paths gated on SM count and their fallback on smaller cards.
- Performance and default tuning for 8 GB-class cards.

## Execution changes

| Operation | Adamant implementation | Numerical consequence requiring validation |
|---|---|---|
| MMQ prompt experts | Existing integer MMA tiles, without programmatic dependent launch; all configured formats retained | No arithmetic or tile-selection changes intended. Cross-device equality is not assumed. |
| NVFP4 prompt experts | Integer MMQ at all prompt sizes, not native FP4 tensor instructions | Activations use MMQ's q8_1 rounding instead of E2M1/UE4M3 rounding for long prompts. This changes numerics relative to upstream's native FP4 path. Weight bytes remain in the same format. |
| Dense tensor-core projections and QSA middle | Local async-copy staging and supported integer MMA instructions | Must compare scale application and reduction order to the reference and test token-width invariance. |
| Fused hyper-connection read | Cooperative async copies replace tensor-map transfers; hc8 storage and the unfused implementation remain | Copy/layout equivalence and unchanged arithmetic are design intentions, not measured bitwise identity. Selecting this read instead of the unfused read can change numerics. |
| Fused GDN recurrence and norm | Four column groups in one block, with local shared-memory exchange instead of distributed shared memory | Each rank's arithmetic and the order of norm partials are intended to match the reference. Requires output/state parity and synchronization validation. The separate recurrence/norm path remains. |
| Persistent GDN middle | Not part of the Ada implementation; projections, recurrence, and norm execute as separate kernels | Path selection and reduction order can differ from the upstream persistent path. Evaluate quality rather than assuming identity. |
| Staged GPU expert rows | Cooperative async copies and block barriers replace bulk-copy completion barriers | Weight bytes and row-dot arithmetic are intended to remain unchanged. Validate stage reuse, tail work items, and peer execution. |
| Grouped expert launches | Ordered stream launches replace dependent launches | The existing fused SwiGLU/q8_1 arithmetic remains; validate ordering and exact output. |
| Scalar CPU quantizers and activation parity references | Host compilation disables multiply-add contraction | Q8_K rounds its product to fp32 before integer rounding, matching explicit-rounding SIMD and GPU kernels. This can change scalar quantization compared with a compiler-contracted build; validate exact ties and tiny activations. |
| Weight prefetch | Per-cache-line prefetch replaces bulk prefetch | No model arithmetic changes intended. Profile independently; no speed claim is made. |
| Native GR RMSNorm weight prefetch | Loads gamma values before the original input reduction for supported row widths, then uses them in the output pass; the input accumulation loop is unchanged | `native_gr_norm_parity` matches the previous kernel bitwise and compares against a double-precision CPU reference. Development A/B at 450 W: 2560 columns, baseline→prefetch 2.769→2.493 µs; 4096 columns, 2.615→2.683 µs. Results vary by width; no end-to-end speed claim. Technique follows NInfer Apache-2.0 commit `9954867a`; no source was copied. |
| Native MMQ expert gather and output map | One grouped gather handles each native expert group after waits on its staged slots; identity row destinations are derived from expert bounds instead of a per-run iota buffer | Weight bytes and MMQ arithmetic are unchanged. Grouped/per-expert parity passed; IQ4_XS focused memcheck and racecheck reported zero errors and hazards. A deployed-pack memcheck completed a 511-token prefill and reached verify capture, then timed out without a sanitizer summary; it is incomplete. |
| Shared expert gate/up MMVQ pair | One launch handles two same-format Q8_0 or Q6_K projections over the same Q8_1 inputs; each output uses the existing exact-layout MMVQ row and reduction code | CPU reference and focused GPU parity pass; final-binary deployed-pack greedy check passed 900 tokens across 3 requests. Pair eligibility is restricted to 2–8 columns, exact multi-column mode, and a shared stream; other calls keep the prior launches. One matched development A/B at 450 W used the deployed IQ4_XS pack, profile `c31d790a…`, 7,461 resident slots, CPU share 0.60, PCIe share 0.55, context 262144, int8 KV, spec 4, chunk 32768, seed 1: 4096-token prefill 2777.34→2775.68 ms; decode conversion 152.396→153.537 ms, struct 232.277→234.923 ms, prose 152.182→152.530 ms; struct verify window 17.197→17.003 ms and verify 14.096→13.905 ms (58.15→58.81 tokens/s). This is one development pair with mixed small changes; it does not establish a general speedup. Full-model memcheck is incomplete. BF16 quality comparison is pending because a usable BF16 reference run was unavailable. |
| Decode CPU/PCIe miss split (`ADAMANT_PCIE_BALANCE=1`) | The per-layer fit changes the fixed 1.85 factor to a linear pool-rate factor from 1.85 at 30 GB/s to 0.8 at 12 GB/s; the rounded PCIe share cap rises from 0.60 to 0.95 | Scheduling changes which expert misses run on CPU versus GPU. Expert arithmetic is unchanged, but accumulation order and output numerics may change. BF16 quality validation and Ada performance measurements are pending; no quality or speed claim is made. |

### 0.3.1 paths

- **Mixed gate/up layers** (`experts.layout` v7: UD-IQ1_S layer 18 is IQ2_S gate with IQ2_XXS up). Each half is decoded in its
  own format by the same row code; the decode glue and the persistent peer kernel have mixed builds, the MMQ prompt slot is
  padded to whole blocks of both types, and the CPU tier runs each half through its type's row kernel. Intended bitwise-equal
  to the uniform kernels; `mixed_gu_parity` passes bitwise on sm_89.
- **Peer prompt share** (`prefill::PeerShare`). The second card computes its experts' prompt rows from staged group buffers
  with the same MMQ formats and the same q8_1 activations the main card writes, then returns the rows. Intended bitwise-equal
  to the main card's rows; upstream's `peer_share_parity` checks the gathered bytes. `peer_share_parity` and
  `peer_experts_parity` need two GPUs and skip on one; not measured on Ada. The FP4 streamed-chunk fallback is not
  carried, so chunks at or above `stream_all_min()` stay on the primary.
- **Glue-path formats** (Q5_K/Q6_K gate/up rows, IQ4_XS gate/up rows, (IQ3_S|IQ4_XS)/Q8_0 pairs). Same row dots and
  accumulation order, fused launches only; `dec_moe_parity --kq` and `native_grouped_parity --glue` pass bitwise on sm_89.
- **Batch K/V streaming** (`kv_stream`'s segment resolve, `--kv-resident` with `--batch`). Same rows through a segment
  cursor; `kv_stream_parity` passes on sm_89.

On the deployed IQ4_XS pack, 64 greedy tokens (prose ids, int8 KV, expert cache 700, swaps 0, one RTX 4090 at 450 W) are
identical between the pre-merge build and this one.

## Prompt memory and peer execution

Integer MMQ sizes intermediate buffers for all routed rows. Large NVFP4 prompt
chunks can therefore require substantially more scratch memory than the native
FP4 implementation; automatic fitting may select a smaller chunk. Validate actual
allocation sizes and long prompts rather than extrapolating from short fixtures.
Only routed-only prompt chunks are shared with the peer; chunks at or above
`stream_all_min()` stay on the primary. Both peer-exclusive streaming and ordinary
peer placement require separate coverage on a second card.

Prompt splitting retains its existing NVFP4 pack-eligibility check using weight
metadata, independently of the removed execution API. Its inherited cost model
and chunk thresholds have not been calibrated for integer MMQ on Ada; neither
split correctness nor its performance benefit has been established.

## Required evidence

The [contribution requirements](../../CONTRIBUTING.md) apply, in particular the
parity test every new or changed kernel needs. Existing kernel and prompt-path
parity tests must pass against the current reference kernels and independent CPU
references, including non-finite output rejection, model geometry, window widths,
and token positions.

Memory, race, initialization, and synchronization checks are required for changed
copy and synchronization paths. Resource and graph-capture behavior must be
verified on the target GPU, not inferred from a successful host test.

The completed port requires decode-path PPL/KLD and top-1 agreement against the
BF16 reference ([method](quality.md#the-bf16-reference)), plus prefill/long-context and
MTP on/off checks. Report the exact
model and fixture identities, pinned expert placement, reference provenance,
configuration, and enforced GPU power limit with results. Do not treat the
short quality fixture as coverage of every prompt path.

The gate is not complete. Kernel parity and memory, race, initialization and
synchronization checks pass on sm_89; end-to-end quality results and performance
claims have not been established. The development measurements taken so far, with
their power limit and configuration, are in the [README](../../README.md#measured-on-ada).

## Experimental single-token CPU pipeline

`--fuckit` lets workers pack each completed block of 32 gate/up outputs with the existing Q8_0 activation converter. An eligible AVX2 IQ4_NL down projection can begin with 16 blocks while the final four are still being produced. The eight accumulator lanes and block order are preserved. The path requires 2,560 × 640 geometry, single-token jobs and no live expert adapter operations. Other jobs keep the ordinary schedule.

Compare `pool_native_test --bench` and pinned-placement greedy decode with the flag off and on. Record worker wait and p95 latency at the same power limit. End-to-end measurements are pending.

## Experimental prompt staging

On one GPU with `--serve --spec 0`, without batching or vision, two independent options change the expert staging buffers.

- `--pair-prefill` shares one streamed expert pass across adjacent large chunks on the fully fused native Flash-Next path. It reserves separate residuals and attention steps. Pairing requires space, fewer planned passes and no checkpoint at the intermediate boundary. Chunk sizes and normalization fusion can change rounding.
- `--lend-head` uses part of the output projection allocation for staging on eligible prompt segments of at least 8,192 tokens. It keeps a pinned host copy of the actual loaded head, including any merged updates, and restores the original bytes before decode. This reduces the number of borrowed expert slots at the cost of host RAM and a restore transfer.

GPU checks are pending. Compare long prompts with each option separately and together, including checkpoint resume and cancellation. Measure streamed bytes, prefill time, peak RAM and VRAM at a fixed power limit. Check greedy identity for head lending at fixed chunk sizes and BF16-reference PPL/KLD plus long-context output for pairing.

## Experimental merged expert placement

`--exclusive-merged` requires `--lora`, a nonzero scale, `--lora-merge` and `--expert-profile`. It keeps private merged experts in GPU slots or host RAM. Startup stages device-only experts one layer at a time and disconnects the unmerged pack as an expert source. The existing merge is lossy. Placement changes copy those same bytes without any additional quantization.

Prompt loans and KV growth need temporary RAM to preserve displaced experts. Insufficient space can fail a request. A failed device restore can stop the engine. Compare with ordinary merging at the same placement, checking greedy output across repeated loans, cache hits, adaptive swaps and KV shrink/regrowth. Peak memory, transfer costs and GPU parity are pending.

## DeepSeek-V4.1-Flash

[Conversion and launch](../model-file.md#deepseek-v41-flash-1214) preserve the source expert and Engram blocks.
The host expands selected Engram rows to FP32 for both prefill and decode. Q8_0 uses an FP16 scale and 32 signed
bytes per block. Scaled MXFP8 uses one E8M0 scale and 32 E4M3 values. The two layouts require separate decoders.
`--kv fp8` uses FP8 for window rows and FP4 for compressed latents and index keys. `--kv fp16` stores all three
in FP16. These choices and the division of expert work between CPU and GPU can change rounding.

The attention index key projection uses a single block with shared memory. Prefill is capped at 2,048 tokens
per chunk through 24 GiB of device memory and 4,096 through 32 GiB. Larger cards can use up to 16,384.
The planner reduces the chunk further when memory is tight.

Prompts above 1,024 tokens can use a larger chunk when space permits. The short-chunk path reads
selected file experts while computing resident experts, then combines the results in router slot order.
Startup read-ahead stops at the first prefill. Cards whose maximum chunk never uses the long-chunk read
ring can use that RAM for expert weights instead. The quantization and router are unchanged. Regrouping experts can change
the matrix tile width. This, chunk size and placement can affect rounding and greedy output.

A development comparison on an RTX 4090 at 360 W used UD-IQ1_M, Q8_0 Engram, FP8 KV, 131,072 context,
no prompt cache and no speculation. With placement frozen at 34 GPU and 286 RAM experts per layer,
prefill fell from 5.84 to 4.08 s for 512 tokens and from 16.64 to 6.95 s for 1,536 tokens. The first
48-token sample changed little (3.25 to 3.14 s). These are single runs sensitive to file cache state.

At that placement, 10 of 12 greedy continuations matched the previous build. Both optimized builds
matched on all 12. With automatic placement, two of four repeated prompts changed wording. The arithmetic
and log retrieval answers matched. All 13 DeepSeek GPU parity tests passed on the RTX 4090 at 360 W.
CPU row tests matched Q8_0 and scaled MXFP8 references exactly. Decode PPL and KLD against BF16 remain
unmeasured.

With automatic placement on the same RTX 4090 at 360 W, the RAM tier grew from 286 to 293 experts
per layer and the file tier fell from 64 to 57. In one development run per build, `basalt-bench -p 512,1536,4096`
read 507, 1,470 and 3,878 tokens in order. Prefill times fell from 20.29 to 8.66 s on the first request,
15.70 to 6.02 s on the second and 21.85 to 13.50 s on the third. The benchmark varies four prefix tokens.

The optional spill cache copies expert blobs byte for byte. Learned placement counts routed rows,
including repeated expert IDs across a verification window, without modifying router decisions.
Loading the counts can change which device computes a product and therefore the rounding. Use
`--no-expert-learning` to isolate this effect in comparisons. See [expert placement](../model-file.md#deepseek-expert-placement).

In a development check on an RTX 4090 at 360 W with UD-IQ2_XXS, Q8_0 Engram and 131,072 context,
direct reads into staging and copies from mapped cache files produced identical greedy outputs across
eight requests (278 generated tokens). Both used the shipped order with 27 GPU, 246 RAM and 111 file
experts per layer. The counters recorded all 17,112 selections per layer. This checks collection and
cache reads. The effect of learned placement on new prompts remains unmeasured.

The [DeepSeek performance experiments](../models/deepseek41-performance.md) preserve expert IDs,
router weights and packed formats for a given router input. `--expert-retention` changes which
products run on the CPU and GPU. `--prefill-chunk-limit` can change placement, batch width and the
order of floating-point operations. Both can change rounding and generated tokens. `--expert-prefetch`
only hints at mapped file reads during single-session, single-token decode. It has no arithmetic
effect at fixed placement. Greedy parity, performance and BF16 comparisons are pending.

## Qwen3.8 Flash IQ3_S 8-bit cache comparison

Development comparison on one RTX 4090 at **360 W**, Ryzen 9 5950X, GSQ-RCO IQ3_S, revision `4d93f3762`.
The control used `--kv int8`. Two isolated builds replaced that path with scaled E4M3FN or rotated INT8.
Both experiments were confined to the benchmark binaries. All three store one FP16 scale per 64 codes, using the group's absolute
maximum divided by 127 for INT8 or 448 for FP8. ConvRot applies four tensor factors of
`(J − 2I)/2` to each 256-wide Q, K and V, then inverse-rotates the attention output before gating. It also splits the fused decode operations.

Each process started with the stock expert profile, `--spec 0 --expert-cache 5750 --max-context 131072`,
six prompt checkpoints and no conversation parking. A short warmup preceded the ascending sweep.
Read rates count fresh tokens on the first pass. Decode rates divide total generated tokens by total
decode time across seeds 428–430 (512 tokens each). The longest prompt reused 2,675 tokens on entry.

| RTX 4090 · 360 W | INT8 | FP8 | INT8 ConvRot |
| --- | ---: | ---: | ---: |
| 4,096 · read / decode (t/s) | 2781 / 98.21 | 2802 / 99.70 | 2782 / 97.56 |
| 81,530 · read / decode (t/s) | 6593 / 96.58 | 6590 / 96.36 | 6538 / 93.78 |
| 130,552 · read / decode (t/s) | 6812 / 93.20 | 6804 / 92.69 | 6741 / 90.74 |
| 130,552 · mean repeat read (ms) | 85.1 | 83.8 | 86.2 |
| Minimum sampled free VRAM (MiB) | 2246 | 2246 | 2250 |
| Gaussian inputs · relative RMS | 0.00830 | 0.03657 | 0.00852 |
| Channel outliers · relative RMS | 0.05146 | 0.02452 | 0.01114 |

All three kept 7,492 expert slots and reused 130,545 tokens on repeat. K/V codes and scales alone cost
1,584 MiB at capacity. Sampling and adaptive placement vary, so small differences are inconclusive.
The last two rows measure CPU attention output error relative to FP32 over eight trials of eight queries and
512 keys. The stress case multiplies one K and V channel per group by 16. These synthetic errors cannot rank
prose quality. A matching BF16 base was unavailable for the [quality gate](quality.md).

At **360 W**, step append and gather matched the CPU reference for scales, codes and gathered values.
The rotation differed by at most 4.77e-7 from its CPU reference. Over 1,000 launches with two 256-wide heads,
CUDA events averaged 2.08 / 2.78 µs for INT8 append / gather, 2.11 / 2.77 µs for FP8 and 2.35 µs for rotation.
The full runs give no speed or capacity reason to switch from native INT8 for long prompts.
