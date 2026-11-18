# KAT stage 5: native prefill for `qwen3_5_moe` (design)

Date 2026-11-18, branch `research/n35-kat-oracle`, HEAD b5728ce9. Parent: `2026-11-16_q36_kat_engine_family.md`
(stage 5, lines 50-57), sibling: `2026-11-17_kat_stage4_native_decode.md`. Next: `2026-11-18_kat_stage6_snapshots_reuse_cancel.md`.

**Review owed.** This is a design only: no engine code, no build, no GPU run was made for it. The plan review
(`codex-review --plan`) is still owed before any package starts. The AI panel was not consulted: the `ai-chat` server
refused the connection (ECONNREFUSED) and network use was out of scope for this task.

Labels: [measured] = read from a result file or computed here from a recorded trace; [calc] = bytes, counts, or
arithmetic on the header and the code; [estimate] = a time that rests on a rate not yet measured on this model
(`tools/carthage_cost/moe.py` RATES: launch 6 us and sync 20 us are estimates, `gpu_macs` 1.75e12 is one fit on the
30B, `dram_gbs` 17.37 is the 30B's expert shape).

## 0. What the design rests on (read on this tree)

| Fact | Where | Label |
|---|---|---|
| A prefill is cut into pieces of `chunk = min(chunk, max_rows_)` rows, relative to `lens_` or at absolute multiples (`align`) | `native/engine_forward.cu:1185-1262` | code |
| The C ABI builds every engine with `max_rows_ = FRESH_CHUNK = 512` and prefills fresh prompts at 512 | `native/capi_dense.cpp:27`, `:85`, `:139` | code |
| A piece below `moe_batch_min_ = 48` rows runs its MoE block in sub-chunks of `MOE_ROWS = 16`, one stream sync each | `native/engine.h:476`, `native/engine_internal.h:276`, `native/engine_moe.cu:32-70` | code |
| A piece of 48 rows or more takes `moe_block_batch`; `ring_start` queues every expert of every layer that is not resident in the NE1 cache, whatever the routing | `native/engine_moe.cu:475`, `:517-640` | code |
| Consecutive batched pieces run as groups of up to `share_ = 3` on one expert stream; the stop flag is read between groups | `native/engine.h:510`, `native/engine_forward.cu:1221-1229` | code |
| No cache promotion happens in a batched pass; `ne1_plan` counts one-row calls only | `native/engine_moe.cu:318-364` | code |
| Projections take the row-wise GEMV kernels up to 16 rows and the GEMM above | `tools/carthage_cost/moe.py:229-262`, dispatch `mixer.deltanet` | code |
| Tiny model, 20-row pass: 110 launches, 1 event sync, 7 stream syncs, equal to the model | `research/n5/results/n35/p11/README.md` | [measured] |
| Real file, 20-row pass against one-row passes: logits differ by 0.088 to 0.266 of the largest logit; 8 of 8 tokens equal; smallest margin 0.013; the same eight experts on 6 of 20 rows at the worst layer | same, G540 / G554 | [measured] |
| Level B, five tasks, serve mode (chunk 512, 50 prefills, largest 1,301 rows): pooled delta-NLL +0.0026 nats, upper 95% bound +0.0107 against a gate of 0.05, top-1 99.14% on 7,766 output tokens | same, commit b5728ce9 | [measured] |
| Task `unique`, serve mode against rows mode: +0.0092 against +0.0009 nats; one token at +2.47 nats | same | [measured] |
| Device memory 1,888 MiB with no resident block (model: 1,856, +1.7%); 3,578 MiB with 1,348 blocks | same | [measured] |
| Expert stream rate 6.32 GB/s (PCIe 3.0 x8, 30B, 512-row pass) | `tools/carthage_cost/moe.py:56-72` | [measured], other model |

**Correction to the task statement and to the stage 4 plan.** Both describe prefill as "at most 16 rows per chunk".
That cap is not in the engine: `prefill_rows` accepts any chunk up to `max_rows_`, the server path uses 512, and the
Level B serve row ran prefills of up to 1,301 rows through the batched path. Only `chunk <= 16` keeps every kernel
row-wise (`native/engine.h:175-183`). Stage 5 therefore certifies a path that already runs; it does not create one.

### 0.1 Routing of real prompts [measured]

Computed for this plan from `research/n5/results/n35/route/routes10.npz` (float oracle, 10 E2E-2 conversations,
30,813 rows, 40 layers): distinct experts a layer touches in a window of K consecutive rows.

| K rows | 2 | 3 | 5 | 9 | 16 | 48 | 64 | 128 | 256 | 512 | 1,024 | 1,536 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| touched per layer, mean [measured] | 14.0 | 19.2 | 28.2 | 43.1 | 62.8 | 115.5 | 131.7 | 170.2 | 204.2 | 228.7 | 244.2 | 250.8 |
| uniform model 256(1 - (31/32)^K) [calc] | 15.8 | 23.3 | 37.6 | 63.6 | 102.0 | 200.2 | 222.4 | 251.6 | 255.9 | 256 | 256 | 256 |
| share of 256 | 5.5% | 7.5% | 11% | 17% | 25% | 45% | 51% | 66% | 80% | 89% | 95% | 98% |

The uniform model (G460) overstates the touched set by 38% at 16 rows and 12% at 512. The measured row replaces it in
every prediction below. The routes are the oracle's, not the engine's: routing is chaotic (G491), so the engine's own
counts can differ by a few experts per layer; the queue of section 6 checks it.

## 1. Inventory

| Block | State | Where |
|---|---|---|
| Piece cutting, groups, stop between groups | reused as is | `native/engine_forward.cu:1185-1262` |
| Batched expert path, ring, stage slots, NE1 read of resident blocks | reused as is | `native/engine_moe.cu:475-640` |
| Row path 2..16 rows (`moe.rows_hg1`), sub-chunks (`moe.subchunk16`) | reused as is | `native/engine_moe.cu:32-70` |
| DeltaNet mixer above 16 rows (three projections, each its own launch) | reused as is | dispatch `mixer.deltanet` |
| Cost model of a batched pass | to generalise: not layer-typed (section 7, F1) | `tools/carthage_cost/moe.py:285-301` |
| `share_ = 3`, `moe_batch_min_ = 48`, `FRESH_CHUNK = 512` | imposed constants for this family: to derive (P3) | `native/engine.h:510`, `:476`, `native/capi_dense.cpp:27` |
| Routed-only expert stream for 256 experts | new, optional (P5) | G356 a |
| Row-invariance record in dispatch.json (review M1 of the parent plan) | new (P2) | `research/n5/dispatch.json` |

Silent-failure traps:
1. `Engine::expert_fit` refuses after any pass has run (`native/engine_load.cu:1019-1032`). Every byte of prefill
   scratch must be allocated before the fit, so the pass size is fixed at load and cannot adapt later.
2. The cost model's batched branch counts attention work on all 40 layers and no DeltaNet work (F1). Uncorrected, it
   predicts a 24,576-row prefill 3.4x too slow in its attention term.
3. A batched pass streams about 17.1 GB whatever its rows (40 x 256 x 1,671,168 B, less resident blocks) [calc]. A
   48-row piece pays the same 2.4 to 2.7 s as a 512-row piece [estimate]. The threshold of 48 was set on a model with
   128 experts.
4. Prefill rows give the adaptive cache no heat (`ne1_plan`): after a long prefill the cache still holds the previous
   conversation's blocks.

## 2. Numerics

| Choice | Tier against what | Evidence | Consequence |
|---|---|---|---|
| Pass of 1..16 rows | byte_identical with one-row passes | parent plan G432; dispatch `moe.rows` | the reference arm |
| Pass above 16 rows (GEMM, one accumulator) | reassociation against row-wise | G540, G554 [measured] | needs the quality gate of section 5 |
| Batched MoE path (>= `moe_batch_min_`) against sub-chunks | reassociation | dispatch `moe.batch_path` ("unverified") | the threshold is a numerics choice |
| Pass size R (512 against 2,048) | reassociation | G363: digests differ [measured], 30B | R is a numerics choice |
| Group size (pieces per stream) | byte_identical | `tests/test_moe_shared_stream.py`, dispatch `moe.share_stream` | free to derive for speed |
| Routed-only stream, stream order | byte_identical [calc]: the same experts read the same bytes | to be tested (P5) | free to derive for speed |

**Reproducibility rule (exact greedy).** R and the batch threshold change tokens, so each is a pure function of
stable inputs: the GPU's properties (cudaprops), the model header, `max_len`, the VRAM cap and the recorded hwtune
rates. Neither may read the cache's contents, free memory at request time, or the previous request. Both are written
to the load log and to the reuse key of stage 6. The group size is byte_identical and may follow anything.

**Canonical form of a prompt.** The certified result for a prompt of n rows is the fresh prefill: pieces
[jR, min(n, (j+1)R)), j = 0, 1, ... A fresh prefill starts at `lens_ = 0`, so relative and absolute cuts coincide.
Every full piece holds the same rows for every prompt that shares them, so the state after row mR is the same in all
of them. That is the only property stage 6 needs from stage 5, and it is gated here (test T3).

## 3. Decisions

### D1. Batched prefill is kept as the serving path; the 16-row path is the reference arm

| Path | Rows/s | 4,096 rows | 24,576 rows | Label |
|---|---|---|---|---|
| 16-row passes, no cache hit | 59 | 69 s | 415 s | [estimate] |
| 16-row passes, 43% of expert bytes resident | 89 | 46 s | 278 s | [estimate] |
| Batched, R = 512, groups of 2 | 334 / 288 | 12.3 s | 85.4 s | [estimate] |

Derivation of one 16-row pass [calc bytes, estimate time]: 40 layers x 62.8 touched experts x 1,671,168 B = 4.20 GB
of expert weights; at 17.37 GB/s on the CPU that is 0.24 s, plus 934 launches, 40 syncs and 3.9e10
multiply-accumulates. The batched path is 3.8x to 5.6x faster on a cold prompt, and the Level B row already holds its
gate at chunk 512. Evidence decides for the batched path; the 16-row path stays as the diagnostic
(`CARTHAGE_DENSE_PREFILL_CHUNK=16`) and as the reference arm of the gate.

### D2. Pass size R: derived, 512 predicted, 1,024 the candidate the queue times

Per piece [calc counts, estimate times]: launches = 40 x (4 + 14 x touched(R)) + 520 for the mixers and norms;
work = launches x 6 us + R x 1.39 ms (2.43e9 multiply-accumulates per row over 10 attention, 30 DeltaNet and 40 MoE
layers at 1.75e12 per second) + the attention's scores over the 10 attention layers.

| R | launches per piece | work per piece, position 0 | group g* | 4,096 rows | 24,576 rows | scratch against R = 512 |
|---|---|---|---|---|---|---|
| 128 | 95,992 | 0.75 s | 4 | 24.5 s | 158.9 s | -54 MiB |
| 256 | 115,032 | 1.05 s | 3 | 18.5 s | 114.6 s | -36 MiB |
| 512 | 128,752 | 1.49 s | 2 | 12.3 s | 85.4 s | 0 |
| 1,024 | 137,432 | 2.27 s | 2 | 9.4 s | 68.1 s | +72 MiB [calc, extrapolated] |
| 2,048 | 142,360 | 3.80 s | 1 | 7.8 s | 58.6 s | +216 MiB [calc, extrapolated] |

All times [estimate]. Scratch is `allocations(rows=R)` in `tools/carthage_cost/moe.py` [calc]: 0.141 MiB per row
(256 -> 512 rows adds 36 MiB), and one block of the expert cache is 1.594 MiB, so R = 1,024 displaces 45 blocks and
R = 2,048 displaces 135 of the 1,018 that fit at 24,576 rows. `ne1_fit` at cap 3,536 MiB gives 1,018 blocks at
R = 512 and 1,076 at R = 16 (24,576 context); 1,276 and 1,333 at 4,096 [calc].

The rule: R = the candidate that minimises predicted seconds for the recorded reference workload (one cold prefill
of the prefix, then the turn profile of the E2E-2 traces: 1,238 prefix rows, 208 to 925 input rows and 286 to 3,539
output rows per conversation [measured, `route/summary10.json`]), where decode pays for displaced blocks through the
hit curve of stage 4's trace. On that workload the cold prefill is 1,238 rows (3 pieces) and the rest is tails and
decode, so a larger R buys under 1 s per conversation and costs blocks on every token: R = 512 is the predicted
choice. For a 24,576-row cold prompt R = 1,024 saves 17 s [estimate]. The launch cost per expert is the reason, and
it is an estimate (6 us), so the queue times R = 512 and R = 1,024 on one 4,096-row prompt (section 6, step 5). A
change of R needs the gate of section 5 on the new R. Until then R stays 512, the value the Level B row measured.

### D3. Group size g: derived, byte_identical

g = ceil(stream seconds / work seconds of one piece), the smallest group whose work covers its stream. With 1,018
resident blocks the stream is (10,240 - 1,018) x 1,671,168 B / 6.32 GB/s = 2.44 s [estimate]; at R = 512 the work is
1.49 s, so g = 2. A third piece adds no speed once the group is work-bound and costs 11 MiB of piece buffers
(`allocations(share=3)` against `share=2`: 22 MiB for two extra pieces at R = 512 [calc]), about 7 blocks. The
imposed 3 (`native/engine.h:510`, H32) becomes this formula at load, from the hwtune rates. Checked by a timed A/B
of share 1 / 2 / 3 (byte_identical, so timing only).

### D4. Batch threshold: derived, a numerics choice, default unchanged until its gate

A piece of r rows costs r / 59 to r / 89 s on the row path and at least the stream on the batched path. The two are
equal near r = 144 (no cache hits) to 217 rows (43% resident) [estimate], not 48. With the routed-only stream of P5
the batched cost of a short piece falls (45% of the stream at 48 rows, 66% at 128 [measured routes]), which moves the
crossover down again. Because the threshold selects between two reassociation classes, it is fixed at load from the
recorded rates with the cache-hit term set to zero (a stable input), recorded in dispatch.json, and changed only
with the gate of section 5. The queue measures the crossover (step 4): passes of 48, 96, 144 and 192 rows on both
paths.

### D5. Expert copies inside a group: next use is already optimal, and the prediction is 24x below LRU

Inside a group the routes of every piece are known for a layer before its experts run, and `moe_block_batch` buckets
the rows per expert. Each touched expert that is not resident is therefore copied exactly once per layer and group,
which is the minimum any eviction rule can reach (farthest next use, with the whole future of the layer known). No
cache eviction happens during the pass. An LRU cache driven row by row copies 258 MiB per token (G490 [measured],
cache of 1,069 blocks); farthest next use on single rows gives 139 MiB.

| Prefill of 4,096 rows | Copies | Label |
|---|---|---|
| LRU, row by row (258 MiB per row) | 1,032 GiB | [calc from measured] |
| Farthest next use, row by row (139 MiB per row) | 556 GiB | [calc from measured] |
| Groups of 2 x 512 rows, every non-resident expert streamed (today) | 4 groups x 15.4 GB = 57.4 GiB | [calc] |
| Same, routed experts only (95% touched at 1,024 rows) | 54.5 GiB | [calc from measured routes] |

The parent plan's gate ("expert copies per group against LRU, predicted from stage 4's traces within 15%") is met
by counting, per group, 40 x (touched - touched and resident) x 1,671,168 B from the engine's own route dump and
comparing with the table of 0.1; the copy counter already exists in the ring. The routed-only stream saves 2% of the
bytes on a 1,536-row group, 11% on one 512-row piece, 34% at 128 rows and 55% at 48 rows [calc from measured]: it
pays on the per-turn tail, not on the cold prompt. That is why P5 is ordered last and is conditional on step 4.

### D6. Quality above 16 rows: its own gate, stated here before the run

Needed, for three reasons [measured]: the one-row and 20-row forms pick the same eight experts on 6 of 20 rows at the
worst layer; the smallest token margin seen is 0.013 against logit differences up to 0.266; and one task shows a
token at +2.47 nats in serve mode. The five-task row passes (+0.0107 upper bound against 0.05), but it pools 7,766
tokens and cannot see the tokens right after a prefill (G555). The gate, fixed before its run:

1. **Pooled:** delta-NLL against the oracle, serve mode at the shipped R and threshold, upper 95% bound <= 0.05 nats
   on the five Level B tasks. (Holds today for R = 512 [measured]; rerun only if R, the threshold or a kernel changes.)
2. **First of turn:** the same statistic on the first 8 output tokens after each prefill (50 prefills, 400 tokens),
   upper 95% bound <= 0.05 nats, reported beside the rows arm on the same tokens.
3. **Paired:** serve minus rows on the same tokens of all five tasks, reported with its interval; no threshold of its
   own, because no measurement yet says what difference costs a task. The arbiter is the E2E-2 row of stage 7.
4. **Determinism:** two runs of the serve arm give the same token ids and the same state digest (`kv_digest`).

A failure of 1 or 2 falls back to chunk 16 for the failing range only if a rule on stable inputs can express it
(for example "the last piece of a prompt runs row-wise"); the fallback is then a dispatch entry with its own gate.

## 4. Work packages

### P1. Cost model: a layer-typed batched pass and the TTFT function (CPU only, S)
- **Files:** `tools/carthage_cost/moe.py`, `tests/test_carthage_cost_moe.py`.
- **Change:** in `prefill_pass`'s batched branch, mixer work and launches by layer type (10 attention, 30 DeltaNet),
  attention scores on attention layers only, the mixer and norm launches added, `touched` defaulting to a recorded
  table (section 0.1) instead of the bound. A `prefill(n, R, g, resident)` function returning the group list with
  bytes, launches, syncs and seconds.
- **Tests first:** (a) the tiny model's 20-row and 64-row passes equal the engine's counters, launch for launch;
  mutant: drop the DeltaNet term. (b) attention work scales with 10 layers, not 40; mutant: `L` for `attn_layers`.
  (c) `prefill()` of 4,096 rows returns 4 groups at g = 2 and the byte totals of D5.
- **Dispatch / VRAM:** none. **Prediction:** this package is the prediction. **Tier:** none (no engine change).

### P2. Canonical cuts and the row-invariance record (engine tests, S)
- **Files:** `tests/test_q35_prefill.py` (new), `research/n5/dispatch.json`, `tests/test_dispatch_table.py` data.
- **Tests first** (tiny model, plus the wider fixture of G545 where GEMV and GEMM round differently):
  - T1: prefill of n rows at chunk 16 then decode equals decode-only, tokens and `kv_digest`, for n split into 1, 2
    and 5 passes at odd cuts (G432). Mutant: the conv window not carried across a cut.
  - T2: prefill at R then decode equals itself across runs and across group sizes 1, 2, 3 (digest and tokens).
    Mutant: a piece buffer not switched in a group (G543, engine side).
  - T3: for prompts A and B sharing their first mR rows, the state digest after row mR is equal; and
    `prefill(A[0:mR])` then `prefill(A[mR:n], align=true)` equals the fresh prefill of A. Mutant: relative cuts on
    the continuation.
  - T4: a continuation cut off the grid changes the digest on the wide fixture (the test proves it can see a
    reassociation). Mutant: none; this is the detector's own control.
  - T5: launches and syncs of 2-, 3-, 5-, 9-, 20-, 64- and 512-row passes equal P1's model (G504's counts).
- **Dispatch:** each prefill entry the family takes (`mixer.deltanet`, `mixer.attention`, `moe.batch_path`,
  `moe.subchunk16`, `moe.rows_hg1`, `chunking.dense.prefill_chunk`) gains a note stating whether a row's result
  depends on the other rows of its pass, with the test that shows it. `moe.batch_path` loses "unverified".
- **Prediction [calc]:** no launch, byte or VRAM change; byte_identical with today's tree.

### P3. Derived R, g and threshold at load (engine, M)
- **Files:** `native/engine_load.cu`, `native/engine.h`, `native/capi_dense.cpp` (the chunk passed to the engine),
  `tools/carthage_cost/moe.py` (the same formulas, so the model and the engine cannot drift), `tools/hwtune` record.
- **Change:** R, g and the threshold come from one function of (cudaprops, header, `max_len`, cap, hwtune rates);
  the environment variables stay as overrides and are logged. The load log prints the three values and the formula
  inputs. No request-time input.
- **Tests first:** (a) the function is pure: same inputs, same outputs, on two processes; mutant: read free memory.
  (b) the engine's values equal the Python model's for three header shapes; mutant: change a rate in one place.
  (c) `expert_fit` after the derivation equals `ne1_fit(rows=R, share=g)`; mutant: scratch sized by 512.
- **Dispatch:** `moe.share_stream` (predicate: derived g), `moe.batch_path` (derived threshold),
  `chunking.dense.prefill_chunk` (derived R for this family) in the same commit.
- **VRAM [calc]:** g = 2 instead of 3 at R = 512 frees 11 MiB (7 blocks). R and threshold unchanged by default.
- **Prediction:** g = 2 is byte_identical and within noise of g = 3 on time [estimate]; a miss above 15% means the
  stream or launch rate is wrong and the rates are recalibrated before the value ships.

### P4. The gate and the timed trace (GPU, one queue, section 6)

### P5. Routed-only stream (engine, M, conditional)
- **Condition:** step 4 of the queue shows a single piece below 512 rows is stream-bound.
- **Files:** `native/engine_moe.cu` (`ring_start`, `ring_issue`), `tools/carthage_cost/moe.py`.
- **Change:** the group's pieces are routed for a layer first; only touched, non-resident experts are queued, in
  ascending expert order (the order the buckets run). The stream no longer runs ahead of the layer being computed.
- **Tests first:** tokens and digests equal with the option on and off (streamed, a two-slot ring, adaptive cache);
  the copy counter equals 40 x (touched - resident and touched) per group. Mutant: an expert touched only by the
  second piece of a group is not queued.
- **Dispatch:** a new entry `moe.stream_routed`, byte_identical against `moe.batch_path`.
- **Prediction [calc bytes, estimate time]:** a 128-row piece streams 66% of 15.4 GB: 1.61 s against 2.44 s; a
  1,536-row group 2% less. Risk: losing the read-ahead across layers costs one copy latency (0.26 ms) per layer.

## 5. Tier 1 spec

`research/n5/tier1/q35-s5.json` (no q35 spec exists in that directory today): build `all`; lint; tests
`tests/test_q35_prefill.py`, `tests/test_carthage_cost_moe.py`, `tests/test_moe_shared_stream.py`,
`tests/test_ne1_adaptive.py`, `tests/test_dispatch_table.py`, `tests/test_dispatch_kernels.py`,
`tests/test_knobs.py`, `tests/test_fixes_register.py`; sanitize on the tiny `qwen3_5_moe` fixture stage 4 uses
(context 128, 2 tokens, memcheck) with one prefill above the batch threshold; the A/B is the group-size row of the
queue, not a Tier 1 stage (the real file takes 51 to 54 s to load [measured]).

## 6. The queue (one, combined with stage 6's)

Preflight: every tool passes its unit tests and a dry run on the real inputs first. Cheap, fail-fast steps first.

| Step | What | Answers | Budget [estimate] |
|---|---|---|---|
| 1 | Load, the derived R / g / threshold printed, device memory against `allocations` | VRAM within 15% | 1 min |
| 2 | Determinism: one 1,301-row prompt twice, tokens and digest | gate D6.4 | 1 min |
| 3 | Pass times at 2, 3, 5, 9 and 16 rows (G504) | row-path rate, 59 to 89 rows/s predicted | 2 min |
| 4 | Pass times at 48, 96, 144, 192, 256, 512 rows on both paths; the copy counter and route dump per group | D4 crossover; D5 within 15%; whether P5 runs | 4 min |
| 5 | 4,096-row cold prefill at g = 1, 2, 3 (interleaved), then R = 1,024 once | D2, D3; 12.3 s predicted at g = 2 | 5 min |
| 6 | 24,576-row cold prefill once, per-group stamps | 85.4 s predicted; the attention term | 3 min |
| 7 | Stage 6's steps (restore, fork, cancel, disk prefix) | see that plan | 6 min |
| 8 | Level B five tasks, serve and rows arms, first-of-turn subset (accuracy only; CPU work may run) | gates D6.1 to D6.3 | as the p11 row |

Steps 1 to 7 are timed rows: the host stays quiet. Nothing here re-measures the Level B serve row at R = 512 unless
a kernel or R changed since b5728ce9.

## 7. Findings for the register (not written to FIXES.md by this task)

- F1. `tools/carthage_cost/moe.py:299-300`: the batched branch of `prefill_pass` uses attention projection sizes and
  attention scores on all `L` layers. For KAT 30 of 40 layers are DeltaNet: attention scores are over-counted 4x and
  the DeltaNet projections (8,192 + 4,096 wide) under-counted. It also omits the mixer and norm launches (`:296`).
- F2. `tools/carthage_cost/moe.py:265-276`: `touched` defaults to the bound min(E, rows x k). Measured on KAT routes it
  is 62.8 of 128 at 16 rows and 228.7 of 256 at 512; the row path's DRAM bytes are over-predicted 2x.
- F3. `native/engine.h:476` (`moe_batch_min_ = 48`): set on a 128-expert model. For 256 experts the predicted
  crossover is 144 to 217 rows; between 48 and the crossover a piece pays the full 15.4 to 17.1 GB stream.
- F4. `native/engine.h:510` (`share_ = 3`) and `native/capi_dense.cpp:27` (`FRESH_CHUNK = 512`): imposed for this
  family; the derived group is 2 at R = 512.
- F5. `native/engine_moe.cu:475` (`ring_start`): every non-resident expert of every layer is queued per group
  (G356 a restated for 256 experts: 17.1 GB per group, 15.4 GB with 1,018 resident blocks).
- F6. `native/engine_moe.cu:318-345` (`ne1_plan`): prefill rows give the adaptive cache no heat, so the first decoded
  tokens after a long prefill run on a cache warmed by the previous conversation.
- F7. Stage 4 plan and the task statement: "prefill chunks capped at 16 rows" is not enforced
  (`native/engine_forward.cu:1185-1262`); the served path is 512-row pieces.
- F8. `research/n5/dispatch.json` `moe.batch_path`: `numerics_evidence` is "unverified" on a path the KAT serve row
  takes on every prefill of 48 rows or more.
- F9. The launch cost per touched expert (14 launches, 128,752 per 512-row piece [calc]) is half of a piece's
  predicted work. One grouped launch per layer for all experts would remove it; no row found for this family.
- F10. `research/n5/tier1/`: no `q35-*` spec exists, although packages P6 to P11 were validated.

## 8. Risks, order, parallel work

- The 6 us launch and the 1.75e12 work rate carry every time in this plan. If step 5 misses by more than 15%, the
  rates are refitted from steps 3 to 6 before any derived value ships (the 15% rule).
- A changed threshold or R invalidates stage 6's stored snapshots: both are in the reuse key.
- P3 and stage 6 both edit `native/capi_dense.cpp`; the serving-safety package now in flight edits it too. One
  worktree owns that file at a time.

Order (day 1 of two): P1 and P2's tests in parallel worktrees (P1 touches only `tools/` and its test; P2 only
`tests/` and dispatch.json) -> P3 on the main tree -> Codex review -> Tier 1 -> the queue with stage 6's steps ->
P5 only if step 4 says so. P1, P2's tests and stage 6's P1 (engine snapshot block, different files) can be written
at the same time; the GPU is needed only for the tiny-model tests under the lock and for the one queue.

## Review

Owed: `codex-review --plan` on this file; the panel when its server answers. No package starts before it.

## Review round 1 (Codex, 2026-11-18 10:10, plan text only): 12 findings, all accepted; this section overrides the text above
1. **The canonical form is a function of the token prefix alone (P0).** A prompt of n rows is always computed as full
   passes of R rows from row 0 and one tail pass of n mod R rows, however it arrived. When a request extends a prompt
   whose tail was already committed, the engine restores the last multiple of R and replays the tail together with the
   new rows; a tail is never extended in place and decode-written state is never continued by a prefill. Until stage
   6 P1 provides the restore, an extension re-prefills from row 0. Example: 800 rows are 512 + 288 whether sent as
   800 or as 600 then 200. Test T4 becomes a blocking equality test over split schedules, not a detector.
2. **The family plan's gate, exact equality with decode-only, is decided by measurement between two outcomes stated
   here (P0).** G554 already measured that the batched path and the one-row path differ by reassociation. The queue
   runs, at R = 512 and on odd splits: (A) prefill with row-invariant kernels only (batch threshold off): tokens and
   the full state digest must equal 512 one-row steps exactly; its time to first token is recorded. (B) the batched
   path under rule 1 with the quality gate of D6. If A's time to first token is within 15% of B's, A ships and the
   tier is byte_identical. Otherwise B ships as tier reassociation, the family plan's gate text is amended with this
   evidence, and A remains the reference mode behind a knob for tests. Either way a failure of its own gate blocks.
3. **Derived, not listed.** The legal values of R, g and the threshold are generated from kernel tile constraints,
   model dimensions, max_len and the exact memory fit; the objective uses configuration-derived bounds, and recorded
   prompt traces only report, never select. An environment override marks the run non-certified in its record.
4. **Frozen calibration.** Rates come from one versioned hwtune artefact per GPU with a deterministic tie-break and a
   stated margin; its content digest is part of the configuration identity and of stage 6's reuse key; nothing is
   recalibrated at load or after a miss inside a run. A miss above 15% makes a new artefact version, by a commit.
5. **One state digest.** The equality oracle covers every field that can change a later token: recurrent states,
   conv windows and their indices, K and V valid ranges, lengths, position, pending tail. A negative control per
   component perturbs it and must fail the test. Shared with stage 6 (its finding 7).
6. **Queue phases.** Calibration, then a frozen selection, then validation on a cold-loaded engine sized for the
   selection. Any refit restarts memory, equality, quality and timing gates from a new load.
7. **Memory gate.** Peak device high-water at the derived R, g and max_len must be strictly below the cap minus a
   stated runtime reserve, checked before the first pass; initialisation fails by name otherwise. The 15% rule
   stays as the model check only.
8. **Determinism across processes.** The exact gate runs in separate cold processes and after two different cache
   warm-ups, with identical configuration identity.
9. **Threshold edges.** Split equality is tested at threshold - 1, threshold and threshold + 1 rows for every
   candidate before dispatch.json records it.
10. **P5 is measured after it exists:** interleaved on / off rows at 48, 128 and 1,536 rows with copy counts,
    5 repeats, tolerance 15% on its predicted 1.61 s pass, and the full equality gate.
11. **Timing statistics.** Every timed comparison: 1 warm-up, 5 interleaved repeats, the median, and the noise floor
    as the range of the repeats; a prediction passes if the median is within 15%.
12. **D6.3 is a diagnostic,** not a gate. Intervals resample turns, not tokens.

Round 2 is below.

## Review round 2 (Codex, 2026-11-18 11:55, plan text only): 8 findings, all accepted; this section overrides round 1 and the text above

1. **Arm A is defined by kernels, not by one switch.** Arm A runs every row-dependent kernel (the MoE path and every
   GEMM or mixer kernel whose selection depends on the row count) at the shape that gives one-row results, with R kept
   only as the logical snapshot grid. The proof is the dispatch counters: a test asserts no above-16-row variant ran in
   arm A (tests/test_dispatch_kernels.py style, on the tiny model).
2. **R, g and the batch threshold are chosen by a closed rule.** The candidates are enumerated: R in 256, 512, 1,024,
   2,048 (the D3 table), the threshold in 16, 32, 48, 64; g is not a candidate but D3's formula on each R. A candidate
   whose memory fit fails the cap is dropped. Each remaining one is scored by the P1 cost model: predicted cold-prefill
   seconds at the config-derived lengths 4,096 and max_len (24,576), equal weight, plus the decode seconds its
   displaced cache blocks cost over a frozen 2,048-token output (a stated workload bound, recorded in the tier1 spec).
   The lowest score wins; a tie goes to the smaller R, then the smaller threshold. The hwtune A/B may only confirm or
   refuse the winner, never pick another from timing noise; until that A/B runs R stays 512 and the threshold 48.
3. **Stage 5 tests its own faults.** Using the existing CARTHAGE_TEST_FAULT knob, a cancel or a fault is injected before
   routing, mid-group and after the copy-back; after each, a clean request must give the tokens and the full state digest
   of a cold engine, with no outstanding work on any stream.
4. **The memory gate names its reserve and exercises the maximum shape.** The reserve is stated in bytes in the tier1
   spec (the current runtime reserve plus the largest library workspace, measured). Each shippable configuration, P5
   included, is loaded cold and run once at the maximum prompt length, a cancel and an error path; the measured device
   high-water plus the reserve must be strictly below the 4 GB cap.
5. **The split matrix is explicit.** Splits at R-1, R, R+1, threshold-1, threshold, threshold+1 and an odd tail, each also
   as prefill, decode some tokens, then extend; the test checks the final tokens and digest against one-shot prefill and
   the recorded restore and replay counters (so a helper that re-prefills cannot pass).
6. **A/B isolation.** Each arm runs in its own process, cold, with the same prescribed warm-up and request order; arms
   alternate as A B B A (four processes). Quality is scored on fixed teacher-forced target tokens, identical across arms.
7. **The hwtune artefact lookup is exact.** The key is (GPU name, compute capability, driver major, model content digest,
   engine binary hash); exactly one match is required, its schema and digest are checked, and a missing, ambiguous or
   invalid artefact fails a certified start by name. No fallback.
8. **The statistics are frozen.** The upper bound is a one-sided 95% percentile bootstrap over turns, 10,000 resamples,
   seed 0; a turn with no scored token is excluded and counted. A golden recorded dataset reproduces the pooled and the
   first-of-turn decisions exactly in a test.

Items 1, 2, 7 and 8 go into P3 and its tier1 spec; 3 and 5 into P2; 4 and 6 into the queue (P4).
