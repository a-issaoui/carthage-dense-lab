# KAT stage 6: snapshots, prefix reuse, cancel and forks for `qwen3_5_moe` (design)

Date 2026-11-18, branch `research/n35-kat-oracle`, HEAD b5728ce9. Parent: `2026-11-16_q36_kat_engine_family.md`
(stage 6, lines 58-64; design decision 2). Depends on: `2026-11-18_kat_stage5_native_prefill.md` (the canonical form
of a prompt, the derived pass size R, tests T2 and T3).

**Review owed.** This is a design only: no engine code, no build, no GPU run was made for it. The plan review
(`codex-review --plan`) is still owed before any package starts. The AI panel was not consulted: the `ai-chat` server
refused the connection (ECONNREFUSED) and network use was out of scope for this task.

Labels: [measured], [calc], [estimate] as in the stage 5 plan. Times that rest on the 6.32 GB/s stream rate are
[estimate] for this model (the rate was measured on the 30B's expert stream, pinned host memory).

## 0. What the design rests on (read on this tree)

| Fact | Where | Label |
|---|---|---|
| `Engine::rollback` refuses a slot with DeltaNet layers unless n is the current length or 0 | `native/engine_forward.cu:150-163`, `native/engine.h:134-136` | code |
| `reset` zeroes the recurrent state (`dn_zero`) | `native/engine.h:133`, `native/engine_forward.cu:173-181` | code |
| `dn_get` / `dn_set` copy one buffer of one layer and block on the stream each time | `native/engine_forward.cu:183-200` | code |
| State per slot: 30 layers x (S 2,097,152 B + conv window 98,304 B) = 65,863,680 B = 62.8 MiB, fp32 | `native/engine_load.cu:699-702`, `:731-737` | [calc] |
| K and V exist on the 10 attention layers only: 2,048 B per position and layer, 20,480 B per position; 480.0 MiB at 24,576 | dispatch `kv.attn_layers` | [calc] |
| A torn slot (a pass that failed part-way) is refused by the next pass | `native/engine_forward.cu:381-387`, `:882` | code |
| The stop flag is read between groups; a stopped prefill keeps its whole groups as the reuse record | `native/engine_forward.cu:1221`, `native/capi_dense.cpp:175-184` | code (G410) |
| The dense reuse rule: k = largest multiple of `align` at or below the common prefix whose re-prefilled rows keep their kernel class; then `rollback(0, k)` | `native/capi_dense.cpp:95-144` | code |
| The warm, the commit after every finish, the skip rule | `native/capi_dense.cpp:149-172`, `native/server_main.cpp:948-1016` | code (G271, G340, G365) |
| Speculation rolls the target back after a rejected draft | `native/capi_dense.cpp:595`, `:628` | code |
| The C ABI builds one slot | `native/capi_dense.cpp:85` | code |
| The server reports reused rows as `cache_read_input_tokens` | `native/server_main.cpp:1698-1706` | code |
| Host: resident set 16.04 GiB at READY, 20.5 to 21.7 GiB peak during load (G547), about 30 GiB installed | `research/n5/results/n35/p11/README.md` | [measured] |
| Two consecutive rows touch 14.0 distinct experts per layer of a possible 16 | stage 5 plan, section 0.1 | [measured] |
| E2E-2 conversations: 1,238 prefix rows shared by all ten; 208 to 925 input rows; 286 to 3,539 output rows | `research/n5/results/n35/route/summary10.json` | [measured] |

**What is missing today.** `native/capi_dense.cpp` has no branch for a recurrent family. With reuse on, the second
request of a KAT conversation calls `rollback(0, k)` at `:141` with 0 < k < length, and the engine throws; the warm
(`:157`) and both speculation rollbacks (`:595`, `:628`) do the same. The serving-safety package in flight may
already refuse these by name; this plan replaces the refusal with the snapshot path.

Literature already recorded in the register (G431): llama.cpp issues 22384, 24055 and 22746, ik_llama 1762, vLLM PR
54146 and issue 62116 (an fp16 state overflowed: keep fp32). No new source was read for this plan (no network).

## 1. Inventory: one algorithm, one implementation

| Block | State | Shared with |
|---|---|---|
| Common-prefix scan, alignment, `prepare`, `warm`, `commit`, `stopped_prefill` | reused; the recurrent family adds one predicate (a snapshot exists at k) and sets `align` to R | every dense family (`native/capi_dense.cpp`) |
| `rollback` (lower `lens_`; K and V rows are positional and stay valid below it) | generalised: `rollback(slot, n, state)` restores a given state for a recurrent slot | every family |
| State copy device <-> host | new block `state_save` / `state_load` over all layers, one sync; `dn_get` / `dn_set` become calls to it | tests, fixtures, snapshots, the disk prefix |
| Stop flag between groups | reused; a check per layer inside a group is added, with a restore | every MoE family gets the per-layer check for free only if it has no state to restore (dense MoE: K and V rows above `lens_` are dead, so it applies as is) |
| The warm's skip rule (G365), `reuse_align` in the server | reused with `reuse_align` = R | every family |
| The server's fake engine (`Fake`, `native/server_main.cpp:435-474`) | reused: `--reuse R` reproduces the rule | the differential tests |
| Snapshot store (host), disk prefix | new, outside the engine class: it holds bytes and keys, no math | any future recurrent family |

Silent-failure traps:
1. Inside a group the pieces run layer by layer, so layer l's state after piece 0 is overwritten by piece 1 before
   layer l + 1 sees piece 0. A snapshot at a piece boundary inside a group cannot be taken at the group's end.
2. `expert_fit` refuses after the first pass: any device-side copy of the state must be allocated before the fit.
3. A snapshot is valid only for the numerics that produced it: R, the batch threshold, the binary, the hwtune
   record and the file. A key that omits one of them reuses a state another configuration would not produce.
4. A silent fall to token-by-token prefill when no snapshot matches would be correct and 4x to 6x slower
   (stage 5, D1). It must be a counted event, never silent (G431 d).
5. The answer's rows are written by decode kernels, not by a prefill. Continuing from them makes the next turn's
   tokens depend on the server's history.

## 2. Numerics

Everything in this stage is byte_identical against a fresh prefill of the same prompt, or it is refused. There is no
reassociation or precision change. The state stays fp32 on device, host and disk (vLLM issue 62116).

**Rule.** A request's tokens are those of: fresh prefill of its prompt (stage 5's canonical form), then decode. A
snapshot may shorten the work only at a grid position mR (m >= 1, R the derived pass size), because the pieces
[0, R), [R, 2R), ... [(m-1)R, mR) are the same rows in every prompt that shares them (stage 5, test T3). Restore at
mR, then prefill [mR, n) cut at absolute multiples of R: identical to the fresh prefill.

**Consequence: continuation is refused.** Keeping the state at the end of an answer and feeding only the new rows
costs no re-prefill, but the result then depends on how the prefix was produced (decode rows against prefill rows:
reassociation, G540). That is transient state deciding numerics, which the project rule forbids. The warm removes
most of the cost in idle time instead (section 3, D4).

## 3. Decisions

### D1. Snapshot contents and bytes

| Part | Bytes | Kept where | Why |
|---|---|---|---|
| S of 30 layers, fp32 | 62,914,560 | host | the folded prefix; cannot be rebuilt from rows |
| Conv windows of 30 layers, fp32 | 2,949,120 | host | the last 3 inputs of the causal conv |
| Position, prefix hash, configuration key | under 100 | host | lookup and validity |
| K and V of the 10 attention layers | 0 in a host snapshot | stay on the device slot | positional and append-only: rows [0, p) are untouched by anything written at or above p |

One snapshot = 65,863,680 B = 62.8 MiB [calc]. A full copy including K and V would add 20,480 B per position
(480 MiB at 24,576): it is needed only on disk (D5) and for a second slot (D6), never for a snapshot on the slot
that produced it. K and V validity is the common prefix with the slot's token record, exactly as for dense models.

### D2. Where snapshots live: host, pageable store, one pinned staging buffer

- Device: 62.8 MiB is 39.4 blocks of the expert cache (3.9% of the 1,018 that fit at 24,576). A device copy would be
  paid on every decoded token through the hit rate. Host RAM is free of that cost. Decision: host.
- Copy cost [estimate]: 65.9 MB at 6.32 GB/s = 10.4 ms each way, against 1.49 s for the 512-row piece that precedes
  a snapshot: 0.7% of prefill time.
- Pinned memory only for staging: g snapshots (g = stage 5's group size, 2 predicted) = 125.6 MiB pinned. The store
  itself is pageable; the staging-to-store copy runs on the host after the group's sync.

**Budget, derived.** One conversation needs at most `max_len / R` grid points: 48 x 62.8 MiB = 2.94 GiB at 24,576
and 8 x 62.8 MiB = 0.49 GiB at 4,096 [calc]. The store's capacity is
min(`max_len / R` + pinned entries, floor((MemAvailable at READY - reserve) / 62.8 MiB)), read once after the
experts are pinned (the parent plan's rule). The reserve is a stated correctness bound: the measured growth of the
process between READY and the end of a 24,576-row request, which no run has recorded yet (open decision O2). With
8 to 10 GiB free the full grid fits; the cap matters only on a smaller host or with forks.

**Placement.** A snapshot is taken at every grid position a prefill crosses. The store is content-addressed:
key = (configuration key, position, hash of ids[0, position)). Eviction when full: least recently matched first,
never a pinned entry. Pinned: the deepest grid position at or below the end of system prompt + tools (the frozen
prefix), which is the fallback after a client compaction replaces the conversation (G407 / G408). G431's finer grid
(turn starts, thinking ends, tool results) is not adopted: those positions are off the R grid and a snapshot there
is not canonical. The price is D4's tail.

### D3. Taking a snapshot inside a group

In `Engine::forward`'s piece loop, after piece i has run layer l's mixer and i is not the group's last piece, one
`cudaMemcpyAsync` of that layer's S and window (2,195,456 B) is queued on the pass's stream into the pinned staging
buffer. The stream orders it before piece i + 1's kernels on that layer. No extra sync: the group's existing end
sync covers it. The last piece's state is copied after the group. Launches and syncs per group [calc]: +60 async
copies per snapshot (30 layers x 2 buffers), 0 kernel launches, 0 syncs. Bytes: 65.9 MB device to host per snapshot.

### D4. Restore, replay and the per-turn cost

Lookup (G431 a): m from floor(common prefix / R) down to 1, first key present wins; none: fresh prefill from 0, and
a counter `reuse_miss` is incremented (trap 4). Restore = `state_load` (60 async copies, 1 sync, 10.4 ms
[estimate]) + `lens_ = mR`. Then prefill [mR, n) at absolute cuts (G431 b: the suffix only).

Per-turn tail [calc rows, estimate time]: mR is on average R / 2 = 256 rows below the common prefix, so a turn
re-prefills 256 rows plus its new input. On the E2E-2 profile (roughly 100 to 300 new rows per turn) that is one
piece, and one piece costs the expert stream, 2.44 s, whatever its rows (stage 5, trap 3). Predicted time to first
token per warm turn: 2.5 s [estimate]; stage 5's routed-only stream brings a 256-row piece to about 1.95 s.

The warm (existing, 200 ms idle): restore the deepest grid snapshot at or below the prompt, prefill prompt + answer
canonically, snapshotting each grid position crossed. The skip rule (G365) applies unchanged with `reuse_align` = R:
when prompt and prompt + answer end in the same R block, the warm moves no boundary and is skipped.

A smaller R would shorten the tail and slow cold prefill (stage 5, D2: R = 256 is 18.5 s against 12.3 s at 4,096
rows). R is one value for both, chosen by stage 5's workload rule; this plan does not add a second grid.

### D5. Frozen prefix on disk (approved lever, G141 / G504)

File = header (configuration key, row count, id hash) + state 65.9 MB + K and V rows 20,480 B x P, written after the
first prefill of a prefix whose end is marked stable by the server (system prompt + tools) and trimmed to the
deepest grid position.

| Prefix rows P | File | Device upload [estimate] | Fresh prefill avoided [estimate] |
|---|---|---|---|
| 1,238 (E2E-2; grid position 1,024) | 87 MB | 14 ms | 3.0 s |
| 4,096 | 150 MB | 24 ms | 12.3 s |
| 16,384 | 401 MB | 64 ms | 52 s |
| 24,064 | 559 MB | 88 ms | 84 s |

Configuration key: sha256 over the model file's identity (size, mtime and the header hash; a content hash of 18.8 GB
is not recomputed per start), the engine binary's sha256 (the server already holds its own for `--reuse 64`,
`native/server_main.cpp:18-20`), R, the batch threshold, the KV mode, the hwtune record's id and every
numerics-affecting knob. A mismatch is a miss, never a conversion. Directory size is capped by a stated share of the
free space of its filesystem read at start; oldest file out. Read time from NVMe is not predicted here (no measured
rate for this disk in the repo): the queue measures it (O4).

### D6. Forks for an external orchestrator: one slot, sequential, shared grid snapshots

The search loop (`2026-11-18_search_and_discovery_tracks.md`, section 2) varies the approach text in the prompt, so
N candidates share a prefix of n0 rows and differ after it. On one slot they run one after another: each request's
lookup finds the same grid snapshots at or below n0, restores (10.4 ms) and prefills its own tail. All N candidates
share the prefix snapshots; no K or V is copied, because rows below n0 are never rewritten.

| | Per fork | For N = 10 | Label |
|---|---|---|---|
| State restore | 65.9 MB, 10.4 ms | 0.1 s | [estimate] |
| Tail prefill (R / 2 + own rows, one piece) | 2.44 s | 24 s | [estimate] |
| Extra VRAM | 0 | 0 | [calc] |
| Extra host RAM | grid points beyond n0 only | under 0.5 GiB at 4,096 rows per candidate | [calc] |

A second device slot would cost 62.8 MiB + 20,480 B x `max_len`: 222.8 MiB at 8,192 rows (140 blocks) and 542.8 MiB
at 24,576 (341 blocks, a third of the cache) [calc]. Its gain is bounded: decode is paid in expert bytes, and two
rows touch 14.0 of 16 possible experts per layer [measured], so two slots decoded together read 1.75x the bytes of
one for 2x the tokens, at best 1.14x throughput on that term, before the lost cache blocks are charged. Decision:
no second slot in stage 6. The search plan's line 52-53 ("several slots generate in parallel") is not delivered and
is a register finding (F5); the orchestrator's requests queue on the one slot, which the server already does.

What the orchestrator must do to get the sharing: put the varying text after the shared part, and send candidates
of one task back to back. Nothing else; no new API.

### D7. Cancel

- Between groups: G410's rule, unchanged; the rows of whole groups stay, with their grid snapshots.
- Inside a group (new): the flag is read after each layer. On stop: one sync, `state_load` of the snapshot taken at
  the group's start, `lens_` unchanged (it is advanced only after the group, `native/engine_forward.cu:1258`), the
  torn mark cleared. Abort latency [estimate]: one layer of the group's pieces, 2 x 1.49 s / 40 = 75 ms, plus
  10.4 ms restore, against up to 3.0 s for a whole group today.
- The group-start snapshot is the staging copy of the previous group's last piece when the group starts on the
  grid, else a copy taken before the group (65.9 MB, 10.4 ms, once per request at most).
- Rejected rows never commit state (G431 e): the same restore serves a failed pass (torn slot) and a cancel.
- Decode: the flag is already read between tokens. The reuse record after a cancelled decode is the prompt (G340).

### D8. Speculation on a recurrent slot: refused by name in stage 6

Lookup and draft verification write rows that may be rejected, then call `rollback` (`native/capi_dense.cpp:595`,
`:628`). For this family each verify pass would need a pre-verify copy. On the host that is 10.4 ms out and 10.4 ms
back per rejection against a decoded token of about 31 to 34 ms [calc, stage 4]; on the device it is 0.4 ms
(65.9 MB at 159.9 GB/s) and 39 cache blocks. Which pays depends on the acceptance histogram, which has not been
measured on KAT. Stage 6 refuses `cdense_set_lookup` and `cdense_set_draft` for a recurrent family by name; the
measurement that opens it is the lookup trace on the E2E-2 answers (O5). 46% of output being verbatim copy (G460,
another model) says the lever is worth that measurement.

### D9. Repeat-turn breaker (G532) and the lessons file (G533): server only

- G532: at a finish, the server compares the answer's token ids with the previous answer of the same conversation
  (the ids it already keeps for the warm, `native/server_main.cpp:825`, `:1086`) and applies G532's action. No
  engine call, no snapshot is touched; the ended turn's rows stay valid. Its counter goes to `/metrics`.
- G533: the lessons text is part of the prompt, so it is covered by the id hash in every key. A changed lesson is a
  miss from its first changed row: one re-prefill from the grid position below it, then a new disk file. The cost is
  smallest when the lessons sit after system prompt + tools; where the client puts them is measured from the E2E
  logs (the common prefix between a run with and without lessons), not assumed (O6).

## 4. Work packages

### P1. Engine: the state block and `rollback` with a state (M)
- **Files:** `native/engine_forward.cu`, `native/engine.h`, `tests/test_q35_snapshots.py` (new).
- **Change:** `state_bytes()`, `state_save(slot, dst)`, `state_load(slot, src)` (async copies of every layer's S and
  window, one sync); `dn_get` / `dn_set` call them; `rollback(slot, n, src)` for a recurrent slot.
- **Tests first:** (a) save, 40 more rows, load, decode: tokens and `kv_digest` equal a run that never went further;
  mutant: windows not restored. (b) `state_save` after n rows equals the 60 `dn_get` buffers byte for byte; mutant:
  a layer skipped. (c) `rollback(slot, n)` without a state still throws for 0 < n < length. (d) load into a torn
  slot clears the mark and the next pass runs; mutant: mark left set.
- **Dispatch:** `xfer.q35.state` (the new functions and anchors). **VRAM:** 0. **Prediction [calc]:** 60 copies,
  1 sync, 65,863,680 B per save or load, against 60 syncs today; byte_identical.

### P2. Engine: snapshots at grid positions inside a group (M)
- **Files:** `native/engine_forward.cu` (the piece loop), `native/engine_load.cu` (pinned staging, allocated before
  the fit; host memory, no device bytes), `native/engine.h`.
- **Tests first:** (a) a 3-piece group yields three snapshots, each equal to the state after a separate prefill of
  that many rows (G431 c); mutant: copy queued after the next piece's mixer. (b) launches and syncs of the group are
  unchanged, copies = 60 per snapshot; mutant: a sync per snapshot. (c) no snapshot at a position off the grid.
- **Dispatch:** a new entry `xfer.q35.snapshot` (transfer, byte_identical: no effect on the pass).
- **VRAM:** 0 device; 62.8 MiB x g pinned host. **Prediction:** +10.4 ms per grid position [estimate], +0.7%.

### P3. Snapshot store and the reuse rule in the C ABI (M)
- **Files:** `native/snapshot_store.h` / `.cpp` (new; bytes and keys only), `native/capi_dense.cpp` (`reuse_k`,
  `prepare`, `warm`, `commit`, `stopped_prefill`; refusal of lookup and draft by name), ABI version 16.
- **Tests first** (G431 a to f): (a) the deepest snapshot at or below the match is chosen; mutant: the first found.
  (b) only [mR, n) is prefilled (the row counter); mutant: prefill from 0. (c) restore + replay equals a straight
  prefill, tokens and digest, for a second turn, a diverging turn and a compaction to the pinned prefix. (d) a miss
  increments `reuse_miss` and runs a fresh batched prefill, never row by row; mutant: chunk 1. (e) a stopped or
  failed pass commits nothing. (f) the read-out after a restore is finite. Plus: a key differing in R or the binary
  hash is a miss; eviction never removes the pinned entry; the budget equals the formula of D2.
- **Dispatch:** `other.q35.reuse_snapshot` (control, byte_identical against `chunking.dense.prefill_chunk`),
  `other.dense.reuse_ec1` (its predicate now names the family split).
- **Prediction [estimate]:** warm turn 2.5 s to first token against a fresh prefill of the whole prompt.

### P4. Cancel inside a group (S)
- **Files:** `native/engine_forward.cu`, `tests/test_q35_snapshots.py`, `tests/test_serve.py` (the fake engine).
- **Tests first:** stop after layer 3 of a group (a test knob beside `set_stop_after`): `seq_len` and digest equal
  the group's start, the next request reuses those rows; mutant: no restore. **Dispatch:** none (control flow under
  an existing entry; the note of `moe.share_stream` gains the per-layer check).
- **Prediction [estimate]:** abort in 85 ms against up to 3.0 s.

### P5. Server: flags, metrics, breaker (S)
- **Files:** `native/server_main.cpp`, `tests/test_serve.py`, `tests/test_serve_gpu.py`.
- **Change:** the startup line states the rule (grid R, store capacity, disk prefix on or off); `/metrics` gains
  snapshots taken, restores, `reuse_miss`, store bytes; the prefix marker (end of system + tools) passed to the ABI;
  G532's comparison and action.
- **Tests first:** differential tests against the fake engine with `--reuse R`; a repeated identical turn ends as
  G532 states; mutant: comparison on text instead of ids.

### P6. Frozen prefix on disk (S, after P3)
- **Files:** `native/snapshot_store.cpp`, `native/capi_dense.cpp`, `tests/test_q35_snapshots.py`.
- **Tests first:** write, restart, load: tokens and digest equal a fresh prefill; a file with a changed key, a
  truncated file and a flipped byte (checksum) are each a miss with a counter; mutant: K and V rows of one layer
  not written. **Dispatch:** `xfer.q35.prefix_file`. **VRAM:** 0.

### Deferred, each with its deciding measurement: speculation copy (D8, O5); a second slot (D6, O3).

## 5. Tier 1 spec

`research/n5/tier1/q35-s6.json`: build `all`; lint; tests `tests/test_q35_snapshots.py`, `tests/test_q35_prefill.py`,
`tests/test_ec1v1_reuse.py` (the dense rule must not move), `tests/test_serve.py`,
`tests/test_serve_gpu.py::test_native_server_spec_policy_keeps_greedy_answers`, `tests/test_dispatch_table.py`,
`tests/test_dispatch_kernels.py`, `tests/test_knobs.py`, `tests/test_fixes_register.py`; sanitize on the tiny
`qwen3_5_moe` fixture with one prefill of three pieces, one restore and one in-group cancel (memcheck). No timed
A/B stage: the timed rows are steps of the shared queue.

## 6. Gates and the shared queue

Gates: G431 a to f on the tiny model and on the real file (c and f); G410's rule carried over; the dense families'
reuse tests unchanged; snapshot store capacity equal to its formula; every prediction below within 15%.

Steps added to stage 5's queue (its step 7), on the engine already loaded:

| Step | What | Predicted | Label |
|---|---|---|---|
| 7a | Save and load times, 20 repetitions | 10.4 ms each | [estimate] |
| 7b | Real file: turn 2 of a recorded conversation with reuse, tokens and digest against a fresh prefill | equal | gate c |
| 7c | Time to first token of that turn, with and without the warm | 2.5 s | [estimate] |
| 7d | Ten forks from one 1,238-row prefix, back to back | 10.4 ms + one piece each; 0 MiB device | [estimate] |
| 7e | Cancel inside a group, 5 repetitions | 85 ms | [estimate] |
| 7f | Disk prefix: write, drop the page cache, load, first token | upload 14 ms; read time measured | O4 |
| 7g | Resident set before and after a 24,576-row request | the reserve of D2 | O2 |

## 7. Open decisions and the measurement that settles each

| | Question | Measurement |
|---|---|---|
| O1 | Is the per-turn tail (2.5 s) acceptable, or must R shrink | stage 5 queue steps 4 and 5 give the cost of R = 256 and of a short piece; the E2E-2 row is the arbiter |
| O2 | The host reserve in the store's budget | step 7g |
| O3 | A second slot | a 2-row pass time (stage 5 queue step 3) against two 1-row passes; predicted gain at most 1.14x |
| O4 | Disk read time and whether the file should hold K and V or only the state | step 7f against re-prefilling the K and V rows from a state-only file (not possible: K and V need the rows' hidden states, so state-only would save nothing; kept as a check of the claim) |
| O5 | Speculation on this family: host or device pre-verify copy, or none | the lookup acceptance histogram on KAT's E2E-2 answers (offline, from recorded ids) |
| O6 | Where the lessons text lands in the prompt | common prefix of two recorded runs with different lessons |
| O7 | G532's action when a repeat is seen | G532's own E2E-2 row; this plan only supplies the detection point |

## 8. Risks

- R is both the cold-prefill pass and the reuse grid. If stage 5's gate forces a change of R, every stored snapshot
  and disk file becomes a miss (by key, not by error).
- 3 GiB of snapshots beside a 16 GiB resident model on a 30 GiB host leaves the page cache little room; the load
  transient (20.5 to 21.7 GiB) happens before the store is sized, so the two do not add.
- `native/capi_dense.cpp` and `native/server_main.cpp` are edited by the serving-safety package now in flight and by
  stage 5's P3. One owner at a time.

## 9. Order and parallel work (day 2 of two)

P1 and P3's store (`native/snapshot_store.*`, no engine include) start in parallel worktrees on day 1, beside stage
5's P1 and P2: no shared file. Then, on the main tree: P2 -> P3's C ABI part -> P4 -> P5 -> Codex rounds -> Tier 1
-> the shared queue (stage 5 steps 1 to 6, then 7a to 7g, then the accuracy step) -> P6 if the day allows; P6 is the
first thing cut, then P5's breaker, never gates a to f. Minimal serving path: P1, P2, P3.

## 10. Findings for the register (not written to FIXES.md by this task)

- F1. `native/capi_dense.cpp:141`, `:157`, `:595`, `:628`: `rollback` to a partial length on a recurrent family
  throws; with `--reuse` on (the default since G271) the second request of a KAT conversation fails unless the
  package in flight already refuses it.
- F2. `native/engine_forward.cu:183-200`: `dn_get` / `dn_set` block on the stream once per buffer; 60 syncs for a
  whole state.
- F3. `native/capi_dense.cpp:85`: the C ABI builds one slot; nothing states that for the search plan.
- F4. `native/engine_load.cu:1019-1032`: `expert_fit` refuses after a pass, so any device-side state copy must be
  decided at load; no test states the order.
- F5. `research/n5/plans/2026-11-18_search_and_discovery_tracks.md:52-53`: "several slots generate in parallel" is
  not provided by stage 6 (one slot, sequential forks; a second slot costs 140 to 341 cache blocks for at most
  1.14x on the expert term).
- F6. G431's reuse grid (turn starts, thinking ends, tool results) is not canonical under a batched prefill: a
  snapshot off the R grid depends on the prompt's length. The row's plan needs that correction.
- F7. No measured NVMe read rate and no measured resident-set growth per request exist in the repo; both are inputs
  of derived budgets here (O2, O4).
- F8. The E2E-2 harness prefix is 1,238 rows; no recorded figure exists for the full Claude Code prefix (not
  `--bare`), which sizes the disk prefix's value.

## Review

Owed: `codex-review --plan` on this file; the panel when its server answers. No package starts before it.

## Review round 1 (Codex, 2026-11-18 10:10, plan text only): 10 findings, all accepted; this section overrides the text above
1. **Snapshot identity (P0).** Every snapshot carries the slot generation, the K/V epoch and the valid-prefix
   identity (token count and a hash of the token ids); restore validates all three against the slot before touching
   state, and length metadata is published last, after the bytes. A mismatch is a miss, never a partial restore.
2. **Staging ownership (P0).** The group-start state has its own immutable buffer, distinct from the g staging
   buffers. A staging buffer is recycled only after its copy's CUDA event has completed. On cancel or failure all
   in-flight copies of the transaction are waited for and discarded.
3. **One byte ledger (P0).** Every resident and in-flight host allocation of the store (snapshots, the cancel
   checkpoint, staging, disk I/O buffers, pinned prefixes) is charged to one ledger with a hard cap. O2, the host
   reserve, is measured before P3 (step 7g moves ahead of it, on today's engine). Negative headroom clamps to zero,
   pinned entries are capped in bytes, and a refused admission is a named miss, not an allocation attempt.
4. **Cancel during decode.** A slot cancelled after decoded tokens is marked invalid; the next request restores the
   deepest prompt snapshot and replays its tail (stage 5 rule 1). Tested after 1 and after several decoded tokens.
5. **Disk prefix key.** The key uses a content digest of the whole model file, computed once by the converter or on
   first load and stored with the file's size and mtime only as a cache of that digest; the disk prefix is refused
   while the digest is unknown. Plus the hwtune artefact digest and a versioned list of numeric knobs. Test: a
   tensor byte changed with size and mtime preserved, after the digest cache is dropped, refuses the prefix; the
   limit (a file edited with its attributes restored is trusted through the cache) is stated in the docs.
6. **One commit rule.** Snapshots become visible only when their pass commits; a cancelled, torn or failed pass
   publishes nothing and its whole groups are discarded with it. D7's retention of whole groups after a stop is
   withdrawn. Tested at every stop point.
7. **Bit equality is checked on the full state digest** of stage 5's rule 5, immediately after restore + replay and
   before any decode, on the tiny and the real model.
8. **No silent one-row fallback** is asserted on the actual passes: the engine counts prefill calls and row ranges,
   tests assert the canonical partition on miss, restore, cancel and failure paths, and a separate counter exposes
   any one-row pass issued for prompt rows.
9. **Order.** Stage 5's gates (rule 2's outcome, the selected R and g) and O2 come first. Then P1 with staging
   ownership and the cancel restore together, then P2, and reuse (P3) is enabled only after the cancel and memory
   pressure tests pass. In parallel before that: only code that does not depend on R, i.e. the save / load block
   and the store's ledger with their unit tests.
10. **Forks.** Sharing a prefix between candidates is promised only on an uncontended queue. A fork-batch request
    (one prompt, N continuations, served contiguously on the single slot) is the contract the search loop uses;
    a test injects an intervening request and requires correct tokens with the miss counted.

Round 2 is below.

## Review round 2 (Codex, 2026-11-18 11:55, plan text only): 9 findings, all accepted; this section overrides round 1 and the text above

1. **No fork-batch guarantee.** The round-1 contract (N continuations served contiguously) is withdrawn for the
   deadline; candidates may interleave with any other request, and a test runs forks under arbitrary interleaving and
   requires correct tokens, with snapshot misses counted. No new API.
2. **P6 (disk prefix) needs a verified model digest.** P6 stays off unless the current start has computed the full
   model file digest, or reads a digest the converter wrote into the artefact. Size and mtime are never trusted.
3. **A real-GPU memory gate.** Maximum length, a restore, an in-group cancel, a disk load and ten sequential forks, each
   measured; any device allocation after the fit or a peak over the declared budget fails.
4. **A failed restore leaves a refused slot.** The slot is marked invalid before the first restore copy and cleared only
   after the final successful sync; after a failure the next request resets and prefills fresh. Copy, sync and pass
   faults are injected at every layer boundary (same torn-slot pattern as G593(h)).
5. **The transaction is the logical request.** Snapshot publication does not depend on how the engine splits a request
   into calls or groups; a test compares full state, the K/V digest, tokens and the published snapshot keys for one-shot
   versus every grid and group split, plus cancel and retry.
6. **Warm versus cold reports both costs.** Both user-visible TTFT and total GPU work from the previous commit to the
   first token, with identical prompts, output limits, queue occupancy and synchronisation points.
7. **The snapshot key is enumerated.** Before P3 the key fields are listed and versioned (model content digest, engine
   binary hash, R, g, batch threshold, layout, KV format, every numerics-affecting knob read from
   tools/knob_registry.json by a numerics flag); host and disk snapshots share one serialised key; a test mutates each
   field and requires a miss.
8. **Prefix identity is exact.** The snapshot keeps its prefix token ids and they are compared byte for byte before a
   restore (24,576 ids are 96 KiB); a digest is only an index.
9. **P5's repeat-turn breaker is detection and metrics only** until G532 records its exact action; the action then goes
   into this plan before it is built.

## Review round 3 (an outside review the user pasted, 2026-11-18 14:45): 5 points, 4 already in the design, gates added; this section adds to round 2

The review agreed with the design: K/V stays on the device as an append-only cache and a restore sets its length
back, the DeltaNet state and windows go to host snapshots (65,863,680 B each [calc]), and exactness against a cold
prefill is the gate. Two corrections are accepted:

1. **Prefill speed is not a constant.** P12 measured 190 rows/s at 4,031 rows and 117 rows/s at 24,447 [measured,
   research/n5/results/n35/p12/results/q35_p12.json]: new rows attend to the whole history, so the warm-turn estimate
   (about 2.5 s) and the 20-turn total are re-predicted from the stage 5 model once G605 recalibrates it, at several
   context lengths, before D4's figures are claimed.
2. **P3's gates are extended**, each against a cold engine by token ids, logits hash and the full state digest:
   a. a common prefix that moves backwards: an earlier message or tool output changes, so the longest common prefix
      falls below the last snapshot; the restore takes the latest snapshot at or below it and replays (Claude Code's
      compaction does this);
   b. a 20-turn conversation replayed twice gives identical output, turn for turn;
   c. a restore from each grid position of a conversation continues correctly;
   d. compaction and truncation invalidate every snapshot past the new prefix;
   e. two conversations alternating on the one slot: no state from one reaches the other;
   f. eviction under the byte ledger's cap never changes an output (a miss replays, it never restores a wrong state).

## Review round 4 (the outside review's second pass, 2026-11-18 14:48): 3 points, 2 accepted, 1 accepted in part

1. **The invariant, as four named tests.** RestoredState(P) = ColdPrefillState(P) for every prompt P, whatever the
   slot held before; the restore point is a function of P's tokens alone, found by exact token-id comparison (round 2
   item 8), never by length. P3 names one test per case: the prefix grows (restore, run the suffix); it shrinks
   (restore an earlier snapshot); it changes (restore at the longest common prefix); it falls below the first
   snapshot (a cold prefill from row 0).
2. **Interrupted switching** joins gate e of round 3: A cancelled mid-prefill, B served, A again, each equal to a cold
   session. The cache key stays the exact prefix tokens, the model content digest and the numerics configuration
   (round 2 item 7). Session identity is NOT part of it: the exact comparison already makes a wrong restore
   impossible, and the search loop's candidates are separate sessions sharing one prompt's snapshots by design.
3. **Snapshot economics are measured, and the interval is a choice.** P3's queue records snapshot creation and
   restore latency, peak RSS, evictions, replay rows per turn and cold against warm TTFT. The snapshot interval
   becomes k x R pieces, with k chosen by the stage 5 cost model at the config-derived lengths and confirmed by that
   queue, not fixed at every piece.

The deliverables stay separate: P1 is save and restore only, P3 is reuse. P1's tests passing is not evidence that
multi-turn reuse is correct; only P3's gates are.

