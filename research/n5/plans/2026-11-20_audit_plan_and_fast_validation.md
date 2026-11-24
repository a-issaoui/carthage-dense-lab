# Plan after the combined rows: audit findings, fast validation, behaviour, placement, format (2026-11-20)

Written 2026-11-20 08:05 while the last queue row (held-out baseline) was finishing. It records every point agreed
with the user on 2026-11-20 so nothing is lost. Deadline for the whole project: 2026-11-24. Register rows for the
findings below are added the moment the queue ends (next free ID G666); until then this file is the record.

## 0. Where we stand [measured unless labelled]

| Row | Result | Wall |
|---|---|---|
| Stage 7 baseline, E2E-2 (run,short,terse) | 20, 20 of 32 | 63, 64 min |
| Combined arm, E2E-2, three rows | 22, 21, 22 of 32 (mean 21.7) | 50, 55, 53 min |
| Held-out, combined, one row | 8 of 34 | 92 min |
| Held-out, baseline (stage 7 configuration) | running; 4 of 28 at 08:00 | - |

- Prediction was 22 to 25, point 23 [estimate]: the mean lands at the range's bottom edge.
- Paired per task against stage 7: fixed in every row: ringbuffer, table, weekdays (0/2 -> 3/3), movefn, config
  (1/2 -> 3/3), template (0/2 -> 2/3). Broken in every row: roman, flatten, getpath (2/2 -> 0/3). Still failing
  everywhere: paginate, inventory, wordfreq, winner, version, logstats; undo 1/3.
- Speed: decode 32.0 to 32.5 tok/s against llama.cpp 18.3 (1.78x); cold first token 16.3 s at 4k; median turn 3.3 s.
- Format candidate d8s: KL 0.0280 -> 0.0080 against bf16 but decode 0.78x; fidelity gate failed; not in use.
- Commits, local, not pushed: 576ae6d1, fbe6db2c, 10cdd7f5. Push and merge need the user's yes.

## 1. Fast validation: how a modification is confirmed or cancelled (new, user request 2026-11-20)

The night cost about 6 h of GPU for one answer. The evidence says most of that was avoidable:
the three combined rows scored 22, 21, 22 and the regressions were identical turn for turn in all three, so rows two
and three added little; and the audit explained the regressions from one row's transcripts in three minutes.

Rules from now on, cheapest check first; a change is cancelled at the first tier it fails:

| Tier | What | Cost | Decides |
|---|---|---|---|
| T0 | Offline replay of recorded transcripts or traces through the changed logic (breaker rules, validator rewrite, cache policy, predictor). No GPU. | minutes | Does the change fire where intended and nowhere else? Cancel if it does not touch the target cases or touches passing ones. |
| T1 | Targeted GPU run: only the tasks the change is predicted to fix plus a fixed guard set of passing tasks (about 10 to 12 tasks). | 15 to 20 min | Per-task flips against the frozen rows. Cancel on any guard regression that repeats once. |
| T2 | One full E2E-2 row. A task that flips against the frozen rows is rerun alone twice. | about 55 min | Confirm. No second or third full row unless the flips do not settle. |
| T3 | Held-out row, once, only for a frozen final configuration. | about 90 min | Generality. Never used to tune. |

- Every change states before its run: the tasks it should fix, the tasks it could harm, and the number that
  cancels it.
- One change per arm; changes that passed T1 separately are combined only at T2.
- Speed changes: offline replay or cost model first [calc], then one interleaved A/B on identical inputs; a full
  task row is not a speed test.
- Timeouts: the hidden tests also run on a timed-out tree and are recorded in a separate field (the headline rule
  stays), so a 375 s wait still yields information.
- Client noise pinned (G629 a) so a single row is trustworthy.
- Reading transcripts comes before any rerun: a failure is diagnosed from the record first.
- Budget rule: no GPU queue over 2 h without a written reason; reused baselines; stop when decided.

## 2. Behaviour fixes (first priority: loops and timeouts are about 50% of a task row)

From the transcript audit (to be verified by me on the transcripts before each fix):

1. Breaker refinements. Today `end` fires on a single repeat even when the repeated call was rejected by the client
   and no edit has happened (roman, flatten: tree untouched). Change: end only if an edit already succeeded in the
   conversation, otherwise nudge; a client-rejected call is not a repeat; detect period-2 alternation (undo r3).
   Predicted to recover roman, flatten, and the template, winner and undo loops [estimate]. T0: replay on the
   recorded transcripts of all five rows of E2E-2.
2. Command-validator friction: 35 to 40 rejected commands per row (`python3 -c` with comments, heredocs). The prompt
   text about it is ignored. Mechanical fix: a way to run a snippet or write a scratch file. Targets flatten,
   getpath, duration, undo, template [estimate]. Risk: changes the tool surface for every task -> guard set at T1.
3. Score the tree at timeout as a separate field (harness). getpath and one duration row look correct by reading.
4. Replace the `selfcheck` prompt text with one injected check at end of turn (each docstring clause with the output
   that proves it, one pass). The prompt text fixed none of paginate, inventory, wordfreq, version and induced the
   over-testing behind the three regressions. Until 4 exists, test the arm without `selfcheck` at T1.
5. In-reply repetition stop (G640) and near-repeat rule (G647).
6. Output volume: native generated 77,099 tokens against llama.cpp's 47,491 on the same tasks; no row attacks it.
7. Read-only commands denied (`git branch -a`, `reflog`, `ls-files` under `git -C`, `; echo $?`): they feed loops.

All fixes must be general mechanisms; none may name a task. Each gain must hold on the held-out set at T3.

## 3. Server and harness defects from the audit (none fired in the combined rows)

- A malformed tool call turns the whole tail into text and drops valid earlier calls; the model sees no error.
- `max_tokens` is silently clamped to the remaining window; should return the compact-now error.
- Text after a tool result becomes a separate user message; prefix reuse loss inferred.
- Control-token protection falls back silently when the template trims a content (G450 c).
- Repeated rows differ despite greedy decoding on eight tasks (G629; an engine cause not excluded).
- The scorer counts hidden tests by indentation.
- `server_cmd` in records omits the repeat-turn flag.
- Not done by the audit: chat-template fidelity against the model's own template (`tojson`, `trim`). Still open and
  still the prime suspect for the gap to llama.cpp's 26.

## 4. Speed track: expert placement (main speed track after section 2)

Carthage computes a missed expert on the CPU from host RAM and never copies on demand, so the question is which
experts occupy the GPU cache and when they arrive, not how to fetch after a miss.

- Per token: about 1.09 GiB resident weights read from VRAM; about 280 MB of missed experts read from host RAM at
  17.4 GB/s (52% of 534.8 MB routed) [calc]; CPU experts are about 57% of a token [calc].
- Ceiling on the replay workload: hit share 44 to 48% today against 67 to 71% with next-use knowledge, 33 -> 38.5
  to 46 tok/s [calc]. An upper bound for that workload, cache size and upload model only. Worth 5 to 9% of row time.

Order:
1. Read SpecMD (Least-Stale eviction) and FATE (cross-layer gate prediction) at the source. Figures quoted so far
   (78.79%, 97.15%, 85x, 34.7%) are paper figures from the user's check, not verified by me, not predictions here.
2. T0 replay, CPU only: cross-layer predictor and Least-Stale under a realistic upload scheduler (about three
   serialized block uploads per layer window: 0.75 ms / 0.26 ms [calc]); each layer transition separately (DeltaNet
   and attention layers); lookahead of several layers. Check first whether the recorded traces kept gate inputs; if
   not, predict from the previous layer's choices and record a new trace for the true FATE test.
   Metric: share of routed experts GPU-resident before their layer runs, under the budget; also precision, recall,
   bytes uploaded, late arrivals.
3. G494 on the GPU, interleaved A/B on identical routing traces: CPU expert time, host bandwidth, upload bytes,
   transfer completion times, hit share, sustained tok/s; plus a same-size dummy-transfer arm to separate DMA
   contention from the benefit of installed experts.
4. Build only the policy that wins the A/B. A learned predictor only if the training-free one falls short.

Other speed items kept: G623 (replay only R answer rows), G598 (router as one GEMM, about 2.1 s off cold TTFT
[estimate]), the fixed 1.8 s per-turn floor (G576, G379 b, G363), RAM cap rule (G620 a, G547).
Deferred: EcoSpec-style speculation until G504's multi-row pass cost is measured; Marconi-style snapshot admission
with stage 6. Rejected for now: T-MAC kernels (CPU experts are bandwidth-bound), PowerInfer neuron skipping
(breaks exactness), 0.8B draft model, W3 cold experts, 32k and 64k context work (largest reference prompt 8,633).
Tail-Replay: a separate approximate mode only, never through the exactness gate.

## 5. Format experiment (small, parallel, must not delay section 4)

No format is both equal to bf16 and clearly faster here; fidelity and speed are separate targets. bf16 is 69.3 GB
and cannot generate on this host.

Steps kept, each measured alone and combined:
1. Error-minimising search on every W4 class, same layout: KL about 0.015 [calc], decode unchanged.
2. W8 on three outlier tensors (dn_out layer 0, shared layer 39, k): about 0.013 to 0.014 [estimate]; accepted only
   if they carry the error and add no hot-path traffic.
3. Per-model expert cache constants (G496): +1.6 tok/s [calc].

Gates: KL on bf16-generated reference tokens (G655); task gate = paired per-task comparison on E2E-2 against the
frozen rows, read as no worse, with regression rate and repeatability (the held-out set is not a format gate: 8 of
34 with about 2.5 tasks of noise cannot separate formats); memory path = bytes per token, cache blocks and
evictions, expert hit share; sustained decode A/B. [calc] gains never enter the baseline (32.0 tok/s [measured]).
Deferred: GPTQ-style compensation, selective W6 (0.91x [calc]). Rejected: expert group 32, W3.

## 6. Records and hygiene

- Register: about twenty rows look done but are open (G528, G530, G531, G534, G536, G537, G538, G603, G608, G570,
  G635, G638, G639, G645, G651, G663, G633; G493, G497, G451 without status); duplicates G475/G532,
  G618(g)/G620(e); contradictions G575 against G615(d), G496 against G637, G583 against the shipped path.
- AGENTS.md cites research/n5/ROADMAP.md, which does not exist. tools/vram_model_bpts.py has no KAT terms (G436).
- Three leftover `worktree-agent-*` branches and their worktrees break the one-branch rule: remove.
- Commit the five rows' records after scrubbing paths; README for n37/combined with the read-out.

## 7. Order of work

1. Queue ends -> register everything above (G666 on), commit the records and this plan.
2. Read-out of the five rows in the agreed form (each row, mean, sd, per-task consistency, paired comparison,
   failure categories, predicted against measured).
3. Section 2 items 1 and 3 with T0 replay, then one T1 run (also the arm without `selfcheck`).
4. Section 4 steps 1 and 2 on the CPU while the GPU does T1 and T2.
5. Chat-template fidelity check (section 3, last bullet).
6. G494 and the format steps folded into one GPU queue.
7. Full suite, PR, merge by 2026-11-24 (push after the user's yes); branch cleanup.
