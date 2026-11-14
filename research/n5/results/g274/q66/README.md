# Queue 66: the gates for the 7B's fp16 prefill attention default, pa1 -> pa2 (FIXES G274), 2026-11-13

Script: `research/n5/gpu_queue66.sh`; results: `research/n5/results/q66/` (the queue creates it and writes its own
logs). Verdicts: queue 63's `research/n5/results/g208/q63/q63_verdict.py` (same-tokens, have / fp, record, delta),
`bench/baselines/gsm8k.py pooled`, and this directory's `q66_verdict.py` (attn, ttft, same-nll;
tests/test_q66_verdict.py). Spec: the "Gates" and "Plan review" sections of
`research/n5/plans/2026-11-13_g274_fp16_prefill_pa2.md`.

## Why
The capability (3abd559) puts the 7B's fp16 KV prefill attention for > 16-row chunks on PA2 behind
`CARTHAGE_BPTS_PREFILL_ATTN` (default `pa1`). TTFT at 3,952: pa1 16.46 s, pa2 11.99 s (x0.728) [measured,
results/g274/ttft_ab, 5 rounds]. PA2 is in the reassociation tier, so tokens may differ from pa1. The default flips to pa2
only if this queue's gates pass.

## Plan (sequential; every gate that decides "no flip" stops the queue)
| step | command | gate | on a failure |
|---|---|---|---|
| 0 | pytest tests/test_q66_verdict.py tests/test_q63_verdict.py tests/test_gsm8k_pooled.py | all pass | STOP |
| 1a | session, knob unset (= pa1), K3, max_len 10,240, 3952 / 8048 / 9900 : 128 | `same-tokens` vs q63/q6/q6_fp16_k3_r1.json with all three requests (G292); `attn pa1` | STOP: the fp16 references are not valid |
| 1b | ppllong, knob unset: the first 8 ppl512 windows, the first W 12,288 wt2 window | `same-nll` byte for byte vs q63's fp16_ppl512.jsonl / fp16_w12288_wt2.jsonl; `attn pa1` on both .err | STOP |
| 2 | session, pa2, 512 : 16 | `attn pa2` (the startup line `BPTS prefill attention: pa2`) | STOP |
| 3 | sessions, pa2, K3 and K0 at 10,096 : 128 (fp16's cap 10,240), 3 rounds | `same-tokens` K3 == K0 every round; K3 r2 / r3 == r1 (determinism, plan #11); `attn pa2` on all six records (G293: the .json stderr string) | STOP |
| 4 | **timed, host quiet**: 5 interleaved rounds (pa1 pa2 / pa2 pa1 ...), each one session at K3 serving 3952 / 8048 / 9900 : 128; `settle()` before each row, `.disturbed` if the host stays loaded | `ttft`: exactness (rc 0, the arm's startup line, every pa1 row == q63's tokens, pa2 equal across rounds), then the flip rule: ratio of median TTFTs <= 0.85 at 3,952 and paired 95% upper bound of pa2 / pa1 < 1.0 at every length (Codex plan #10) | STOP: no flip (or, if disturbed, rerun on a quiet host: valid rows are reused) |
| 5a | ppllong pa2 W 12,288, wt2 + src (16 + 16 windows) | `attn pa2`; `record`; `delta` vs q63's fp16_w12288.json, upper bound <= +0.05 nats per corpus | STOP: no flip |
| 5b | ppllong pa2, 583 ppl512 windows (W 512, 256 scored) | `attn pa2`; `record`; `delta` vs q63's fp16_ppl512.json, ratio upper bound <= 1.002 | STOP: no flip |
| 6 | GSM8K D (619) pa2 at LO 0 via run.py | `attn pa2` on driver.log; `pooled --look interim --lower -2` D vs q63's fp16 D | PASS: flip; FAIL: no flip; CONTINUE: on |
| 6' | GSM8K C (500) pa2 at LO 0 | `attn pa2`; `pooled --look final --lower -2`, C + D vs q63's D and q65's fp16 C | PASS: flip; otherwise no flip |

The order is the one the orchestrator set, with one consequence: the timed block (4) sits between the accuracy rows (3)
and (5), because it is a decisive gate that is cheaper (~30 min) than the quality rows (~95 min) and GSM8K (2-4 h). A
miss there saves them. **The host must be quiet from about 15 to 45 minutes after launch.** From step 5 on nothing is
timed, so CPU work may run alongside.

### Deviation from the design text, by the evidence
The design's Gates item 2 says "long NLL W 12,288 is above fp16's cap -> run at fp16's cap window". That holds for a
session (decode slots), not for ppllong: queue 63 ran the fp16 oracle at W 12,288 (DR6: 3,679.9 MiB after load, under the
device's ~3,723 [measured]; both corpora rc 0). PA2 adds no allocation (G274's test). So the long gate runs at W 12,288 vs
q63's `fp16_w12288.json`, the window the KV8V gates used (q63, q65). Registered as doc drift (draft row below).

## What is reused, and why that is valid
- **q63's fp16 references**: the Q6 session tokens, the W 12,288 oracle, the 583 ppl512 windows and GSM8K D at LO 0.
  **q65's fp16 GSM8K C** (g208q65_fp16_C_56e5ead33316a442). All were run on the pa1 path. Step 1 proves on this binary
  that the default path still gives the same tokens (all three Q6 requests) and the same NLLs (8 ppl windows + 1 long
  window, byte for byte). The preflight already showed both on this binary (DR3, DR11).
- **The RoPE sidecars**: q63's rope13696.bin and the 10,240 table, as in q63 / q65.
- **Cached rows**: a session is reused while `have` says its fingerprint matches (binary, model, arguments, the
  CARTHAGE_* / OMP_* environment, input files). A ppllong run is reused while its `.fp` and `.rc` match, and a GSM8K run
  while its tag (which carries the fingerprint) has run.json rc 0. Anything else is re-measured. Every fingerprint is
  fail-closed: an empty or short one stops the queue.
- **Only candidate arms run** (pa2). The single pa1 rows are the guards and the timed A/B's base arm, which must be
  measured in the same thermal window.

## Budget [estimate from q63 / q65 stamps]
| part | time | source |
|---|---|---|
| unit tests, fp16 session guard, NLL guard, pa2 line | ~7 min | q63 Q6 fp16 row 148 s wall; 6.1 s per ppl window; 103 s per W 12,288 window (q63 DR6) |
| K3 == K0 at 10,096, 6 rows | ~6 min | KV8V-A's 9,900 TTFT 37 s as the pa2 proxy + 128 decoded tokens |
| TTFT A/B, 10 rows + settle waits + 12 s sampling per row | ~32 min | pa1 row ~148 s, pa2 row ~95 s (q63 Q6 fp16 / A walls), settle 45-105 s (q63 log) |
| long NLL pa2 W 12,288, 2 x 16 windows | ~33 min | q65 KV8V-A: 16.3 min per corpus (same PA2 prefill class) |
| ppl512 pa2, 583 windows | ~60 min | q65 59.4 min, q63 fp16 59.3 min |
| GSM8K D pa2 | ~115 min | q63 fp16 D 115 min, q65 KV8V-A D 120 min |
| **look 1 total** | **~4.3 h** | |
| GSM8K C pa2 (only on CONTINUE) | ~100 min | q65 fp16 C 97.6 min |
| **look 2 total** | **~5.9 h** | |

Why over 3 h: it decides the served default for the 7B's prefill (TTFT -27% at 3,952, -40% / -43% predicted at
8,048 / 9,900), and G266's predeclared sequential GSM8K needs at least set D. Each stop is placed where the decision is
already made: a miss at steps 1-5 stops after at most ~2.2 h.

## Decision table
| outcome | decision |
|---|---|
| step 1 fails | the pa1 path changed: no baseline is valid. Explain the change (a new FIXES row) before anything else |
| step 2 or 3 fails | a pa2 bug (not effective, K3 != K0, or nondeterministic). Fix it; no flip |
| step 4 inexact | a pa1 row differs from q63, or pa2 is nondeterministic, or an arm ran the wrong attention. Explain it |
| step 4 disturbed | rerun on a quiet host. Valid rows are reused and only the disturbed rows are re-measured |
| step 4 flip rule missed | pa1 stays. Record the measured ratios and the [calc] model check from ab/verdict.json |
| step 5 misses | pa1 stays. Record the delta |
| GSM8K look 1 FAIL, or look 2 not PASS | pa1 stays. KV8V's precedent applies: the margin is not loosened |
| GSM8K PASS (look 1 or 2) | flip, as the design's second commit (Codex plan #8): `CARTHAGE_BPTS_PREFILL_ATTN` default pa2, dispatch.json `bpts.prefill.attention.pa2` as default, the server's 7B config, and a rollback-to-pa1 test, all together |

After any outcome, register these: the verdicts; ab/verdict.json's predicted vs measured TTFT per length (11.7 / 28.0 /
37.5 s [calc], 15% rule); and engine_predictions.md's rows.

## Preflight (2026-11-13, binary build/carthage-bpts 508f5f33bdc6, tree 3abd559)
GPU rows ran under `tools/measuring_lock.py run --`. Scratch outputs are not kept in the repo. `V` = q63_verdict.py,
`A` = q66_verdict.py.

| DR | command (shape) | output | as expected |
|---|---|---|---|
| 1 | `pytest -q tests/test_q66_verdict.py tests/test_q63_verdict.py tests/test_gsm8k_pooled.py` | 95 passed (q66 alone: 19); ruff + pyright on the new files: 0 | yes |
| 2a | `V same-tokens q63/q6/q6_fp16_k3_r1.json (itself) 3952:128 8048:128 9900:128` | PASS, rc 0 | yes |
| 2b | `V same-tokens q65/fp16_guard.json q63/q6/q6_fp16_k3_r1.json` + the 3 requests | PASS, rc 0 (q65's guard, the exact shape step 1a writes) | yes |
| 2c | `V same-tokens g274/ttft_ab/pa1_r1.json (3952:32) q63 ref` + the 3 requests | FAIL, rc 1 (G292's wrong-shape case is refused) | yes |
| 3a | short GPU rows: session pa2 `3 10240 512:16`, session knob unset, ppllong pa2 one ppl512 window | rc 0, 0, 0 | yes |
| 3b | `A attn pa1 def_short.json` / `A attn pa2 pa2_short.json` | `["pa1"]` PASS / `["pa2"]` PASS | yes |
| 3c | `A attn pa2 def_short.json` / `A attn pa1 q63 q6_fp16_k3_r1.json` (a binary without the line) | `["pa1"]` FAIL / `[]` FAIL (fail closed) | yes |
| 4a | `V same-tokens q65/q6/cap_k3_r1.json cap_k0_r1.json 13552:128` (the cap-row shape) | PASS | yes |
| 4b | `V same-tokens q65/q6/cap_k3_r1.json cap_k3_r2.json 13552:128` (the determinism check) | PASS | yes |
| 5a | `A attn pa2 g274/ttft_ab/pa2_r{1..5}.json pa2_short.json` (six session records, stderr in JSON) | all `["pa2"]`, PASS | yes |
| 5b | `A attn pa2 q65/q6/cap_k[03]_r[123].json` (KV8V records from an older binary) | all `[]`, FAIL | yes |
| 6 | `A attn pa2 pa2_ppl.err` (real pa2 ppllong stderr) / `A attn pa2 q65/q7/kv8vA_ppl512.err` | PASS / FAIL `[]` | yes |
| 7a | `A ttft DIR q63-ref` on q63's real Q6 records: q6_fp16_k3_r1-5 as pa1, q6_A_k3_r1-5 as pa2, unmodified | rc 2: 10 "startup line says []" (fail closed) | yes |
| 7b | same, with `BPTS prefill attention: <arm>` appended to each record's stderr | rc 0. Ratio of medians 0.732 / 0.605 / 0.569, CI [0.724, 0.733] / [0.600, 0.605] / [0.568, 0.570]; pa2 vs [calc] +0.2% / +0.3% / -0.6% (KV8V-A is the model's own proxy) | yes |
| 7c | 7b with pa2_r3.json.disturbed | rc 1, `disturbed: ["pa2 r3"]` | yes |
| 8a | `V have q63 q6_fp16_k3_r1.json BIN 3 10240 --sample-ms 100` + 3 requests (an older binary) | rc 1 (re-measured, never reused) | yes |
| 8b | `V have pa2_short.json` with the pa2 env / without the knob | rc 0 / rc 1 (the knob is in the fingerprint) | yes |
| 9 | `V fp BIN ppllong F items_wt2_12288.txt 12288 512` with / without `CARTHAGE_BPTS_PREFILL_ATTN=pa2` | 3a420a40... / ef1a727d... (distinct, 64 hex) | yes |
| 10a | `V record` on q63's real fp16_w12288 wt2 + src jsonl (step 5a's shape) | "wt2 16 windows, src 16 windows", rc 0 | yes |
| 10b | `V delta fp16_w12288.json <10a> --max-nats 0.05` / `V delta fp16_w12288.json q65 kv8vA_w12288.json` | PASS dNLL +0.00000 / PASS src -0.00029 [-0.00079, +0.00019] | yes |
| 11a | GPU: ppllong knob unset and pa2 on the first 8 ppl512 windows; `A same-nll ppl8_pa1.jsonl q63 fp16_ppl512.jsonl 8` | PASS: pa1 equals q63 byte for byte at 8 / 8 | yes |
| 11b | `A same-nll ppl8_pa2.jsonl q63 fp16_ppl512.jsonl 8` | FAIL, windows 1-8 differ (pa2 is reassociation): per-window dNLL -0.0039 to +0.0065, mean +0.00033 (ln 1.002 = 0.0020); per-token max 0.13-0.38 nats, the same size as G311's logit max 0.27-0.39 [measured] | yes |
| 11c | GPU: ppllong knob unset, one W 12,288 wt2 window (rope13696); `A same-nll long1_pa1.jsonl q63 fp16_w12288_wt2.jsonl 1` | rc 0, "BPTS prefill attention: pa1", 3,679.9 MiB after load; PASS | yes |
| 11d | `V record` on the real 1-window pa2 ppllong output; `V record` + `V delta --max-ppl-ratio 1.002` on q65's 583-window kv8vA jsonl vs q63 fp16_ppl512 | "1 windows" rc 0; "583 windows", PASS -0.00025 [-0.00048, -0.00003] | yes |
| 12 | `V fp BIN gsm8k F reports/baselines/gsm8k_D_ids.json lo0 pa2` (tagfp) | 31f41885... (64 hex: tag g274q66_pa2_D_31f4188527fbad4f on this binary) | yes |
| 13 | hgsm on q63's fp16 D, q65's fp16 C, a missing tag | rc 0, 0, 1 | yes |
| 14a | GPU: run.py GSM8K pa2 on 2 D items (tag q66dry_pa2, moved out of reports/ afterwards); `A attn pa2 driver.log` | run rc 0, 20.5 s, peak 3,058 MiB; driver.log line 2 `BPTS prefill attention: pa2`; PASS | yes |
| 14b | `A attn pa2 g208q65_fp16_C_56e5ead33316a442/driver.log` | FAIL `[]` (older binary) | yes |
| 15a | `gsm8k.py pooled --look interim --lower -2 D:<q63 fp16 D>:<q65 kv8vA D>` | -0.81 [-2.42, +0.81] CONTINUE, rc 3 (q65's look 1, reproduced) | yes |
| 15b | `gsm8k.py pooled --look final --lower -2` D as 15a + `C:<q65 fp16 C>:<q65 kv8vA C>` | -1.07 [-2.41, +0.18] FAIL, rc 1 (q65's look 2, reproduced) | yes |
| 16 | `bash -n`; `shellcheck -S warning`; `tools/queue_lint.py` on gpu_queue66.sh | 0 / 0 / 0. At info level the remaining notes are the SC2086 word splitting the queues use on purpose, the same class as gpu_queue65.sh. `make lint` covers no shell files | yes |
| 17 | build stamps (`tools/src_stamp.py check` on the 8 binaries preflight checks) | all 0 | yes |
| 18a | Codex r1 #1, quiet case: `trow` (the script's own snap / since / trow / run_s, extracted by name) on a pa2 session 3952:32 | foreign cores before 0.098, during 0.099 -> not disturbed (the row's 10 OMP threads are excluded) | yes |
| 18b | the same while a foreign process (setsid, not a child) burns 4 cores for 12 s, starting 3.8 s into the 12.9 s row | before 0.173, during 1.669 -> `.disturbed` written. The 1-min load average at the row's end was 1.13, which the load-average rule would have missed | yes |
| 19 | Codex r1 #2, `fpok` on: the real 64-hex GSM8K fingerprint / "ERROR: no binary" / a 16-hex prefix / 64 hex + "x" | accepted / stop / stop / stop | yes |
| 20 | Codex r1 #4: `A ttft` with pa2_r5 missing (real q63-shaped records); `A same-nll` on a truncated jsonl | rc 2 with the diagnostic on stderr, both; DR7a / 7b repeated: rc 2 / rc 0 | yes |
| 21 | Codex r1 #3: the keys of real rows (q63 fp16_ppl512, fp16_w12288_wt2, this binary's ppl8 and long1 pa1) | `['argmax', 'nll']` in all four, so EXCLUDED_FIELDS = () and whole rows are compared; DR11a / 11b / 11c repeated: rc 0 / 1 / 0 | yes |

Not dry-runnable before launch: `preflight` itself. `tools/tree_check.py` refuses while gpu_queue66.sh and
tests/test_q66_verdict.py are uncommitted, so **commit the four new files before launch**.
| 22 | Codex r2 #1: the whole script with every GPU step / gate stubbed (`step`, `idle`, `settle`, `sleep`, `preflight`, `L=true`; `gsm8k.py pooled` echoes its command line and returns CONTINUE at look 1); everything else, incl. the 10 trow rows, tagfp and the GSM8K section, is the script's own text | look 2 runs `pooled ... --look final --lower -2 D:<q63 fp16 D>:<g274q66_pa2_D_31f4188527fbad4f> C:reports/.../g208q65_fp16_C_56e5ead33316a442:<g274q66_pa2_C_83ffe8560465c3da>`. The same harness on the round-1 script gives `C:0.077:...`, a load number as the C baseline: the bug is reproduced and fixed | yes |
| 23 | Codex r2 #2: `A rowload 4 4` / `0.098 0.099` (DR18a) / `0.173 1.669` (DR18b) | disturbed rc 1 / quiet rc 0 / disturbed rc 1 | yes |
| 24 | Codex r3 #2, quiet: the final `trow` (sampler + `burst`, extracted by name) on a real-length pa2 A/B row (3952 / 8048 / 9900 : 128, 95 s) | base 0.074-0.09 foreign cores, peak 2 s window 0.44-0.54 (two runs) -> not disturbed; the row's own tree averages 8.0 cores and is subtracted; the 1-min load average at the row's end was 7.5-8.1 (the reason the load average cannot be used) | yes |
| 25 | the same row, a foreign 8-core 10 s burst (setsid, not in the tree) at 33.2-43.2 s, inside the first request (25.9-48.6 s) | peak 8.23 -> `.disturbed`. The row-average rule of r1 would have read 0.70 < base + 1 and missed it. The first request's wall time grew from 16.6 to 22.7 s | yes |
| 26 | Codex r3 #1: the tokens_sha256 of 38 real session records (q63 q6, q65 guard / cap) | all 64 lowercase hex; DR7a / 7b repeated: rc 2 / rc 0 | yes |
| 27 | Codex r3 #3: byte-for-byte `same-nll` on the real files (DR11a / b / c) | rc 0 / 1 / 0 | yes |
| 28 | the stubbed CONTINUE path (DR22) repeated with the final script | look 2 `C:<q65 fp16 C>:<g274q66_pa2_C_...>`; no sampler left running (an earlier run of this stub harness left 10 orphaned samplers, because its `python3` stub is a shell function: the sampler now also stops on a stop file, when its root pid is gone, or after 3 h) | yes |

## Codex round 1 (2026-11-13; all four accepted, tests first)
1. The host is checked during every timed row as well as before it. The 1-min load average includes the row's own engine,
   so the check uses CPU time instead: foreign cores = (/proc/stat busy jiffies - the queue's own children CPU from bash
   `times`) / wall. A row is marked `.disturbed` when that reaches its 10 s pre-row baseline + 1, which is settle()'s
   idle + 1 rule (`q66_verdict.py cores` / `rowload`; DR18). This costs 10 s per row (~2 min in all).
2. A fingerprint must be exactly `^[0-9a-f]{64}$`, the full sha256 that q63_session.fingerprint prints, before any cache
   lookup (`fpok`, in pl and tagfp). Session rows use `have`, which compares inside Python, so a bad value there means a
   re-measure, never a reuse (DR19).
3. `same-nll` compares complete rows. A real row is `{"nll", "argmax"}`, so nothing is excluded (DR21).
4. A missing round, a malformed record or a bad argument exits 2 with the diagnostic on stderr (DR20).

## Codex round 2 (2026-11-13; both accepted, tests first)
1. The timed rows' result variable was `FC`, which is also the q65 fp16 C reference path. On CONTINUE, look 2 would have
   been given a load number as its C baseline (DR22). The load helpers now use only `Q66_*` globals, their scratch values
   are `local`, and `readonly REF FD FC GR` means no later step can overwrite a reused reference path. I grepped every
   assignment in the script: the other repeated names are function locals, or loop variables that functions shadow
   with `local`.
2. `rowload` also requires the baseline itself to be idle: below 1.0 foreign core, settle()'s idle + 1 rule. An idle
   host measures 0.10-0.17 (DR18). So `rowload 4 4` is disturbed (test and DR23).

## Codex round 3 (2026-11-13; all accepted, tests first)
1. Every tokens_sha256, in the reference and in every row, must match `^[0-9a-f]{64}$`. Null, empty or short hashes
   exit 2.
2. Per-second sampling replaces round 1's row average, which diluted short bursts. A background sampler (`sample`, a child
   of the queue shell) records each second /proc/stat's busy jiffies and the CPU (utime + stime + cutime + cstime) of the
   queue shell's process tree, read children before parents. `burst` marks the row disturbed if the 10 s baseline is not
   idle, or if any 2 s window reaches baseline + 1. A sampler gap > 3 s or too few samples is malformed: the row is marked
   disturbed (fail closed). The per-process subtraction proved reliable on real rows (DR24 / 25), so no alternative was
   needed. The cost is 12 s per timed row (~2 min in all). This supersedes round 1's `cores` / `rowload`, which are
   removed.
3. `same-nll` validates each line as JSON, then compares the original lines byte for byte. Key order, 1.0 vs 1.00 and
   spacing all fail.

## Result
(the queue has not run)

## Codex round 4 (declined, with the bound)
#1: a foreign load just under the threshold for about 2 s can be diluted below it at the sampler's 1.49 s worst-case
cadence. Declined. The sampler has a stated resolution limit: it can miss up to about 1.2 foreign cores for at most about
3 s, which is at most about 3.6 core-seconds of host CPU [calc]. Prefill is GPU-bound. On a timed row of 12 s or more,
that is under 1% of TTFT [calc], against a flip margin of 15% (median ratio <= 0.85 at 3,952) over 5 interleaved rounds
with a CI below 1.0 at every length. Load that big enough to matter is caught: an 8-core burst for 10 s peaked at 8.23
(DR25).
