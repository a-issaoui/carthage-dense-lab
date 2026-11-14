# Queue 65: the KV8V family-A gates and the sequential GSM8K (FIXES G285, G266), 2026-11-12

Script: `research/n5/gpu_queue65.sh`; results: `research/n5/results/q65/`; verdicts: queue 63's
`q63_verdict.py` (tests/test_q63_verdict.py) and `bench/baselines/gsm8k.py pooled` (tests/test_gsm8k_pooled.py).

## Why
Queue 63's Q6 selected family A (A / B decode 1.044 [1.015, 1.053] at 10,240) [measured]. A's greedy tokens differ from
B's at every Q6 length (q63/q6 token hashes), so the KV8V evidence queue 63 gathered with B (Q5, Q7) does not transfer.
G285's engine change makes auto resolve to A on this GPU (a new binary), so the KV8V rows are re-measured on it. KV8V
is the 7B's TTFT lever: 37.3 s vs fp16's 65.5 s at 9,900 tokens (G284) [measured].

## What is reused, and why that is valid
- **q63's fp16 references** (the 12,288 long-NLL oracle, the 583 ppl chunks, GSM8K D at LO 0). G285 changes only how
  KV8V's auto picks a family; fp16 mode never reads it (family_ 0, family_auto_ false). Step 1 checks it: a fresh fp16
  run at 3,952 / 8,048 / 9,900 (q63 Q6 fp16 r1's three requests) on the new binary must reproduce q63's Q6 fp16 tokens, else the queue stops.
- **q63's RoPE sidecar to 13,696** and its checked 583 ppl windows.

## The sequential GSM8K (G266)
- Non-inferiority, margin -2.0 points, on paired items (candidate - base).
- Pocock, 2 looks, overall two-sided 0.05: 0.0294 per look (Pocock 1977, Biometrika 64(2) 191-199, table 1), so
  each look's CI is 97.06% (bootstrap, stratified by set, 10,000 resamples, seed 0).
- Look 1: set D (619). Look 2: sets C (500) + D pooled (1,119), only if look 1 is undecided.
- PASS: lower bound >= -2.0. FAIL: upper bound < -2.0, or still undecided at look 2.
- Queue 63's family-B D result, re-scored this way: -0.65 [-2.26, +0.97] -> CONTINUE (it is not a look of this test:
  family A is a new candidate).
- Look 1 is read on D: queue 63 already looked at D with family B. A and B are different candidates; the gate's
  interval is computed on A's own paired diffs, so B's look does not spend this test's error. Recorded here because a
  reviewer may ask.

## Budget [estimate from queue 63's stamps]
| part | time |
|---|---|
| unit tests, fp16 guard, specplain | ~5 min |
| Q5 at 13,696 (3 cold starts + nsys) + K3 == K0 at the cap (3 rounds) | ~25 min |
| long NLL W 12,288 (wt2 + src) | ~35 min |
| 583 ppl chunks | ~60 min |
| GSM8K D, KV8V-A | ~115 min |
| look 1 total | ~4.0 h |
| GSM8K C, fp16 + KV8V-A (only if look 1 continues) | ~190 min |
| look 2 total | ~7.2 h |

Over 3 h because it decides the served default, and the GPU would otherwise be idle while the Claude Code backend is
written (CPU only). No row is timed, so CPU work (builds, tests, reviews) may run beside it.

## Deviations from queue 63
- Q5 runs at the cap 13,696 only (queue 63 certified it with B; A adds the DT1 scratch, in the VRAM model). A miss
  stops the queue: the model is wrong, explain it before descending.
- The profiler and timed rows are not repeated (Q6's selection stands; A's cap speed was measured in q63's cap rows).
- Q7 failures do not stop the queue: every row is information, and the served default needs all three gates.

## After the queue
- PASS on all three gates: KV8V-A becomes the 7B's served default (bench/baselines/engines.py and the server's 7B
  config: CARTHAGE_BPTS_KV=kv8v, CARTHAGE_BPTS_CERT = q65/q5/cert.json copied to a tracked place), with LO checked
  against the admission model (G269).
- Any FAIL: fp16 stays the default; TTFT lever 1 becomes fp16 prefill on PA2 (reassociation tier).
- Register: the verdicts, any 15% model miss, and engine_predictions.md's predicted-vs-measured rows.

## Result (2026-11-13 00:27, rc 1) [measured]
Third launch (the first two stopped on queue-script bugs, G292 / G293; attempt 1 kept in `results/q65_attempt1_g292/`).
| gate | result |
|---|---|
| fp16 guard (3,952 / 8,048 / 9,900 == q63 Q6 fp16) | PASS: q63's fp16 references valid on this binary |
| specplain KV8V auto, family | PASS, family A |
| Q5 at 13,696 through auto (A), certificate | PASS |
| K3 == K0 at the cap, 3 rounds; all six cap runs family A | PASS |
| long NLL W 12,288 (wt2 + src) vs fp16, +0.05 nats | PASS |
| ppl512, 583 windows vs fp16, ratio <= 1.002 | PASS |
| GSM8K look 1, D (619): -0.81 [-2.42, +0.81] | CONTINUE |
| GSM8K look 2 (final), C + D (1,119): **-1.07 [-2.41, +0.18]** | **FAIL** (non-inferiority at -2.0 not shown) |

Per set: C fp16 85.6% (428 / 500) vs KV8V-A 84.2% (421); D fp16 84.8% (525 / 619) vs KV8V-A 84.0% (520); queue 63's
family B on D: 84.2% (521). Both sets lean the same way (-1.4, -0.8 points).

**Decision (as written before the queue):** fp16 stays the 7B's served default; KV8V stays opt-in (`CARTHAGE_BPTS_KV=kv8v`,
auto = family A on this GPU). The margin is not loosened. TTFT lever 1 is now fp16 prefill on PA2 (G274, reassociation
tier), then the order the user set on 2026-11-12: every speed step before GATE #1 (FIXES Order).
