# N5 G204 Stage 2: the 7B requant after R1 (plan, 2026-11-10)

## Where R1 left it (measured, research/n5/results/q56, q57)
Candidate C1 = act-order + MSE body, GPTQ W4 g128 head (qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin); served S0 =
qwen2.5-7b-bpts-gptq-had.cbin; reference Q = llama.cpp Q4_K_M.
- WikiText-2 ppl, paired over 583 chunks: C1 / Q 0.9721 [0.9694, 0.9749]; C1 / S0 0.9661 [0.9636, 0.9686]. The body alone
  (RTN head) / Q 0.9995 [0.9964, 1.0025]: the head gives -2.7%, ~7x its estimate.
- GSM8K D (619, paired): C1 - Q = -0.6 [-3.4, +1.9] (gate >= -3 missed by 0.4); C1 - S0 = +1.6 [-1.5, +4.7].
- Exact (speculative == plain); K3 34.47 vs 33.88 tok/s (+1.7%, 3 runs each); acceptance 0.695 -> 0.715.
R1's single gate mixed two decisions: (i) which file Carthage serves, (ii) the L1 claim "at parity with Q4_K_M".

## Decision 1: split the promotion rule (no new measurement)
- (i) Serve rule = non-inferiority to the served file on both quality axes and no speed / exactness regression:
  ppl ratio vs S0 CI upper bound <= 1.0, GSM8K D vs S0 lower bound >= -3, exactness, K3 tok/s within -2%.
  C1 passes it on the existing data (0.9686, -1.5, exact, +1.7%), so C1 becomes the served file: the engine table
  (bench/baselines/engines.py carthage-bpts-q25-7b), the tests' CBIN path, the RoPE sidecars (rope8192 / rope10240 are
  config-derived, regenerated / checked for C1) and models.sha256.
- (ii) The L1 parity claim keeps R1's gates vs Q (ppl CI <= 1.0 AND GSM8K D lower bound >= -3): not yet met; reports say
  "ppl ahead of Q4_K_M, GSM8K D -0.6 [-3.4, +1.9], parity not shown".
Rationale: S0 is dominated by C1 on every measured axis; keeping a worse file served to protect a claim C1 does not make is
not a quality decision. Risk: the serve rule is set after seeing the data - mitigated by it being strictly weaker than R1's
and stated against the incumbent, the standard non-inferiority shape.

## Decision 2: R2, aimed at GSM8K (the axis that missed)
The head's 7x miss suggests WikiText fit. R2 = R1 with a domain-mixed calibration: 128 x 512 tokens split WikiText-2
train / GSM8K train questions + solutions (not test; set D are test items) / a code or chat sample present locally,
same seed. Gate: R1's (ii) vs Q, plus ppl not worse than C1 by more than 1% (some WikiText fit given back is expected).
Prediction [estimate]: GSM8K +0 to +1.5 points vs C1; ppl +0.3 to +1.5% vs C1. Cost: GPTQ 86 min + convert 8 + patch 1 +
ppl 80 + GSM8K 100 min: ~4.6 h GPU, one queue. Only if a mixed calibration source passes a licence / leakage check (GSM8K
train is MIT; it must not contain D's items - checked by id and by text hash).

## Order
Decision 1 first (CPU edits + a short GPU check: the tests on C1, the RoPE sidecar check), then R2's offline prep (the
calibration builder + its leak test, tests first), then R2's queue. G214 / G213(b1) speed work can interleave on CPU.

## Plan review, Codex round 1 (2026-11-10): 11 findings, dispositions (this section supersedes the text above where it differs)
- P1 #1 / #2 (post-hoc rule, "dominance"): accepted. The dominance claim is withdrawn. The serve rule is FROZEN here, before any
  confirmation run, and R1's data are exploratory for it. Confirmation set: GSM8K C (reports/baselines/gsm8k_C_ids.json, 500
  items, items_sha256 cfbb5088...f7ff, ids_sha256 bcbdbf44...cf2d6cf, fixed 2026-10-25, seed 20261025): no 7B file has ever been
  run on it (reports/baselines/runs/carthage-bpts-q25-7b has gsm8k/d1 only) and it played no part in C1's quantization.
  **Serve rule (frozen):** C1 replaces S0 iff, on GSM8K C run in one queue at the served config (bench/baselines/run.py, K3, the
  carthage-bpts-q25-7b env), the paired accuracy delta C1 - S0 (percentage points, bench/baselines/gsm8k.py score: paired
  bootstrap, seed 0, 95%, two-sided) has a lower bound >= -3, AND exactness (specplain, both files) holds, AND K3 throughput
  C1 / S0 has a 95% lower bound >= -2%. Throughput [measured, queue 56, 3 runs each, Welch t]: +1.85%, CI [+1.31%, +2.39%] -
  measured under R1's pre-registered -2% tolerance. No retry: a miss keeps S0 and closes Stage 2 Decision 1.
- P1 #3 (exactness binding): the queue preflight pins each file's sha256 (models.sha256) and every run.json records the
  artifact sha256 and resolved path; the specplain prompts and the K / tau / LO-cache settings are the served config, logged.
  Frozen expected outputs from a pre-conversion model do not exist for a requant (the weights differ by design); the
  round-trip check (G216) binds the cbin to its GPTQ source bit-exactly instead.
- P1 #4 (switch surface): before switching, `git grep qwen2.5-7b-bpts-gptq-had` gives the inventory; every hit is switched or
  stated as historical; S0 and its pin stay as the rollback; the switch commit runs the 7B tests on C1.
- P1 #5 / #6 / #7 / #8 / P2 #10 (R2): R2 is PARKED. D is now development evidence and C is spent by the confirmation above;
  A and B (200 items) are too small for a -3 point bound (half-width ~5 points [calc]). R2 needs an untouched, pre-manifested
  evaluation set first (FIXES row), then its own plan with the exact calibration manifest, leak checks and the frozen serve
  rule against the then-incumbent.
- P1 #9 (labels / pins): the frozen rule above states statistic, level, method, units and direction; C1, S0 and Q are pinned
  by sha256 (models.sha256; Q in reports/baselines/runs/llamacpp-q4km-q25-7b/.../d2/run.json).
- P2 #11 (RoPE sidecars): rope8192 / rope10240 are reused for C1 only if their generator's inputs (config rope_theta,
  head_dim, the length) are identical in C1's header (they are config-only: checked by the switch commit, no regeneration).

## Outcome (queue 58, 2026-11-10, measured)
GSM8K C at the served config: S0 84.6% (423 / 500), C1 84.8% (424 / 500); paired C1 - S0 +0.2 points [-2.8, +3.2] (seed 0, 95%):
the lower bound -2.8 >= -3 passes; exactness and K3 passed in queue 56. By the frozen rule C1 is the served file
(reports/baselines/gsm8k/carthage-bpts-r1gh-q25-7b_vs_s0.json; FIXES G204 (6)). Switch: the `git grep` inventory gave engines.py,
runtime/native_bpts.py, 15 test files and README (switched) and research/x5 + queues 56-58 (historical, unchanged); the RoPE sidecars
are symlinked (identical inputs); S0 stays pinned as engine carthage-bpts-s0-q25-7b. The tuning entry's staleness is G220.
The L1 parity claim vs Q4_K_M stays open (GSM8K D -0.6 [-3.4, +1.9]).
