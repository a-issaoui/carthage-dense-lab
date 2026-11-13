# Queue 68: GATE #1 - step 1's read-out and attribution (2026-11-13)

Q1 `release_gate.py check r2 --sanitize` (18:01-18:54) -> `reports/release/check-r2-43b809af56e8.json`: verdict FAIL with
19 of 38 checks differing; all 12 Compute Sanitizer runs clean (memcheck / initcheck / racecheck / synccheck x golden /
production / C ABI); library kernels = executable's; candidate unchanged during the run. The queue stopped (by design).

## Why it differs: expected, not a fault
r2 was frozen 2026-11-08. Since then two commits change dense numerics in the reassociation tier (the others are
byte-identical by their own records: G191 step 2's canonical slices, G192, G197, G202, G288, G289):
- G168's flip (cf12060): the long-attention switch at the measured position (gated by queue 54: GSM8K +0.0 [+0.0, +0.0]
  on 1.5B / 3B, NLL at the changed positions neutral);
- G196 (1956c0e): DT1F's schedule from the cost model (short class GB / parts / tiles, the switch, the long parts); its
  quality gate was left for this Tier 2 gate.
Every differing check is an FP16 configuration (default_fp16, rec_fp16, the 0.6B W6 model, the shipped 1.5B / 3B); the
golden tiny model and every KV8 / KV8V configuration are byte-identical to r2: consistent with FP16 attention only.
The plan of GATE #1 (FIXES Order, step 5) was "release gate r2 ... then the r3 freeze"; queue 68 wrongly treated byte
identity to r2 as the pass condition (FIXES G347).

## G196's quality, measured (`attrib/llscore_ab.sh`, `attrib/llscore_ab.txt`)
llscore (WikiText-2 32 items x 128 continuation tokens, scored in 16-row decode steps = DT1R, the path G196 sets) with
release r2's carthage-native vs the candidate, default environment:
| model | items identical | d log-lik per token, mean (sd over items; SE ~ sd / sqrt 32) | NLL r2 -> candidate |
|---|---|---|---|
| 0.6B production (16 / 8 heads) | 0 / 32 | -0.000006 (sd 0.0049) | 3.45563 -> 3.45563 |
| 0.6B W6 quality artifact | 0 / 32 | -0.00056 (sd 0.0049) | 3.45391 -> 3.45447 |
| 1.5B shipped (12 / 2) | **32 / 32** | 0 | identical |
| 3B shipped (16 / 2) | 0 / 32 | +0.00093 (sd 0.0054) | 2.55363 -> 2.55271 |
The 1.5B is byte-identical as G196's record predicts (its rule picks the old table's schedule on 12 / 2). Every change
is within one standard error of 0: no systematic effect. Together with queue 54's GSM8K +0.0 [+0.0, +0.0] for the same
class of change (dense attention reassociation) on the same models, this is G196's quality evidence; no GSM8K run
(the user, 2026-11-13: "no long processes to validate things that can be fast calculated").

## Next
Freeze r3 (the candidate, = this commit's build) as the byte-identical baseline; queue 68b: EC1 v1 validation + the full
suite (one process per file).
