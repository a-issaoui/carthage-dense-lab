# G333 (2): the gate of the reassociation tier on a model whose greedy tokens are not stable (plan, 2026-11-13)

Written after queue 66 failed G266's GSM8K gate (-0.98 [-2.23, +0.18], margin -2.0) and the user asked whether GSM8K is
a sound instrument for this decision. **This changes a gate after a candidate failed it. Every threshold below is
written and committed before the new quantities are computed (R1's RMS, R3's split, the task-text run), and the plan
goes through `codex-review --plan` before any of them is used.** Queue 66's verdict stays recorded as it is.

## The problem with the old gate (evidence, all in research/n5/results/q66/)
- A reassociation-tier change keeps the math and changes the rounding order. PA1 and PA2 are two such orders; neither
  is the reference. Against an fp64 attention both have the same max error at the 7B shape (0.000972, G333 (1)).
- The 7B amplifies rounding-level differences at its A8 activation quantiser: greedy agreement pa1 vs pa2 is 98.54% per
  token and 39 of 1,119 GSM8K items change right / wrong (3.5%) [measured]. On the dense 1.5B / 3B the same tier gave
  GSM8K +0.0 [0, 0] (queue 54), so G266's gate was sound there.
- With 3.5% discordant items the paired SE is 18.7 / sqrt(n) points. At n = 1,119 the 97.06% interval is +-1.2 points:
  the gate fails 7% of the time at a true 0 and 59% at a true -1.0, and separating 0 from -1.0 needs ~2,740 items
  (~16.6 h) [calc, gate_power.txt]. One greedy right / wrong bit per item is the wrong instrument for a 1-point question.
- 14 wins / 25 losses is what a real ~1-point cost gives, and what a neutral change gives in this direction about once
  in twenty. Every candidate so far (pa2, KV8V-A) was paired against the same single fp16 / PA1 run.

## What a reassociation change can and cannot do
A change of rounding order adds a small perturbation to every logit. It lowers accuracy only if the perturbation is
**directed**: on near-tie positions it must move the choice away from the right token more often than towards it. An
undirected perturbation flips as many decisions each way, and the two runs are two equally valid draws. So the gate
measures direction, with instruments that see every scored token instead of one bit per item:

| | instrument | what it detects | resolution |
|---|---|---|---|
| R1 | kernel error vs an fp64 oracle (max + RMS), incumbent and candidate | a less accurate kernel | exact per element |
| R2 | paired NLL, general text and task text | a shift of the reference token's probability | +-0.0002 nats on 149k tokens [measured, q66] |
| R3 | **direction of the argmax flips** on teacher-forced tokens | the directed flip bias itself | ~950 informative flips per 149k tokens [estimate], SE ~1.6% |
| R4 | GSM8K, G266's sequential design | gross damage | +-1.2 points at 1,119 items |

### R3, defined
Teacher-forced windows (`carthage-bpts ppllong`: the first half of each window is prefilled, the candidate's PA2 path;
the scored half runs the unchanged decode-class passes over that KV, the structure of a GSM8K item). Per scored
position, g = the text's token, a = the incumbent's argmax, b = the candidate's. A position is informative when exactly
one of a, b equals g. L = positions the incumbent has right and the candidate wrong, W = the reverse.
Loss share s = L / (L + W); 95% CI by a bootstrap over windows (10,000 resamples, seed 0; windows, not tokens, because
flips inside one window share a prefill). A neutral change has s = 0.5.

Link to the task: an item changes right / wrong only through flips. If flips go against the right token with share s,
the directed part of the accuracy change is (2s - 1) x the item discordance d. With d <= 4.73% (39 / 1,119, Wilson 95%
upper bound) a share s gives at most (2s - 1) x 4.73 points.

## The gate (reassociation tier, any model whose greedy agreement with the incumbent is below 100%)
All four must hold. Thresholds are stated correctness bounds, derived from the tier's existing -2.0-point margin.
1. **R1** on the model's shapes, including a long-key case (M 64 at p0 10,176, 10,240 keys) and a peaked case (key
   sd x4, so a few keys carry the weight): the candidate's max error <= the kernel test's existing bound (4e-3), and its
   RMS error <= 1.10 x the incumbent's on every case. (1.10: both kernels sit on the fp16 output-rounding floor, so
   equal RMS is expected; 10% is the allowance for the differing internal order.)
2. **R2** unchanged from queue 66: ppl512 ratio <= 1.002 and long NLL within +0.05 nats, plus the same ratio bound on
   the task text.
3. **R3** on each text set with >= 400 informative positions: the upper 95% bound of s <= 0.60. At d's upper bound this
   caps the directed loss at (2 x 0.60 - 1) x 4.73 = 0.95 points, half the tier's margin; the other half is the
   allowance for carrying a teacher-forced result over to free-running generation. A set below 400 informative
   positions is reported and does not count as a pass.
   - Operating points [calc, n = 950 informative]: a true s of 0.50 fails < 0.1% of the time; the share the GSM8K split
     would need if it were real, 25 / 39 = 0.64, fails > 99%.
4. **R4** GSM8K as the alarm, same items, looks and level as G266: FAIL only when the interval's upper bound is below
   0 (a detected loss). "Margin not shown" with an interval that contains 0 is no longer a FAIL on its own once R1-R3
   pass. [calc] at 1,119 items a true -2.5 trips the alarm ~98% of the time, -2.0 ~90%, -1.0 ~35%: R4 sees real damage,
   R3 covers what is below its resolution.

Text sets for R2 / R3:
- general: the 583 ppl512 WikiText-2 windows (149,248 scored tokens) - **both arms exist** (q63 fp16 / PA1, q66 pa2).
- task: GSM8K in the benchmark's own format, `Question: ...\nAnswer: <gold solution>\n\n` for the pinned test items in
  set D's order, then set C's (amended before any run: D alone is 97,704 tokens = 380 windows), tokenised as one stream, cut into 512-id windows at stride 256, the last 256 scored; the first 400
  windows (102,400 scored tokens). Both arms are new: ~41 min each [calc, 6.1 s per window measured in q66].
  No test item is trained on (no training exists here); the gold solutions are used only as reference text.

## Application to G274 (pa2), predicted before measuring
- R1: equal max is measured; RMS and the long / peaked cases are new. Prediction [calc]: RMS ratio 1.00 +- 0.05.
- R2: passed on general text (queue 66). Task text prediction: |d_nll| < 0.001.
- R3: prediction s = 0.50 +- 0.035 on each set (a neutral change), informative positions ~950 (general), ~500 (task)
  [estimate: 1.46% discordant tokens, about half with the text's token on one side].
- R4: queue 66's interval -0.98 [-2.23, +0.18] contains 0: no alarm. No new GSM8K run.
- If all four hold: pa2 becomes the 7B's fp16 prefill default (knob default, dispatch.json, server startup line, docs,
  tests, in one reviewed commit; rollback `CARTHAGE_BPTS_PREFILL_ATTN=pa1`). Served effect, already measured in queue
  66: TTFT 16.13 -> 11.76 s at 3,952 tokens, 46.68 -> 28.13 s at 8,048, 65.87 -> 37.29 s at 9,900; VRAM unchanged.
- If R1 or R3 fails: PA2 has a directed error. pa1 stays, and the failing instrument says where to look in the kernel.
- KV8V (precision tier, G266) is not decided by this gate; its ppl512 arm is scored by R3 for information only.

## Work and cost
1. `tools/argmax_direction.py` (R3: windows + two ppllong records -> L, W, s, CI, the implied bound) with unit tests on
   synthetic records (a known split, a window bootstrap that widens with clustered flips, misaligned inputs refused).
2. `native/test_prefill_flash.cu`: RMS next to the max, an `oracle` argument for the long and peaked 7B cases (kept
   out of the sanitizer smoke's `bpts` list).
3. `research/n5/results/g333/g333_items.py`: the task windows (CPU), with a test of the window rule.
4. GPU, one short run under the measuring lock: R1 (seconds), then the task text under pa1 and pa2 (~82 min [calc]).
   Preflight: 2 windows per arm first. The served binary is queue 66's (no engine source changes), checked by hash.
5. Read-out in research/n5/results/g333/README.md: predicted vs measured, then the decision by the rules above.

## Plan review (Codex, 2026-11-13; research/n5/results/g333/codex_plan.txt): the gate is not adopted
Codex returned 14 findings, 4 of them P0. **The P0s are accepted, so this gate decides nothing: queue 66's FAIL stays
binding, pa1 stays the 7B's default, pa2 stays opt-in.** R1-R3 are kept as diagnostics only.
- #1 (P0) accepted: a gate written after its candidate failed cannot promote that candidate. Committing the thresholds
  before the new quantities does not undo the choice of a rule under which queue 66 passes.
- #2 / #3 (P0) accepted: R3 is teacher-forced and per position. It does not bound free-running accuracy, and the
  (2s - 1) x d transfer is not valid (it assumes teacher-forced flips are exchangeable with item-changing flips). The
  0.95-point figure above is withdrawn.
- #4 (P0) accepted: R4 as an alarm would pass a true 1-point loss ~65% of the time. The acceptance rule stays a
  non-inferiority bound.
- #6 / #7 / #8 (P1) accepted as limits of the diagnostics: windows of one stream are not independent units, the task
  stream crosses items, and the 400 / 0.60 thresholds came from the invalid transfer. R3 is reported with its window
  bootstrap as a description, with no pass / fail.
- #9 / #10 / #14 (P1 / P2) accepted: NLL and oracle error are diagnostics; a miss on either is numerical evidence, not
  task-level harm, and the reverse.
- #11 accepted: any result here is for this model file, this binary (508f5f33bdc6) and this GPU only.
- #5 / #12 / #13 apply to a future flip and are carried into FIXES G343: a fresh run of both arms on one binary with
  hashes, a single fixed look, and a staged flip with a tested pa1 rollback.

The only route to a pa2 default is FIXES G343: a preregistered free-running replication on GSM8K items no arm has seen
(the train split), both arms fresh. It is optional idle-GPU work after the MoE step; pa2 is available by knob meanwhile.
Diagnostics read-out: research/n5/results/g333/README.md.
