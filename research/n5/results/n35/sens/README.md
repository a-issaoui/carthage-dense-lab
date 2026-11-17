# N35 KAT stage 2: sensitivity stages S0 and S1 (KAT-Coder-V2.5-Dev, CPU)

Plan: `research/n5/plans/2026-11-17_kat_stage2_format_converter.md`, section 3. S0 = weight error, S1 = branch-output
error on real inputs, per tensor class. Nothing here is a gate: the ranking is a set of hypotheses for S2, whose paired
delta-NLL decides. No GPU, no engine file edited.

    CUDA_VISIBLE_DEVICES="" nice -n 19 python3 -B -P q35_sens.py run ../route/seqs10.json MODEL_DIR SCRATCH_DIR
    python3 -B -P q35_sens.py table SCRATCH_DIR .

| File | Content |
|---|---|
| `q35_sens.py` | the study (run: resumable, layer by layer; table: the summaries) |
| `prediction.json` | run time and RSS, written before the run |
| `sens_summary.json` | per class and width: S0, S1, head, embed, timing |
| `sens_layers.json` | every per-layer record (per expert for S0) |

## Method (the cheaper readings, where the plan is open)
- Quantiser: `runtime.qlinear.quantize_weight` then `dequantize_weight`, in row chunks; equal to the writer's
  `tools/convert_q35.quantize_rows` on layer 0 `dn_z` [measured, bit-equal]. W4 has offsets, W8 is symmetric. The plan's
  **symmetric W4 column is not measured**: the shared quantiser has no such form (G508) and no second quantiser was written.
- Widths: S0 at W4 g128 (default), W4 g64, W8 g128, W8 g64; S1 at the first three. fp16 against fp32 is not redone
  (G503 / G506).
- S1 is **local**: the fp32 `FloatOracle` gives the reference stream; at each layer the same layer is rerun on the
  reference input with one class replaced. Error = |branch_q - branch_ref|_F / |branch_ref|_F over the scored tokens
  (branch = the mixer's or the MLP's contribution), also relative to the stream |x_out|_F. Errors do not propagate:
  that is S2. `stream rss` = root-sum-square over layers of the stream-relative error, the ranking key (a class
  present in 40 layers adds up more than one present in 10).
- Sample: `validate` whole (3,224 tokens) + `median` 872 tokens past the shared 1,238-token prefix: 5,334 tokens run,
  4,096 scored, the prefix scored once [measured].
- Experts: S1 at W4 only (the plan's rule), all 8 experts per token quantised together. S0 at W4 g128 on every
  routed expert of every layer: 10,227 of 10,240 (at least 253 of 256 routed per layer) [measured]. S0 at W8 on
  16 experts per layer, expert (16 j + layer) mod 256: 640 of 10,240.
- Detail layers (layer % 5 == 0: 6 DeltaNet, 2 attention) also carry: experts g64, the per-part passes (experts
  gate / up / down, shared gate / up / down, `dn_qkv` rows q / k / v). This trim kept the run inside its budget.
- Head: final hidden state at every 8th scored position (512 positions), head-only quantised. Embed: rows of the
  scored tokens. CLIP_SEARCH: layer 0 only, W4 g128.

## S0: weight error does not separate the classes [measured]
Median over layers of the relative Frobenius error (max in brackets):

| Class | W4 g128 | W4 g64 | W8 g128 | W8 g64 |
|---|---|---|---|---|
| sh_gate | 0.121 (0.136) | 0.104 | 0.0083 | 0.0073 |
| sh_up | 0.118 (0.124) | 0.102 | 0.0080 | 0.0071 |
| v | 0.117 (0.161, layer 39) | 0.101 | 0.0080 | 0.0070 |
| sh_down | 0.114 (0.155, layer 39) | 0.099 | 0.0077 | 0.0068 |
| k | 0.113 (0.139, layer 39) | 0.099 | 0.0077 | 0.0068 |
| dn_qkv | 0.110 (0.116) | 0.097 | 0.0074 | 0.0066 |
| dn_z | 0.109 (0.117) | 0.096 | 0.0073 | 0.0065 |
| dn_out | 0.108 (0.116) | 0.095 | 0.0072 | 0.0065 |
| q / q_gate / o | 0.107 (0.114) | 0.094 | 0.0071 | 0.0064 |
| lm_head | 0.106 | 0.093 | 0.0071 | 0.0064 |
| experts gate / up / down | 0.101 / 0.101 / 0.100 (0.152 / 0.131 / 0.178) | 0.091 / 0.091 / 0.090 | 0.0066 | 0.0060 |
| embed | 0.101 | 0.090 | 0.0066 | 0.0060 |

Every class sits at 0.10-0.12 at W4 g128. g64 lowers the error by 10-14%, W8 by about 15x. Worst single experts: layer 0
expert 25 `down` 0.178, layer 0 expert 252 `gate` 0.152. S0 separates widths, not classes; S1 does the ranking.

CLIP_SEARCH on layer 0, W4 g128: `dn_qkv` 0.1004 -> 0.0950, `dn_out` 0.1099 -> 0.1040, experts `down` 0.1169 -> 0.1074
(-5 to -8%) for 3.3x the quantisation time (2.55 s against 0.78 s on the timed tensors) [measured].

## S1: the ranked table [measured], with the cost of W8 [calc, the plan's inventory]
| Rank | Class | Layers | Stream rss W4 g128 | Branch median (max, layer) | W4 g64 rss | W8 g128 rss | W8 extra resident | rss removed per MiB |
|---|---|---|---|---|---|---|---|---|
| 1 | dn_out | 30 | 0.243 | 0.111 (0.203, 0) | 0.212 | 0.016 | +116.2 MiB | 0.0019 |
| 2 | experts | 40 | 0.180 | 0.105 (0.134, 24) | see below | W4 only | (g64: +1,007 MB host RAM) | - |
| 3 | shared | 40 | 0.169 | 0.079 (0.109, 39) | 0.144 | 0.012 | +58.1 MiB | 0.0027 |
| 4 | dn_qkv | 30 | 0.159 | 0.112 (0.143, 26) | 0.138 | 0.011 | +232.5 MiB | 0.0006 |
| 5 | v | 10 | 0.148 | 0.139 (0.195, 3) | 0.127 | 0.010 | +4.8 MiB | 0.029 |
| 6 | o | 10 | 0.144 | 0.138 (0.161, 19) | 0.127 | 0.010 | +38.8 MiB | 0.0035 |
| 7 | dn_z | 30 | 0.101 | 0.067 (0.096, 8) | 0.088 | 0.007 | +116.2 MiB | 0.0008 |
| 8 | q | 10 | 0.064 | 0.065 (0.079, 23) | 0.055 | 0.004 | +38.8 MiB | 0.0015 |
| 9 | q_gate | 10 | 0.055 | 0.056 (0.068, 11) | 0.047 | 0.004 | +38.8 MiB | 0.0013 |
| 10 | k | 10 | 0.045 | 0.046 (0.052, 11) | 0.039 | 0.003 | +4.8 MiB | 0.0088 |

`rss removed per MiB` = (W4 g128 rss - W8 g128 rss) / extra MiB [calc]. W8 totals: DeltaNet +465.0 MiB, attention
+125.9 MiB, shared +58.1 MiB, head +234.9 MiB [calc], equal to the plan's variant table.

Inside the classes (detail layers only, W4 g128, stream rss over those layers) [measured]:
- `dn_qkv` (6 layers): whole 0.067; v rows 0.060, q rows 0.022, k rows 0.019. The v half carries the class;
  W8 on the v rows alone would cost +116.2 MiB [calc] (4,096 of 8,192 rows).
- experts (8 layers): whole 0.075; down 0.051, up 0.040, gate 0.039. g64: 0.067, 11% lower than g128.
- shared (8 layers): whole 0.057; down 0.041, up 0.033, gate 0.021. g64: 0.049.
- `dn_out`: layer 0 alone is 0.168 of the stream (the mixer is 0.83 of the stream there); without layer 0 the class
  rss is 0.176 [calc]. Last layers 33-38: 0.035-0.055; the rest 0.021-0.029.
- shared: layer 39 alone is 0.090; the rest 0.013-0.035.
- experts: 0.020-0.039 in every layer, rising with depth.

Head alone, 512 positions (reference NLL 1.261 nats) [measured]:

| Width | Logit error (centred) | KL, nats | Top-1 changed | Delta-NLL (iid s.e.m.) |
|---|---|---|---|---|
| W4 g128 | 0.111 | 0.0057 | 11 of 512 | -0.0087 (0.0065) |
| W4 g64 | 0.098 | 0.0040 | 9 | -0.0074 (0.0052) |
| W8 g128 | 0.0075 | 0.00002 | 0 | +0.0003 (0.0004) |

The head's delta-NLL at W4 is not distinguishable from zero here (the s.e.m. assumes independent tokens, so it is too
small). Embed, error on the rows of the scored tokens: W4 g128 0.147, W4 g64 0.116, W8 g128 (default) 0.0122,
W8 g64 0.0097, f16 9e-8 [measured].

## Classes worst at W4
By accumulated stream error: `dn_out`, the experts, the shared expert, `dn_qkv` (its v rows), attention `v` and `o`.
By error per branch: attention `v` and `o` (0.139 / 0.138 median), then `dn_qkv` and `dn_out` (0.11). Least sensitive:
`k`, `q_gate`, `q`, then `dn_z`. In both mixers the value and output projections dominate; query and key are 2-3x lower.

## Recommendation for S2 (hypotheses; 4.5-5.5 h, 26 runs budgeted)
One run is about 9-11 min at the plan's 46 ms per token on 12-14k tokens [calc]. W8 runs only where the W4 run
trips the rule (upper CI above 0.01 nats), so the list is 14 fixed runs plus at most 6 conditional ones.
1. Everything at the default (W4 g128, embed W8): the additivity reference; if its upper CI is under 0.01 nats, stop.
2. Experts W4 g128, then experts W4 g64 (largest term with no W8 option; g64 predicted to remove about 11%).
3. `dn_out` W4; W8 if tripped (+116.2 MiB). Layer 0 is the first suspect.
4. Shared W4; W8 if tripped (+58.1 MiB, the best large-class ratio).
5. `v` W4; W8 if tripped (+4.8 MiB, the cheapest fix by 10x).
6. `o` W4; W8 if tripped (+38.8 MiB).
7. `dn_qkv` W4; W8 if tripped (+232.5 MiB, the worst ratio; a v-rows-only W8 at +116.2 MiB is the cheaper form, and
   needs a writer change).
8. Head W4 (+234.9 MiB for W8, KL 0.006 nats here).
9. `dn_z`, then `q`, `q_gate`, `k` W4, then embed W8 against f16: expected under the threshold.
Not recommended: CLIP_SEARCH (at most one run, after the list); W8 for `dn_z` / `q` / `q_gate`.

## Prediction against measurement
| Quantity | Predicted [calc / estimate] | Measured |
|---|---|---|
| Layers | 4,198 s | 3,648 s (-13%) |
| Head and embed | 180 s | 115 s (-36%) |
| Total | 4,378 s (73 min) | 3,763 s; wall clock 3,766 s (62.8 min), -14% |
| Peak RSS | at most 9 GiB | 7.56 GiB (head stage; 6.57 GiB in the layers) |

Per layer type: plain DeltaNet 83 s predicted, 76-83 s measured; DeltaNet detail 143 / 123-125 s; plain attention
121 / 77-79 s (-36%: the attention mixer passes were costed as 45% of a layer, the 15 passes took 33 s); layer 0
143 / 278 s (cold page cache, CLIP_SEARCH and the writer-equivalence check were not in the prediction). The total is
inside 15%, two components are not: the per-pass model of the attention mixer and of the head stage is recalibrated
by these figures, not by a new model. Load average at most 8.96 on 8 threads [measured].

## Limits
- Local error, one class at a time, 4,096 scored tokens of two tasks (`validate`, `median`: both belong on S2's fit side).
- The rss key assumes errors of different layers add in quadrature and weigh equally at the output: an assumption.
- Per-part and g64 expert figures come from 8 layers; W8 expert weight error from 640 experts.
- Weight error only; INT8 activations are stage 4.

## Findings (for the register; not registered by this study)
1. Plan section 6 (`research/n5/plans/2026-11-17_kat_stage2_format_converter.md:145,147`) still predicts a file of
   18,708.9 MB and 1,029.6 MiB resident; section 2 gives 18,767.3 MB and 1,085.3 MiB after the f32 correction.
2. Plan section 3 (`:80-81`) says "fitted on 5 tasks, confirmed on the other 5" without naming them.
3. Plan section 3 (`:86`): the S1 metric is open (relative to the branch or the stream; local or propagated).
4. Plan section 3 (`:85`): S0 cannot rank classes (0.10-0.12 everywhere); its symmetric W4 column does not exist (G508).
5. `runtime/qlinear.py:22,33` (`pack_w4` / `unpack_w4`): quantise + dequantise runs at 17-33 M weights/s on 8
   threads [measured]; S2's "plus expert quantisation" is 20-30 s per layer per expert width [estimate], 13-20 min per
   expert variant.
6. `runtime/engine.py:2012` (`FloatOracle._t`): casts the stored tensor to fp32 on every call, per expert and per
   pass, with no cache: a cost repeated over S2's 26 runs.
7. `runtime/qlinear.py:16` (CLIP_SEARCH): -5 to -8% weight error for 3.3x quantisation time on layer 0; the plan's
   section 7 question is answered at S0 level only.
8. Layer 0 `dn_out` and layer 39 shared are outliers (0.168 and 0.090 of the stream): the writer's widths are per
   class, a per-layer width would need a format decision.

# S2: end-to-end delta-NLL per class (KAT-Coder-V2.5-Dev, CPU, 2026-11-17)

Script `q35_s2.py` (`unit`, `preflight`, `run`; resumable, one row per finished run in `q35_s2_results.json`);
`q35_s2_preflight.json` (scoring checks, timed slice), `q35_s2_prediction.json` (written before the long run).

## Method
- Tasks, named in the script before any run: `validate` and `median` are fit (S1 read them), `undo` is held out (the
  plan's S3), the other seven in sorted order alternate fit / held out. Fit: grep, median, rename, slugify, validate.
  Held out: movefn, roman, undo, unique, weekdays (never read here).
- Sample: the shared prefix (1,238 tokens) run once per row, then each fit task from position 1,238 with the DeltaNet
  state restored (split against whole: 7.2e-7 max abs on a hidden state of 3.95 [measured]). 8,906 tokens run per row,
  8,905 scored: 1,237 prefix, 2,909 prompt, 4,759 output. No token cut (FRAC 1.0).
- Metric: paired per-token delta-NLL against the fp32 `FloatOracle`, teacher-forced, the head computed here. Nothing
  vocabulary-sized is stored: each row keeps its final hidden state and the reference logits are recomputed, so KL is
  the exact full-vocabulary KL(reference || row), not a top-k estimate.
- Interval: two-sided 95% t-interval over the five task means (df 4, t 2.7764), clustered by task; the centre is the
  mean of task means. The results file also holds the token-weighted mean and an exact cluster bootstrap (all 5^5).
- Weights: `runtime.qlinear` through `q35_sens.make_qdq`, bit-equal to `tools/convert_q35.quantize_rows`
  [measured, preflight]. Expert dequantisation is lazy, one layer at a time, dropped before the next layer.
- Preflight [measured]: identity row max |delta-NLL| 0.0, KL 0.0, no top-1 change; all-default on a 4-layer slice
  KL 0.077 > 0.

## Rows [measured], output tokens, nats
| Row | delta-NLL | 95% CI | KL |
|---|---|---|---|
| all default | 0.02602 | 0.00722 .. 0.04482 | 0.02623 |
| experts W4 g128 | 0.00809 | 0.00229 .. 0.01389 | 0.00789 |
| experts W4 g64 | 0.00176 | -0.00564 .. 0.00917 | 0.00618 |
| head W4 | 0.00073 | 0.00019 .. 0.00127 | 0.00118 |
| dn_out W4 / W8 | 0.00903 / 0.00477 | -0.00196 .. 0.02003 / -0.00067 .. 0.01020 | 0.00875 / 0.00285 |
| shared W4 / W8 | 0.00468 / 0.00258 | -0.00318 .. 0.01253 / 0.00062 .. 0.00455 | 0.00533 / 0.00183 |
| v W4 / W8 | 0.01253 / 0.00384 | 0.00344 .. 0.02161 / -0.00351 .. 0.01119 | 0.00883 / 0.00202 |
| o W4 | 0.00290 | -0.00360 .. 0.00939 | 0.00536 |
| dn_qkv W4 / W8 | 0.01071 / 0.00139 | 0.00188 .. 0.01953 / -0.00143 .. 0.00421 | 0.00851 / 0.00160 |
| dn_z W4 / W8 | 0.00722 / 0.00379 | -0.00195 .. 0.01640 / -0.00010 .. 0.00768 | 0.00691 / 0.00221 |
| q W4 | 0.00346 | -0.00004 .. 0.00696 | 0.00345 |
| q_gate W4 / W8 | 0.00518 / 0.00223 | -0.00158 .. 0.01193 / 0.00010 .. 0.00436 | 0.00401 / 0.00192 |
| k W4 / W8 | 0.00296 / 0.00315 | -0.00412 .. 0.01003 / -0.00067 .. 0.00697 | 0.00318 / 0.00186 |
| embed W8 | 0.00173 | -0.00284 .. 0.00631 | 0.00174 |
| dn_out W4, layer 0 W8 | 0.00575 | -0.00072 .. 0.01222 | 0.00581 |
| shared W4, layer 39 W8 | 0.00444 | -0.00226 .. 0.01113 | 0.00492 |
| chosen set | 0.01913 | -0.00017 .. 0.03843 | 0.01985 |

24 rows. Reference NLL: 0.115 on output tokens, 3.41 on prompt tokens, 2.22 on the prefix. Prompt tokens are scored
separately in the results file: all default -0.150 +/- 0.063 nats with KL 0.777, so they are not a quality signal.

## Decisions (the rules were fixed in the script before the run)
- Stop rule: not met (all-default upper CI 0.0448 > 0.01), so the full order ran.
- Resolution: the median half-width of the single-class rows is 0.0069 nats, so five clusters resolve 0.01 nats on
  the median row, and the threshold stays 0.01. The margin is thin: the half-widths run from 0.0005 (head) to 0.0110
  (dn_out), and dn_out, shared, dn_z, q_gate and k trip on interval width with an interval that includes zero.
- Tripped (W4 upper CI > 0.01): experts g128, dn_out, shared, v, dn_qkv, dn_z, q_gate, k. Not tripped: head, o, q,
  embed.
- W8 removes more than half: v (69%), dn_qkv (87%), q_gate (57%); experts g64 removes 78% of g128. Not more than
  half: dn_out (47%), shared (45%), dn_z (48%), k (none). Three of those four sit within 5 points of the line, which
  five clusters cannot separate.
- Outlier layers (G515): dn_out with layer 0 at W8 removes 36% of the class's W4 loss; shared with layer 39 at W8
  removes 5%. Neither brings the upper CI under 0.01.
- Chosen set: experts W4 g64, v / dn_qkv / q_gate W8, the rest at the defaults. Resident 1,427,491,328 B =
  1,361.4 MiB against 1,137,986,048 B = 1,085.3 MiB for the defaults: +276.1 MiB [calc, `convert_q35.Model.table`,
  experts and embed excluded]. The g64 expert offsets are file bytes, not counted here.
- The chosen set against all default, paired per token: -0.00689 +/- 0.00462 nats on output tokens [calc from the
  per-token files], better on every task. Its own upper CI (0.0384) is still above 0.01: the set does not meet the
  threshold, and the interval is dominated by the spread between tasks (validate -0.003, slugify +0.034).
- Additivity: fails. The single-class rows of the chosen set sum to 0.0419 nats, the set measures 0.0191 (ratio
  0.46); for all default 0.0692 against 0.0260 (ratio 0.38). Single-class means are mostly noise of the same sign,
  so the sum overstates the set; per-class figures cannot be added to predict a set.

## Prediction against measurement
| Quantity | Predicted [calc] | Re-predicted after pass A [calc] | Measured |
|---|---|---|---|
| Per row (layers + scoring) | 489 s | 410 s | about 415 s (pass B) |
| Pass A (reference + 3 rows) | 2,213 s | - | 1,803 s (-19%) |
| Pass B (11 rows) | 5,894 s | 5,032 s | 5,007 s (-15% / -0.5%) |
| Pass C (9 rows; worst case 13) | 6,029 s | 5,084 s | 3,840 s |
| Pass D (chosen) | 991 s | 915 s | 952 s (+4%) |
| Total | 15,127 s (4.20 h) | 12,834 s (3.57 h) | 11,602 s (3.22 h): -23% / -10% |
| Peak RSS | at most 12 GiB | - | 9.98 GiB (run); 14.23 GiB (preflight) |

The first prediction misses by more than 15%: the timed slice was the first four layers, and layer 0 costs 3x a
later layer on a cold page cache (233 s against 94 s for the same six rows in pass B). The re-prediction used the
whole of pass A and is within 1% on pass B; pass C was costed at its worst case of 13 rows and ran 9. The preflight
process peaked at 14.23 GiB because its identity row holds a second fp32 copy of a layer; the pass A record in the
results file carries that figure for its first four layers. Load average at most 9.79 on 8 threads [measured].

## Limits
- Five task clusters, one prompt prefix, 4,759 output tokens; the held-out tasks are untouched (S3).
- Weight error only, teacher-forced; no greedy-divergence count beyond the top-1 changes in the results file.
- The "more than half" rule decides on means whose intervals overlap; dn_out, shared and dn_z at W8 are undecided
  rather than rejected (W8 costs +116.3 MiB for dn_out and +58.1 MiB for shared [calc]; dn_z not costed here).

## Findings (for the register; not registered by this study)
1. `research/n5/plans/2026-11-17_kat_stage2_format_converter.md:90`: S2 is costed at 4.5-5.5 h for 26 runs; 24 rows
   took 3.22 h [measured] with rows batched per layer and the prefix shared.
2. Finding 5 above (`runtime/qlinear.py:22,33`): expert quantisation is 11 s per layer, 435 s per pass [measured],
   not 13-20 min per expert variant.
3. `runtime/engine.py:2012` (`FloatOracle._t`): S2 overrides it with a per-layer fp32 cache; the oracle itself still
   recasts on every call.
4. The G512 rule's 0.01 nats is at the edge of what five clusters resolve (median half-width 0.0069, dn_out 0.0110):
   S3's held-out tasks should be pooled with these for dn_out / shared / dn_z, or the rule restated on the paired
   difference between sets, which resolves 0.005 nats here.
5. Additivity does not hold (ratio 0.38-0.46): the plan's per-class budget cannot be summed.
6. `tools/convert_q35.py:47` (`DEFAULT_WIDTHS`): the measured set differs from the defaults in experts (g64), v,
   dn_qkv and q_gate (W8).
7. `q35_s2.py:612`: a resumed pass reports the peak RSS of the process that ran its first layers (pass A shows the
   preflight's 14.23 GiB).
8. The layer-0 cold-cache cost (3x) is in neither the S1 nor the S2 slice model; a timed slice should skip layer 0.

# S3: four nested width sets on the held-out tasks (KAT-Coder-V2.5-Dev, CPU, 2026-11-17)

Script `q35_s3.py` (`unit`, `predict`, `dry`, `run`; resumable per split and per layer); `q35_s3_prediction.json`
(written before the run), `q35_s3_results.json`. The study, scoring and statistics are `q35_s2.py`'s, imported.

## Method
- Sets: A = every class W4 g128, embed W8 (the default). B = A + v W8. C = B + experts W4 g64. D = C + dn_qkv and
  q_gate W8 (S2's chosen set).
- Held out: movefn, roman, undo, unique, weekdays, first read here: 12,003 tokens per stream (the prefix once),
  7,766 output tokens. One layer-outer pass of the reference and the four sets, so the inputs are identical.
- Fit: sets B and C run; the reference, A and D are S2's final hidden states, rescored with them (A and D reproduce
  S2's figures to the last digit).
- Per set: delta-NLL on output tokens with the 95% t-interval over five task means (df 4), the exact
  full-vocabulary KL, top-1 agreement with the oracle on output tokens, and the per-token difference to A with the
  same interval. Preflight: unit checks, then a dry run on a slice of the real held-out inputs (148 s) [measured].

## Results [measured], output tokens, nats
| Split | Set | delta-NLL | 95% CI | KL | Top-1 agreement | Set minus A | its 95% CI |
|---|---|---|---|---|---|---|---|
| held out | A | 0.02162 | 0.01399 .. 0.02925 | 0.03007 | 97.27% | - | - |
| held out | B | 0.01201 | 0.00189 .. 0.02214 | 0.02750 | 97.39% | -0.00961 | -0.01912 .. -0.00011 |
| held out | C | 0.01453 | 0.00871 .. 0.02036 | 0.02603 | 97.46% | -0.00709 | -0.01331 .. -0.00087 |
| held out | D | 0.01145 | 0.00195 .. 0.02094 | 0.02204 | 97.70% | -0.01018 | -0.02014 .. -0.00021 |
| fit | A | 0.02602 | 0.00722 .. 0.04482 | 0.02623 | 97.54% | - | - |
| fit | B | 0.01767 | 0.00210 .. 0.03324 | 0.02173 | 97.88% | -0.00835 | -0.01434 .. -0.00236 |
| fit | C | 0.02120 | 0.00097 .. 0.04143 | 0.02267 | 97.69% | -0.00482 | -0.01102 .. 0.00139 |
| fit | D | 0.01913 | -0.00017 .. 0.03843 | 0.01985 | 97.69% | -0.00689 | -0.01151 .. -0.00227 |

- Every set has its upper CI under 0.05 nats on both splits; none has it under 0.01.
- B is better than A, paired, on both splits (all ten tasks have a negative difference); on held out the interval
  only just excludes zero. v at W8 is the one change confirmed out of sample, for +4.8 MiB.
- C is not better than B: its delta-NLL is higher than B's on both splits, while its KL and top-1 agreement are
  slightly better on held out and worse on fit. Experts at g64 are not supported by the delta-NLL.
- D against B: within 0.0015 nats on either split, with a lower KL (0.0220 against 0.0275 held out) and +271 MiB.
- `undo` by position (512-token bins, 335-478 output tokens each): no growth to 5,601 tokens for B, C, D (D: 0.004,
  0.012, 0.004, 0.013, 0.003, -0.001, 0.000, 0.010, 0.037); A's last bin is its highest (0.055) and D's last bin is its highest
  too, on 335 tokens of one task: not evidence of growth, not evidence against it past 5.6k.
- The synthetic 24k sequence of the plan does not exist and five streams of it cost hours on this path: still open.

## Memory [calc]
| Set | Resident MiB | Expert slot B | Expert host bytes | Cache blocks at the budget |
|---|---|---|---|---|
| A | 1,085.3 | 1,671,168 | 17,112,760,320 | 1,031 |
| B | 1,090.1 | 1,671,168 | 17,112,760,320 | 1,028 |
| C | 1,090.1 | 1,769,472 | 18,119,393,280 | 971 |
| D | 1,361.4 | 1,769,472 | 18,119,393,280 | 810 |

Budget: 3,268.3 MiB at a 24,576 context, back-derived from the q36 plan's figures (1,263.8 MiB resident + 480 KV +
63 state + 917 blocks; `research/n5/plans/2026-11-16_q36_kat_engine_family.md:66-67`); the stage 2 plan states none.
Resident from `convert_q35.Model.table` without the experts' slots and the embedding.

## Prediction against measurement
| Quantity | Predicted [calc] | Measured |
|---|---|---|
| Held-out pass (reference + 4 sets) | 3,807 s | 3,590 s (-6%) |
| Fit pass (2 sets, 4 rescored) | 1,950 s | 1,961 s (+1%) |
| Total | 5,757 s (1.60 h) | 5,551 s (1.54 h), -4% |
| Peak RSS | at most 14 GiB | 13.73 GiB |

Load average reached 12.2 on 8 threads during the fit pass [measured]: other work ran on the host.

## Findings (for the register; not registered by this study)
1. G517 fixed: `q35_s2.py:350` records the process id with each layer, `q35_s2.py:462` (`own_peak`) reports only
   this process's records; the S3 dry run asserts it. The per-token top-1 change is now saved (`q35_s2.py:437`).
2. `tools/convert_q35.py:47` (`DEFAULT_WIDTHS`): v at W8 is supported on both splits (+4.8 MiB, 3 blocks).
3. S2's chosen set is not confirmed as a whole: experts g64 (+1,007 MB of host RAM, 57 blocks) and dn_qkv /
   q_gate W8 (+271 MiB, 161 blocks) do not lower the delta-NLL beyond set B on either split.
4. The 0.01-nat rule of G512 is met by no set on either split; 0.05 is met by all.
5. `research/n5/plans/2026-11-17_kat_stage2_format_converter.md:159,208-209`: the 24k synthetic sequence is still
   open, and the plan states no VRAM budget for the cache-block figures of its line 70.
6. The S3 timed rows shared the host with other work (load 12.2): the measuring rule for a quiet host covers GPU
   rows only.
