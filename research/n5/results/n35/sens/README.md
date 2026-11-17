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
