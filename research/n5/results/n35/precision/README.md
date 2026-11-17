# N35 stage 4, P3: the activation convention for the Gated DeltaNet family (Q1)

Plan: `research/n5/plans/2026-11-17_kat_stage4_native_decode.md` (section 0 item 4, package P3, questions Q1 and Q2).
The plan names `stream/q35_stream.py`; the work was assigned to this directory instead.
CPU only. Every number below is in a JSON file here and carries its label: [measured], [calc] or [estimate].

## Decision

**Convention (a) is kept: fp16 stream, INT8 activations into every quantised linear, the DeltaNet projections
included; the state S and the conv arithmetic fp32.** No new kernel.

| Evidence | (a) | (b) | (c) | (d) |
| --- | --- | --- | --- | --- |
| Real model, delta-NLL on output tokens, nats [measured, 2 tasks, 1,254 tokens] | +0.0053 | +0.0069 | +0.0090 | +0.0051 |
| Real model, KL on output tokens, nats [measured] | 0.0019 | 0.0031 | 0.0040 | 0.0024 |
| Tiny model, state error per layer input, median [measured, 64 runs] | 8.9e-3 | 6.5e-4 | 3.3e-4 | 8.9e-3 |
| Tiny model, DeltaNet branch error, median [measured] | 2.1e-2 | 7.7e-3 | 7.6e-3 | 2.1e-2 |
| State error at positions 1,500-2,000 over 250-500 [measured] | 0.996 | 0.997 | 1.005 | 0.996 |
| The same with slow decay (0.999 per token) [measured] | 0.996 | 1.000 | 0.996 | 0.996 |
| New kernels [calc] | 0 | 1 family | 3 | 0 (two template arguments) |

Reading:

- On the real model no convention is separated from another: a minus b is -0.0011 nats, a minus c -0.0019, a minus d
  +0.00005 (paired, output tokens). All four are 6 to 10 times under the 0.05-nat line of `docs/GATES.md` G1.
  With the W4 weights' measured +0.0216 (S3 set A, upper bound +0.0293) the sum for (a) is +0.027, upper bounds
  summed +0.039 [calc, additivity assumed].
- INT8 into the DeltaNet projections does raise the state error, 13.6 times on the tiny model. It stays under 1% and
  **does not integrate**: flat from token 1 to token 2,000, also when the state forgets slowly. The delta rule
  re-reads the state through k at every step, so an error in S is corrected like a value error, not accumulated.
- (d) equals (a) everywhere: writing fp32 from the DeltaNet GEMVs buys nothing. The error is the INT8 input.
- (c) equals (b) within noise: fp32 inside the block buys nothing over fp16 activations.
- The full five-task row (below) passed for (a), and (a) minus (b) is not different from zero: the fallback (b) is not
  built. If G4 fails for (a), (b) is still the fallback, one new GEMV family.

**The two-task rows above are not the gate verdict; the five-task row below is.** G4 (long context) is not measured
on the real model beyond 3,249 tokens.

## Method

`q35_precision.py` runs `FloatOracle`'s layer with the engine's roundings inserted (`emu_layer`); the rounding points
and their source lines are in its docstring. The quantiser is the kernels' rule: per row and 64-wide chunk,
`amax = max(1e-8, max |v|)`, `q = clamp(rint(v * 127 / amax), -127, 127)`, fp32 arithmetic
(`kernels/carthage_qlinear.cu:86-95`, `kernels/cpu_moe.cpp:34-40`). With every switch off the emulation returns the
oracle's bytes (`tests/test_q35_precision.py`, 22 tests).

| Convention | Stream | INT8 outside the mixer | INT8 into qkv, z, out_proj | Mixer GEMV outputs, gated norm | Mixer's h |
| --- | --- | --- | --- | --- | --- |
| a | fp16 | yes | yes | fp16 | fp16 |
| b | fp16 | yes | no (fp16 activations) | fp16 | fp16 |
| c | fp16 | yes | no | fp32 | fp32 |
| d | fp16 | yes | yes | fp32 | fp16 |
| fp16_only (diagnostic) | fp16 | no | no | fp16 | fp16 |
| int8_only (diagnostic) | fp32 | yes | yes | fp32 | fp32 |

Two readings of each run, both against the fp32 `FloatOracle` over the same `.cbin` and rows:

- **local**: every layer runs on the oracle's own input rows, with its own recurrent state. This is the error a
  layer adds, and what its state carries from earlier positions.
- **through the network**: the whole model, teacher-forced on the oracle's ids.

Not emulated: the kernels' summation order and CUDA's `exp` / `rsqrt` (the precision floor, 1.6e-6 to 1.8e-5,
`tests/fixtures/q35_model/tolerance.json`).

## 1. Tiny model, 16 seeds x 4 prompts [measured] (`q35_precision_tiny.json`)

Local, median over 64 runs. Mixer branch error is over the branch; layers 3 and 7 are attention.

| Layer | type | a | b | c | d |
| --- | --- | --- | --- | --- | --- |
| 0 | deltanet | 1.9e-2 | 1.1e-3 | 5.9e-4 | 1.9e-2 |
| 1 | deltanet | 2.0e-2 | 3.5e-3 | 3.4e-3 | 2.0e-2 |
| 2 | deltanet | 2.0e-2 | 5.3e-3 | 5.2e-3 | 2.0e-2 |
| 3 | attention | 1.2e-2 | 1.2e-2 | 1.2e-2 | 1.2e-2 |
| 4 | deltanet | 2.1e-2 | 7.7e-3 | 7.6e-3 | 2.1e-2 |
| 5 | deltanet | 2.1e-2 | 8.7e-3 | 8.6e-3 | 2.1e-2 |
| 6 | deltanet | 2.2e-2 | 9.5e-3 | 9.5e-3 | 2.2e-2 |
| 7 | attention | 1.1e-2 | 1.1e-2 | 1.1e-2 | 1.1e-2 |

The rise of b and c with depth is the fp16 rounding of the stream itself (the stream grows from 1.6 to 4.9 rms while
the branch does not), present in every convention.

| Local figure | a | b | c | d | fp16_only | int8_only |
| --- | --- | --- | --- | --- | --- | --- |
| State S, median (max) | 8.9e-3 (9.7e-3) | 6.5e-4 (7.1e-4) | 3.3e-4 (3.5e-4) | 8.9e-3 (9.7e-3) | 6.5e-4 | 8.9e-3 |
| Conv window, median | 6.1e-3 | 4.2e-4 | 2.1e-4 | 6.1e-3 | 4.2e-4 | 6.1e-3 |
| Layer output over the stream, median over layers | 8.4e-3 | 8.0e-3 | 8.0e-3 | 8.3e-3 | 5.8e-4 | 8.3e-3 |
| Routed set equal to the oracle's | 98.96% | 99.50% | 99.51% | 98.92% | 99.84% | 98.94% |
| State error, tokens 33-40 over tokens 9-16 (40-token prompt) | 1.01 | 0.99 | 0.99 | 1.01 | 0.99 | 1.00 |

Through the network (512 logit rows, 11,648 routed sets per convention):

| Figure | a | b | c | d | fp16_only | int8_only |
| --- | --- | --- | --- | --- | --- | --- |
| Last layer's stream error, median | 2.6e-1 | 1.5e-1 | 1.4e-1 | 2.5e-1 | 2.6e-2 | 2.5e-1 |
| Logits error (Frobenius), median | 2.6e-1 | 1.5e-1 | 1.5e-1 | 2.6e-1 | 1.6e-2 | 2.6e-1 |
| KL, nats, median | 0.084 | 0.033 | 0.027 | 0.089 | 0.0003 | 0.094 |
| Greedy id equal | 340 / 512 | 406 / 512 | 427 / 512 | 338 / 512 | 488 / 512 | 347 / 512 |
| Routed set equal | 74.7% | 86.1% | 86.8% | 75.0% | 97.7% | 75.2% |

The through-network figures are 10 to 30 times the local ones because the tiny model's router is random: the routing
margin is 3e-4 at the first percentile, so a 1% error changes routed sets and each change is an O(1) error
downstream. They rank the conventions; they are not a quality estimate for a trained model (the real row is).

## 1b. Does the state error integrate? [measured] (`q35_precision_growth.json`)

A seeded 2,000-token sequence in 16-row passes, 4 seeds, local reading. "Slow decay" lowers `dt_bias` by 7 in the
reference and in the emulation: decay per token 0.999 at the median (0.49 as converted). The real model's measured
decay is 0.990 at the median of the per-call medians, up to 1.0.

| State error by window | 1-250 | 251-500 | 501-1,000 | 1,001-1,500 | 1,501-2,000 | last / second |
| --- | --- | --- | --- | --- | --- | --- |
| a, as converted | 8.87e-3 | 8.89e-3 | 8.88e-3 | 8.79e-3 | 8.86e-3 | 0.996 |
| b, as converted | 6.44e-4 | 6.48e-4 | 6.43e-4 | 6.46e-4 | 6.47e-4 | 0.997 |
| c, as converted | 3.25e-4 | 3.26e-4 | 3.27e-4 | 3.26e-4 | 3.28e-4 | 1.005 |
| d, as converted | 8.87e-3 | 8.89e-3 | 8.87e-3 | 8.78e-3 | 8.85e-3 | 0.996 |
| a, slow decay | 9.88e-3 | 1.01e-2 | 1.01e-2 | 1.01e-2 | 1.00e-2 | 0.996 |
| b, slow decay | 7.04e-4 | 7.19e-4 | 7.19e-4 | 7.21e-4 | 7.19e-4 | 1.000 |
| c, slow decay | 3.53e-4 | 3.63e-4 | 3.62e-4 | 3.62e-4 | 3.62e-4 | 0.996 |
| d, slow decay | 9.87e-3 | 1.01e-2 | 1.01e-2 | 1.01e-2 | 1.00e-2 | 0.996 |

Rule: "integrates" = last window over second window above 1.5 [estimate]. No convention integrates. Through the
network the greedy agreement does not fall with position either (a: 0.70 in the first window, 0.73 in the last).

## 2. Real model, cut-down row [measured] (`q35_precision_real.json`, `q35_precision_real_slice.json`)

KAT-Coder-V2.5-Dev, fp32 weights (the activation convention alone), held-out tasks `roman` and `unique` whole after
the shared 1,238-token prefix: 3,249 tokens per row, 1,254 output tokens scored. Reference: the fp32 oracle on the
same tokens. The S2 harness (`../sens/q35_s2.py`) runs the streams; the switch is a subclass in the script.

| Output tokens | a | b | c | d |
| --- | --- | --- | --- | --- |
| delta-NLL, mean of the two tasks, nats | +0.0053 | +0.0069 | +0.0090 | +0.0051 |
| t-interval, 1 degree of freedom | [+0.0008, +0.0098] | [-0.0001, +0.0138] | [-0.0281, +0.0461] | [-0.0021, +0.0124] |
| roman / unique | 0.0057 / 0.0050 | 0.0063 / 0.0074 | 0.0061 / 0.0119 | 0.0057 / 0.0046 |
| KL, nats | 0.0019 | 0.0031 | 0.0040 | 0.0024 |

| Other positions | a | b | c | d |
| --- | --- | --- | --- | --- |
| Prefix: delta-NLL / KL | +0.053 / 0.35 | +0.046 / 0.32 | +0.065 / 0.34 | +0.114 / 0.36 |
| Prompt: delta-NLL / KL | +0.050 / 0.21 | +0.066 / 0.17 | +0.001 / 0.18 | +0.022 / 0.23 |
| Top-1 agreement, all positions | 89.6% | 90.3% | 89.7% | 89.7% |
| Final hidden state error | 0.145 | 0.135 | 0.134 | 0.147 |

Prefix and prompt positions move a lot in every convention, as they do under any perturbation of this model: the W4
weights alone give KL 1.00 on the prefix and 0.70 on the prompt (S3 set A), against 0.35 and 0.21 here. The gate
scores output tokens.

Diagnostic, the first 512 prefix tokens (511 scored):

| Row | KL, nats | Top-1 agreement | Final hidden state error |
| --- | --- | --- | --- |
| fp16_only | 0.219 | 86.1% | 0.154 |
| int8_only | 0.410 | 80.2% | 0.196 |
| a | 0.450 | 80.4% | 0.199 |
| a's head on the oracle's hidden state | 0.00003 | 100% | 0 |

The fp16 stream alone carries half of (a)'s KL on these positions. That part is common to a, b, c and d and to the
existing engine on every family; it is not a DeltaNet question. Section 2b traces it.

## 2b. Drill-down: why the prefix moves under fp16 alone [measured] (`q35_precision_prefix.json`)

Task `unique` whole (1,732 tokens, prefix 1,238), fp32 weights, 40 layers, against the fp32 oracle. Rows: `fp16_only`;
`resid_only` (fp16 on the residual stream only: the layer's entry and its adds); `inner_only` (fp16 inside the branches
only); and two controls with **no rounding anywhere**: the fp32 oracle on embeddings times (1 + e N(0,1)), e = 3e-4
and 1e-6. "Local" is one fp16 layer on the oracle's own input.

**Cause: the model, not a rounding point.** The fp16 convention adds 4e-4 per layer, evenly. KAT amplifies any
perturbation about 100,000 times across its 40 layers, through routed-set changes, on positions where the reference
is uncertain. A relative perturbation of 1e-6 in fp32 (the size of a summation-order difference) already gives KL 0.10
on the prefix.

| Hypothesis | Measured | Verdict |
| --- | --- | --- |
| H1 saturation | largest stream value 57.7 (layer 39, position 0), against 65,504; 0 elements over it; 0 non-finite values in any row; no position over 1,000 | rejected |
| H2 a few positions | the 20 worst prefix positions carry 19.8% of the KL, the worst 1% 14.2%; 483 of 1,237 positions have KL over 0.1; flat over position deciles 2 to 9 (0.24 to 0.31) | rejected: spread |
| H3 a misplaced rounding point | local error per layer 3.6e-4 to 5.6e-4 in all 40 layers (median over positions); `resid_only` prefix KL 0.195, `inner_only` 0.215, both 0.238; no guard for large activations exists in `runtime/engine.py`, `kernels/` or `native/` (grep) | rejected: every point contributes alike |
| H4 the metric and the model | the controls below; KL rank correlation with the reference's entropy 0.85 | confirmed |

| Row | Prefix KL | Prefix top-1 | Prompt KL | Output KL | Output top-1 | Hidden error, prefix / output (median) | Routed sets equal, layer 39 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp16_only | 0.238 | 83.2% | 0.072 | 0.0007 | 100% | 0.248 / 0.054 | 26% |
| resid_only | 0.195 | 86.0% | 0.085 | 0.0073 | 99.7% | 0.231 / 0.051 | n/a |
| inner_only | 0.215 | 85.6% | 0.062 | 0.0095 | 99.3% | 0.243 / 0.050 | n/a |
| fp32, noise 3e-4 on the embedding | 0.204 | 85.9% | 0.040 | 0.0004 | 100% | 0.228 / 0.049 | 29% |
| fp32, noise 1e-6 on the embedding | 0.103 | 90.1% | 0.011 | 0.0005 | 100% | 0.166 / 0.037 | 42% |

Where it starts (median over positions of the stream error after the layer):

| After layer | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | 36 | 39 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one fp16 layer, local | 3.6e-4 | 3.6e-4 | 3.7e-4 | 4.0e-4 | 3.9e-4 | 3.9e-4 | 4.0e-4 | 3.9e-4 | 4.3e-4 | 4.1e-4 | 5.6e-4 |
| fp16_only, carried | 3.6e-4 | 8.5e-4 | 3.2e-3 | 1.2e-2 | 5.0e-2 | 8.7e-2 | 1.1e-1 | 1.3e-1 | 1.8e-1 | 2.0e-1 | 2.0e-1 |
| fp32, noise 1e-6, carried | 5.4e-7 | 4.6e-7 | 9.0e-5 | 3.9e-4 | 2.7e-3 | 6.7e-3 | 1.8e-2 | 4.8e-2 | 8.8e-2 | 1.2e-1 | 1.2e-1 |
| fp16_only, routed sets equal | 99.8% | 96.7% | 85.0% | 74.9% | 60.0% | 48.6% | 43.9% | 36.8% | 30.9% | 22.3% | 26.1% |
| noise 1e-6, routed sets equal | 100% | 100% | 99.5% | 98.3% | 90.6% | 80.0% | 73.1% | 65.1% | 55.0% | 42.8% | 41.6% |

The noise of 1e-6 is carried unchanged to layer 5, then grows about ten times every four layers from the first routed
set that changes (layer 5 on) and saturates near 0.1. The fp16 rows follow the same curve from a higher start.

Does it reach the tokens that matter? At output positions (reference entropy 0.07 nats) the hidden error is 0.054
and the KL 0.0007, with every top-1 equal; on the prefix (entropy 1.23) the hidden error is 0.248. Within the
prefix, the uncertain half (entropy 2.36) has KL 0.427, the certain half (0.09) KL 0.049. The DeltaNet state error
is lower at the end of the sequence than after the prefix in 29 of 30 layers (layer 38: 0.097 then 0.071): the
divergence does not build up into the output.

**Fix: none at the convention level, and none is needed for (a).** An fp32 stream would cost every kernel a second
instantiation and twice the activation bytes (+0.3% of the bytes per token [calc]) and would still sit on the 1e-6
row: prefix KL 0.10. Decision (a) stands. What changes:

- Level B on the real model cannot be a through-network bound on hidden states or prefix logits; a kernel that differs
  from the reference only in summation order (1e-6) will show a 10% stream error at layer 39. The bound has to be the
  local one (one layer on shared inputs), plus delta-NLL on output tokens.
- Prefix and prompt KL are not quality figures on this model. The W4 weights' prefix KL of 1.0 (S3) is the same
  effect.

One task and one noise seed: the size of the gain is indicative, the mechanism is not in doubt at these ratios.

Predictions [estimate, in the script before the run]: H1 held; H2 held (19.8% against under 30%, 0.85 against over
0.4); H3 held (82% and 90% of the KL against at least 30%); H4 held and understated (the 1e-6 row was predicted over
1e-3 and gave 0.12); time 960 s predicted, 755 s measured (-21%: the weights were in the page cache, the 230 s
cold load did not occur); peak RSS 7.5 GiB predicted, 6.48 measured (-14%).

## Predictions against measurements

| Prediction [estimate, written in the script before each run] | Measured | Verdict |
| --- | --- | --- |
| Output delta-NLL under 0.005 nats for each convention | 0.0051 to 0.0090 | missed, up to 1.8 times |
| a minus b under 0.003 nats in magnitude | -0.0011 | held |
| Two-task row 1,300 s | 1,136 s (256 preflight + 880) | held (-13%) |
| Peak RSS about 10 GiB | 6.96 GiB | missed (-30%) |
| Slice: int8_only carries at least 80% of a's KL | 91% | held |
| Slice: fp16_only KL under 0.01 nats | 0.219 | missed, 22 times |
| Slice: head alone KL under 0.01 nats | 0.00003 | held |
| Slice 280 s | 217 s | missed (-22%) |

Why the misses: the delta-NLL estimate scaled the weights' cost by the square of the local error ratio. That model
is wrong for a routed model: a small error changes routed sets, and the cost is then first order in the number of
changes. The fp16 estimate ignored the same thing and ignored S3's own prefix figure (KL 1.0 from the weights). The
RSS estimate took S2's pass, which held a dequantised width set; this row holds none. The slice's time was scaled
from rows timed at a load average of 9 to 12 (other work on the host).

## Cost per convention [calc] (`q35_precision_cost.json`)

Per decode token, the three DeltaNet GEMVs (qkv 8,192 x 2,048, z 4,096 x 2,048, out 2,048 x 4,096) of the 30
DeltaNet layers, W4 g128. The weight bytes, 17,825,792 per layer, are equal in every convention.

| | a | b | c | d |
| --- | --- | --- | --- | --- |
| Activation bytes per layer | 35,584 | 40,960 | 81,920 | 64,256 |
| Bytes per token, 30 layers | 535,841,280 | 536,002,560 | 537,231,360 | 536,701,440 |
| Against a | 0 | +0.03% | +0.26% | +0.16% |
| Launches per token (GEMV + quantiser) | 150 | 90 | 90 | 150 |
| Launch time at 6 us each [estimate] | 0.90 ms | 0.54 ms | 0.54 ms | 0.90 ms |
| New kernels | 0 | 1 GEMV family (fp16 x W4), 3 shapes | 3 (fp32 x W4 GEMV, fp32-output norm, fp32 + fp16 add) | 0, two template arguments |
| Inner arithmetic | DP4A per chunk | float per weight | float per weight | DP4A per chunk |

The bandwidth term does not separate the conventions. (b) and (c) save 60 launches per token but give up DP4A; the
rate of a float-activation W4 GEMV on this GPU is not measured, so their speed is open.

## Level B (Q2)

Not fixed before the run, as the plan asked, and the 30B figure the plan refers to was not looked up: Q2 stays open.
What this study gives for it [measured, convention (a), tiny model]:

- Through-network quantities cannot carry a tight bound on the tiny fixture: logits error up to 0.59 and 66% greedy
  agreement, from routed-set changes.
- On the real model they cannot either (section 2b): a 1e-6 perturbation reaches a 10% stream error at layer 39.
- A bound on the local reading can: per layer input, layer output error at most 0.106 over the stream (median
  8.4e-3), DeltaNet branch error at most 3.6e-2, state error at most 9.7e-3.

## The full five-task row (the gate row for convention a)

`q35_precision_real_full.json`, 2026-11-17: movefn, roman, undo, unique, weekdays; 12,003 tokens per row, 7,766 output
tokens; fp32 weights, each activation convention against the fp32 oracle on the same tokens.

| Output tokens, delta-NLL, nats [measured] | a | b | c | d |
|---|---|---|---|---|
| mean of the five tasks | +0.0037 | +0.0032 | +0.0051 | +0.0033 |
| t-interval half width (4 degrees of freedom) | 0.0024 | 0.0048 | 0.0051 | 0.0033 |
| pooled over tokens | +0.0037 | +0.0025 | +0.0035 | +0.0035 |

- **Convention (a) passes level B's end-to-end part:** its upper bound, +0.0061 nats, is under the 0.05 limit by a
  factor of eight. Predicted before the run: under 0.005 [estimate]; the mean agrees, the upper bound is 0.001 over.
- a minus b, paired: +0.0006 nats, interval -0.0023 to +0.0034: not different from zero. The fallback (b) buys nothing
  that five tasks can show, so no new GEMV family is built.
- Top-1 agreement over all positions 94.5% (a); the prefix KL stays 0.35, the model's own amplification (see above).
- Time: 5,869 s against 3,660 s predicted [calc], +60%. The run shared the host with two full rebuilds and test runs
  (load average up to 14.2 on 12 threads; layer 36 alone took 922 s against about 95 s for its neighbours). The model
  of the idle host is not refuted by a loaded row; it is not confirmed either. Peak RSS 7.80 GiB against 8 to 9
  [estimate].

## Runs

| Run | Seconds | Peak RSS | Threads |
| --- | --- | --- | --- |
| `tiny` | 246 | 2.88 GiB | 1 |
| `growth` | 776 | 2.75 GiB | 1 |
| `real`, layers 0-1 (preflight) | 256 | 6.25 GiB | 8 |
| `real`, layers 2-39 and scoring | 880 | 6.96 GiB | 8 |
| `real --slice 512` | 217 | 6.44 GiB | 8 |
| `prefix` (plus a 67 s dry run of layer 0) | 755 | 6.48 GiB | 8 |

All [measured], `nice -n 19`, CUDA never opened. The load average reached 12 during the real rows (other work on the
host): the times are not benchmarks.

## Files

- `q35_precision.py`: the emulation and the five commands (`tiny`, `growth`, `cost`, `real`, `prefix`).
- `q35_precision_tiny.json`, `q35_precision_growth.json`, `q35_precision_cost.json`, `q35_precision_real.json`,
  `q35_precision_real_preflight.json`, `q35_precision_real_slice.json`, `q35_precision_prefix.json`.
- `<repo-root>/tests/test_q35_precision.py`: the quantiser rule, the fp16 cast, every switch off = the oracle, the
  rounding points of each convention.
