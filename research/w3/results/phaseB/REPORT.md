# Carthage Dense Lab — W3 Phase B report

## Decision

**NO-GO for asymmetric W3 and the tested sub-3.75-bpw W3/W4 mixture. Stop before complete-model integration.**

This decision was re-audited with stage-level diagnostics after two activation-simulation inconsistencies were found
and corrected. The corrected 40,960-row quality result is effectively unchanged. See `DEBUG_AUDIT.md`; this is not a
claim that every possible W3 quantizer has been disproven.

This is a projection-screen and kernel result, not a completed Milestone 1. After the debug audit, a stronger full-
Hessian GPTQ + Hadamard + act-order + range-search candidate was also run. It improves substantially over local GPTQ,
but still has 2.81x the shipped W4 aggregate squared output error on layer-14 `down_proj`. Spending the entire 3.75-bpw
budget on a mixed W3/W4 group-block format leaves 2.98x W4 error. The real-weight asymmetric
kernel is fast, but the equal-efficiency linear-weight byte ceiling is only 1.139x and the estimated complete-model gain is 1.097x.
Neither quality nor the required +15% decode target is credible enough to justify engine integration.

## Verified hardware

- NVIDIA GeForce GTX 1650, TU117 / SM 7.5, 14 SMs, 1 MiB L2, 4096 MiB VRAM.
- CUDA driver reports a 128-bit bus and 6,001,000 kHz memory clock: about 192.0 GB/s nominal GDDR6 bandwidth.
- DP4A is used. No Tensor Core path is used.

## Implemented format

Group-64 asymmetric W3 uses codes 0..7 and `w = fp16_scale * code + fp16_offset` per output/group. The deterministic
artifact is the exact CUDA layout: a 64-byte header, 24 code bytes per 64 weights, two scale bytes and two offset
bytes. Payload is exactly 3.5000 bpw; the complete layer-14 `down_proj` artifact is 3.500163 bpw including its header.
The artifact never expands the full matrix to fp16.

The CUDA kernel keeps Phase A's six coalesced code-word loads and evaluates the asymmetric offset with the existing
activation integer sum:

`sum_c x_scale[c] * (w_scale[c,n] * dp4a(a,u) + w_offset[c,n] * a_sum[c])`.

## Arithmetic correctness

Weights came from the real BF16 Qwen3-0.6B checkpoint. Eight activation rows per projection were captured by a BF16
forward pass. All six layer-14 projection shapes were tested.

- Exact serialized-format C++ evaluation versus Python deserialization/simulation: maximum absolute difference
  <=9.41e-6 across all shapes.
- Production CUDA activation quantization versus the regenerated q/scale/sum artifact: zero bit mismatches across all
  six shapes. The retained FP16 inputs make this stage independently reproducible.
- Independent scalar CUDA decoding on three columns per shape: zero per-group integer-dot, scaled-contribution, or
  ordered-reduction mismatches at reported precision.
- Asymmetric-W3 CUDA versus exact serialized-format CPU evaluation: maximum relative L2 <=2.22e-4 and minimum cosine
  >=0.999999976. Maximum absolute difference was 3.90e-3; output storage is fp16.
- Shipped-W4 CUDA versus exact CPU evaluation: maximum relative L2 <=2.22e-4.
- These are arithmetic checks. They are separate from the much larger BF16 model-approximation errors below.

Raw correctness and timing output: `results/phaseB/w3a_real_bench_debugged.txt`.

## Quality-versus-bits screen

Fitting used the existing 262,144-token mixed-domain calibration statistics. Evaluation used 40,960 held-out rows
from prose, code, math, multilingual and WikiText-2-test domains. Held-out rows were not used for fitting.

| configuration | effective bpw | cosine | rel-L2 p99 | squared error | error / shipped W4 |
|---|---:|---:|---:|---:|---:|
| Symmetric W3 RTN | 3.2500 calculated | 0.95958 | 0.3282 | 8.548e-2 | 14.21x |
| Asymmetric W3 RTN | 3.5002 serialized | 0.97702 | 0.2449 | 4.760e-2 | 7.91x |
| Asymmetric W3 + Hadamard RTN | 3.5002 serialized | 0.98044 | 0.2261 | 4.045e-2 | 6.72x |
| Asymmetric W3, calibrated scale/offset | 3.5002 serialized | 0.98386 | 0.2002 | 3.196e-2 | 5.31x |
| Asymmetric W3, calibrated + Hadamard | 3.5002 serialized | 0.98462 | 0.1960 | 3.047e-2 | 5.06x |
| Asymmetric W3, local group-GPTQ | 3.5002 serialized | 0.98461 | 0.1983 | 3.050e-2 | 5.07x |
| Mixed local-GPTQ W3 / RTN-W4 blocks | 3.7500 calculated | 0.98977 | 0.1649 | 2.044e-2 | 3.40x |
| **Full-Hessian W3 GPTQ + Hadamard + act-order + MSE range** | **3.5002 serialized** | **0.99153** | **0.1692** | **1.691e-2** | **2.81x** |
| Mixed full-GPTQ W3 / shipped-W4 Hadamard blocks | 3.7500 calculated | 0.99109 | 0.1631 | 1.791e-2 | 2.98x |
| W4 asymmetric RTN | 4.5000 calculated | 0.99483 | 0.1146 | 1.040e-2 | 1.73x |
| Shipped GPTQ + Hadamard W4 | 4.5000 source artifact | 0.99711 | 0.1258 | 6.017e-3 | 1.00x |

The calibrated search independently chooses range shrink and centre shift for every `[output,64-input]` group using
calibration activation second moments. Local GPTQ then applies error feedback using each group's full 64x64 activation
covariance. It is deliberately labelled local GPTQ: cross-group Hessian compensation was not implemented.

Full cross-group GPTQ with static-group act-order and MSE range search was run after the debug audit, using Carthage's
existing read-only `gptq_v2.py` implementation and recording its source hash. It lowers the error ratio from 5.07x for
local GPTQ to 2.81x, but remains materially worse than shipped W4 on every projection diagnostic. This is one real
projection, not a claim about complete-model perplexity. The current 3.50-bpw kernel also projects to only 1.097x
complete-model speed, below the 1.15x gate, so the stronger quantizer still does not pass the joint integration screen.

The full-GPTQ follow-up is recorded in `phaseB_full_gptq_L14_down.json` and `.md`. Its 3.75-bpw mixed candidate is
worse in aggregate energy than pure full-GPTQ W3 (2.98x versus 2.81x): independently substituting shipped-W4 blocks
disrupts the error redistribution created across columns by full GPTQ.

The mixed format uses W4 for the 23.421% group blocks with the largest calibration-weighted W3-to-W4 error reduction.
Accounting includes 28 bytes per W3 block, eight incremental bytes per W4 block, a one-bit block mask and a 64-byte
header. No mixed-format kernel was built because it failed the quality screen and its irregular execution would make
the 3.75-bpw byte ceiling an optimistic bound.

Group-32 asymmetric W3 was not run: its raw codes plus FP16 scale/offset already cost 4.0 bpw before a header, so it
cannot satisfy the 3.75-bpw gate.

Raw quality output: `results/phaseB/phaseB_quality_L14_down.json` and `.md`.

## Real-weight CUDA performance

Nine interleaved paired rounds of 100 CUDA-graph launches were run. Each variant cycled at least 48 MB of distinct
real weight copies to defeat the 1 MiB L2. Activations were captured from the BF16 model.

| projection | shipped W4 median us | asymmetric W3 median us | measured speedup |
|---|---:|---:|---:|
| down | 14.155 | 11.447 | 1.235x |
| gate | 13.060 | 10.984 | 1.192x |
| up | 13.050 | 10.943 | 1.196x |
| q | 9.909 | 7.492 | 1.323x |
| k | 6.282 | 5.800 | 1.083x |
| o | 10.318 | 8.622 | 1.199x |
| **sum per layer** | **66.773** | **55.288** | **1.208x** |

## Speed ceilings

| result | value | classification |
|---|---:|---|
| All eligible weights at 3.50 bpw, identical bandwidth efficiency | 1.1387x | calculated pure-byte ceiling |
| Summed eligible projection latency | 1.2077x | calculated from measured kernel medians |
| Complete model using historical 274.02 tok/s baseline | 1.0966x / 300.5 tok/s | estimated, not paired |
| 3.75-bpw mixed-format pure-byte ceiling | 1.1005x | calculated |

The complete-model estimate subtracts `28 * 66.773 us` of measured eligible-W4 GEMVs from the historical 3.649 ms
token time, substitutes `28 * 55.288 us`, and leaves the remaining time unchanged. It is not an integrated run.
The six measured roles are `q`, `k`, `o`, `gate`, `up`, and `down`; `v_proj` is W8 in the shipped checkpoint and is
therefore intentionally part of unchanged work, not an omitted eligible W4 projection.
The pure-byte and measured-kernel models disagree in direction because bandwidth efficiency and fixed launch costs
differ; both remain below the required end-to-end 1.15x result after unchanged work is included.

## Decision gates

| final-model gate | status |
|---|---|
| +15% paired decode versus shipped W4 | **not run; projection/latency screen predicts failure** |
| <=2% relative WikiText-2 perplexity loss | **not run** |
| <=3% second-domain perplexity loss | **not run** |
| <=2 point task-suite loss | **not run** |
| <=3.75 bpw on re-encoded eligible weights | **pass for tested serialized/calculated formats** |
| peak VRAM <3400 MiB | **not run for an integrated candidate** |

No final-model gate is marked passed from projection evidence. Complete-model integration was intentionally stopped.

## Low-rank residual estimate

For `down_proj`, an INT8 rank-32 pair would add about 0.333 bpw before its scales, moving symmetric W3 from 3.25 to
roughly 3.58 bpw. It would also stream about 131 kB of residual matrices and execute two additional GEMVs per token,
roughly 10% of base-W3 weight traffic before launch/compute overhead. It was not benchmarked: the measured W3 quality
gap and the 1.139x full linear-byte ceiling make it unable to satisfy both gates without a qualitatively exceptional
accuracy gain.

## Ranked next directions

1. **Two-stage exact-or-verified vocabulary head.** First profile the inferred 1.779 ms/token unchanged pool, then use a
   compact candidate generator followed by exact W8/W4 rescoring
   of a conservative token set, with a fallback when the omitted-token bound is unsafe. This targets the dominant head
   without requiring every vocabulary row to be streamed on every token.
2. **Optimize the proven W4 path and its remaining W8 tensors.** The measured kernels achieve only 79--136 GB/s of the
   nominal 192 GB/s, with the narrow N=1024 shapes most underfilled. Separately test quality-gated W4 for the W8 LM head
   and `v_proj`; together they are 45.2% of linear bytes.
3. **Speculative/self-speculative decoding.** Shift the objective from cheaper individual GEMVs to fewer full target-model
   passes per accepted token. Measure acceptance and verification cost on this small model/GPU before building a large
   integration.

## Answer to the research question

No tested calibrated asymmetric W3 or <=3.75-bpw selective W3/W4 representation comes close enough to shipped W4
quality, and even the ideal 3.50-bpw linear-byte model cannot provide +15% end-to-end throughput with the current W8
components unchanged under equal-efficiency assumptions. W3 research should stop here unless a new representation—not
another small tuning of conventional group quantization—changes this joint screen. The next effort should preserve the proven W4 body and change the
architecture of the dominant LM-head work rather than spend more complexity repairing broadly distributed W3 error.
