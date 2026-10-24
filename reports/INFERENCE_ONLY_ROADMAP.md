# Carthage dense engine — inference-only roadmap

Date: 2026-10-23  
Hardware: NVIDIA GeForce GTX 1650 GDDR6, TU117, SM 7.5, 14 SMs  
Scope: reusable dense-model inference; no training of any kind

## Decision

Training, fine-tuning, QAT, LoRA/QLoRA, distillation, recovery training, and
learned auxiliary proposers/routers are removed from the live roadmap. Offline
deterministic PTQ and calibration remain valid deployment operations.

The accepted Qwen3-0.6B artifact remains:

`models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

It measured 359.6 tok/s at short context, 2.781 ms/token, 690 MiB peak VRAM,
+1.544% WikiText-2 perplexity, and +2.238% source/code perplexity. No result in
this update changes that production selection.

## Correct physical accounting

Peak VRAM and per-token streamed bytes are different quantities. The accepted
run used 690 MiB peak VRAM, but its calculated executed linear stream is
329.817 MB/token. The embedding allocation and working buffers are not all
read sequentially on every decode step.

| Quantity | Value | Evidence type |
| --- | ---: | --- |
| Measured token time | 2.781 ms | paired end-to-end measurement |
| Measured throughput | 359.6 tok/s | paired end-to-end measurement |
| Executed linear stream | 329.817 MB/token | calculated from executed serialized linears |
| Nominal GDDR6 bandwidth | 192 GB/s | device specification |
| Linear-byte-only floor | 1.718 ms/token | calculated; excludes every other cost |
| Nsys kernel share | 95.514% | measured |
| Nsys total gap share | 4.486% | measured |
| Zero-gap ceiling | about 376.5 tok/s | calculated, impossible best case |
| Time required for 400 tok/s | 2.500 ms/token | calculated |
| Time required for 500 tok/s | 2.000 ms/token | calculated |

The 118.6 GB/s quotient from linear bytes divided by wall time is not evidence
of 38% idle DRAM capacity. Wall time includes attention, reductions, nonlinear
operations, dependencies, and kernels with different traffic/shape efficiency.
NCU measures the important dense kernels individually at roughly 83--97% DRAM
throughput, while Nsys shows that the intervals between them are small.

The CUDA `uint4` used in this repository is a 16-byte vector load type. It is
not a four-bit scalar type. The kernels already use it to issue aligned,
coalesced 128-bit transactions where the layout permits.

## Audit of the remaining no-training proposals

### Persistent/work-queue gate and up projection

This remains legal but low priority. The current fused launch has 96 CTAs of
256 threads and measured 92% achieved occupancy. The Phase D NC=1 alternative
doubled the grid to 192 CTAs, raised measured DRAM throughput from 84.42% to
87.79%, and improved paired end-to-end throughput by only **0.513%**. A fixed
persistent grid can reduce tail waves, but it also reduces resident CTAs and
memory-level parallelism on 14 SMs. It is not a credible 400 tok/s mechanism.

Decision rule: keep any new scheduler behind a research flag and promote it
only after bit-exact reference tests, Compute Sanitizer, bounded NCU, and at
least +1% paired end-to-end improvement. Do not infer a win from CTA arithmetic.

Source-level NCU subsequently showed that 98.4% of sampled long-scoreboard
events are inside the GEMV body rather than the SiLU/quant epilogue. GP1 moved
those stalls into LG throttle and barriers without changing latency: 27.54 us
and 74.18% DRAM versus 27.56 us and 74.48% for the same-binary production
kernel. It was exact and sanitizer-clean but failed the locked 80% NCU gate, so
no paired timing was run. See `reports/GATEUP_NCU_AUDIT.md`.

### More graph fusion

All measured within-token and inter-token gaps total 4.486%. Eliminating every
one, while leaving kernel times unchanged, would improve 359.6 tok/s to only
about 376.5 tok/s. Actual fusion can recover only part of that and can regress
through register pressure, barriers, or reduced occupancy. Fusion is suitable
for incremental generic engineering, not the 400--500 roadmap by itself.

### Selective group-128 down projections and group-128 head

Blanket group-128 `down_proj` is already rejected by held-out quality. Across
all 28 down projections it saves only about 2.75 MB/token of metadata, 0.83% of
the current linear stream. A per-layer subset saves less. This can be tested as
a small Pareto refinement, but it cannot supply the missing 10.1% to 400 tok/s.

Changing the vocabulary head from group 256 to group 128 adds approximately
2.431 MB/token of scale/offset metadata. It is a quality-headroom trade, not a
speed optimization. It is useful only if that headroom enables a larger net
byte saving elsewhere; the tested all-W4-V composition still failed quality.

### Training-free speculation

The engine retains a generic multi-row verifier, but a verifier is not a
proposer. The following no-training sources have already failed on the target
streams:

- prompt/output n-gram lookup: 1.0145 output tokens/pass;
- untrained early-exit/self-draft screen: rejected;
- token-conditioned transition and low-rank proposals: insufficient agreement;
- current chain/tree proposal replay: best impossible zero-draft ceiling below
  the R=1 engine.

Jacobi/lookahead decoding is not declared impossible, but it is workload
dependent and cannot be the universal default without a new measured
acceptance result. Before runtime integration it must replay document-disjoint
prose, code, mathematics, and multilingual streams and exceed the measured
verifier break-even including its own proposal bookkeeping. Exact rejection is
required; a workload-specific win must be labelled as such.

### Post-training block/vector quantization

This was the last bounded mechanism capable of removing a material fraction of
body bytes without training. Existing evidence was already adverse:

- scalar/full-Hessian/ADMM W3 fail shipped-W4 projection quality;
- fixed-codebook W3-LUT fails;
- QTIP at 3.0339 bpw measures 1.269x W4 error on source/code and 2.967x on
  WikiText-2, with no SM75 decoder;
- mixed W3/W4 at the storage gate remains materially worse than W4.

The preregistered 12-cell fixed-rate vector family has now been executed. The
calibration-selected 4D/256-entry/symmetric-group-64 artifact uses 2.2555
serialized bpw, including headers, alignment, codebook, indices, and metadata.
It fails the first mandatory anchor by a wide margin: 11.05x--27.64x shipped-W4
squared output error across five held-out domains versus the locked 1.30x gate.
The result is deterministic across two independent runs, so Stage A stops and
no CUDA decoder is authorized. See `reports/VECTOR_PTQ_STAGE_A_REPORT.md`.

### Cross-layer sharing

Approximate sharing changes the model and is not quality-neutral. The only
generic inference-only form is exact serialized deduplication. The new
`tools/audit_linear_dedup.py` streamed and hashed the complete format metadata
and qweight/qhigh/scale/offset/bias payload for every linear in three artifacts.

| Artifact | Linears | Audited component bytes | Exact duplicate linears | Calculated saving |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B accepted | 198 | 490,260,480 | 0 | 0 bytes |
| Qwen2.5-1.5B current | 197 | 1,163,560,960 | 0 | 0 bytes |
| Qwen2.5-3B current | 253 | 1,881,747,456 | 0 | 0 bytes |

This closes lossless cross-layer sharing for these artifacts. Runtime aliasing
was not implemented because there is nothing to alias. Raw output:
`reports/artifacts/linear_exact_dedup_three_models.json`.

The standalone regression count and native-suite status are recorded in the
current README and test logs. The exact SK1 and GP1 paths are both covered by
defined-order reference tests; neither is enabled by default.

## Independent design review

A six-provider `ai-chat` review was requested with ChatGPT excluded and Claude
included, as required by the repository instructions. Five providers returned
usable responses across four model families; Kimi timed out. At that checkpoint
the common signal was: 500 tok/s is not credible under the no-training
constraint, fusion and persistent scheduling are low-single-digit
opportunities, cross-layer sharing is not viable without exact duplicates, and
PTQ vector/block quantization was the only remaining material byte hypothesis.
The later measured Stage-A rejection above supersedes that last open item.

Two recurring panel statements were corrected using repository measurements:
690 MiB is peak VRAM rather than bytes/token, and CUDA `uint4` denotes a
128-bit vector rather than a 4-bit load. Panel opinion did not determine any
decision; local measurements above did.

## Revised target verdict

| Target | Verdict under current no-training evidence |
| --- | --- |
| Preserve a generic W4/W5/W6 dense engine | **GO; delivered and tested** |
| Beat shipped Qwen3-0.6B by at least 15% | **GO; measured +18.25%** |
| Reach 400 tok/s on Qwen3-0.6B | **No surviving measured or preregistered path**: freezing residual/head gives 389.3 tok/s at 95% elsewhere and 396.5 tok/s even at an impossible 100%; RB1/RB2, SK1, RI2, RP3, the legal overlap proposal, GP1, and the preregistered vector-PTQ anchor are rejected |
| Reach 500 tok/s on Qwen3-0.6B | **NO credible generic path** under current no-training/quality constraints |
| Promise one tok/s target for any dense model | **Invalid requirement**; throughput scales with model bytes, shapes, context, and format |

## Remaining maintenance work

The bounded Qwen3-0.6B 400/500 optimization program is stopped. It should be
reopened only by a materially new Stage-A-passing representation, a relaxed
defined-order contract with new quality gates, or a change to the no-training
scope. Remaining work is portability and validation rather than another
residual retile:

1. Add measured per-shape/hardware kernel selection using only numerically
   equivalent paths already present. This improves portability across dense
   models; every selection must be benchmarked rather than hard-coded from
   Qwen3-0.6B.
2. Keep the rejected deterministic vector-PTQ implementation as a reusable
   offline falsification harness. Do not build a decoder for the failed 2.2555
   bpw candidate or expand the locked grid after observing held-out results.
3. Keep zero-weight exact speculation as an optional workload feature. Do not
   integrate Jacobi/lookahead until offline acceptance clears actual verifier
   break-even on every required domain.
4. Reproduce quality gates for the 1.5B and 3B calibrated W4-head artifacts;
   the generic engine speedups are measured, but artifact promotion remains a
   PTQ-quality question.

There is no training fallback in this plan.

## Reproduction

```bash
pytest -q tests/test_linear_dedup_audit.py

python3 tools/audit_linear_dedup.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  models/cbin/qwen2.5-3b-w4g64-head8-rtn.cbin \
  --out reports/artifacts/linear_exact_dedup_three_models.json
```
