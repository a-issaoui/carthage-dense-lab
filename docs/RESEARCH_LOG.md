# Research log

The chronological research record that previously formed most of the README: how the accepted Qwen3-0.6B
artifact was reached, every rejected candidate, the W3/sub-4-bit program, larger-model measurements, and the
reasoning behind the 400/500 tok/s conclusions. Numbers are copied unchanged from the README as of 2026-10-25;
each paragraph links the report that holds its raw evidence. The README now documents the engine itself.

## Report trail behind the accepted Qwen3-0.6B artifact

The current quality-gated short-context artifact is:

```text
models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin
```

On the GTX 1650 it measured 359.6 tok/s versus 304.1 tok/s for the shipped
engine in 11-run thermally interleaved 128/512 decode tests (+18.25%). Its
WikiText-2 16K perplexity change is +1.544%, source/code 4K is +2.238%, and
peak measured VRAM is 690 MiB. Real-context gains are +18.76% at 128 tokens,
+14.89% at 1,024, and +8.32% at 4,096; the short-context number must not be
treated as a long-context result.

See [the group-128 body report](../reports/W4_GROUP128_BODY_REPORT.md) for raw
paths, hashes, correctness tests, Compute Sanitizer, Nsys, NCU, rejected
candidates, and reproduction commands. The measured attempts to bridge the
remaining gap to 500 tok/s are summarized in
[the architecture falsification report](../reports/ARCHITECTURE_500_FALSIFICATION.md).
The subsequent fixed-codebook W3-LUT premise and full-Hessian follow-up are
documented in [the W3-LUT screen](../reports/W3_LUT_SCREEN_REPORT.md); they fail
the W4-relative projection-quality gate and were not integrated into production.
The later target-greedy causal-proposer and pinned-upstream QTIP screens are in
[the Phase C report](../reports/PHASE_C_SPECULATIVE_QTIP_REPORT_20261021.md).
The subsequent exact timeline accounting, pair-geometry A/B, mixed-W4
composition screen, and fixed-budget speculative-tree replay are in
[the Phase D report](../reports/PHASE_D_400_RESULTS.md). No Phase D candidate
passed every gate, so the verified artifact above remains current.
The later matched NCU/Nsys audit resolves the difference between graph-gap and
per-kernel headroom: dense qGEMVs are 75.43% time-weighted DRAM overall and
71.38% excluding the head. Same-session accounting requires a common 83.83%
target for a production-normalized 400 tok/s estimate. See
[the weighted dense-kernel report](../reports/DENSE_WEIGHTED_NCU_400.md). The first
exact inter-CTA split-K candidate was numerically correct but failed its 80%
NCU gate; source-level profiling localizes its latency stalls to the GEMV loop,
not the partial-buffer store/readback. See
[the residual audit](../reports/RESIDUAL_SPLITK_AUDIT.md). A dependency audit also
rejects the proposed residual-to-consumer megakernel before implementation:
the consumer cannot start until global RMSNorm and per-64 A8 quantization are
complete without changing defined-order behavior. See
[the overlap preregistration](../reports/PREREG_RESIDUAL_OVERLAP.md). The separate
gate/up preload experiment is exact and sanitizer-clean, but remains at 74.18%
DRAM and was rejected before paired timing; see
[the gate/up audit](../reports/GATEUP_NCU_AUDIT.md).
The preregistered deterministic vector-PTQ screen was then executed without a
CUDA decoder. Its calibration-selected 2.2555-bpw artifact measured
11.05x--27.64x shipped-W4 squared output error across five held-out domains and
failed the locked 1.30x gate at the first projection anchor; see
[the vector-PTQ report](../reports/VECTOR_PTQ_STAGE_A_REPORT.md).
The final residual tests are also complete. A regular two-output ILP kernel and
the corrected 11-CTA/24-warp, 96-column kernel are both defined-order exact and
sanitizer-clean for memory, initialization and synchronization, but measure
54.25% and 61.27% DRAM respectively on the dominant rotated family and are
slower than production. Neither reached paired timing. A local vectorized DRAM
copy sustains 173.02 GB/s (90.1% of the clock-derived 192.03 GB/s bus rate), so
the failure is not explained by an external 159 GB/s ceiling. See
[the final residual ILP audit](../reports/RESIDUAL_ILP_FINAL_AUDIT.md).
The prompt path now omits vocabulary projections whose logits were discarded
between prefill chunks. It is bit-identical at the final logits/greedy boundary,
but the production 512-row chunk gains only +0.17% at 4K and is classified as
performance-neutral; see [the prefill report](../reports/PREFILL_INTERMEDIATE_HEAD_REPORT.md).

### Standalone engine delivered

The read-only production dense path was reproduced here as a self-contained
engine with:

- a native executable, C ABI library, and Python wrapper;
- W4/W8 DP4A inference and W5/W6 high-bit-plane execution;
- isolated symmetric, asymmetric, corrected, and LUT W3 research formats;
- CUDA graph execution, attention, RoPE, RMSNorm, KV cache, and sampling;
- fused QKV, gate/up, residual, and vocabulary-head paths;
- deterministic BF16/Hugging Face to `.cbin` conversion and GPTQ tooling; and
- paired benchmarking, stage tracing, Compute Sanitizer, Nsys, and bounded NCU
  automation.

The production tree was not modified. Source identity and the explicit
standalone changes are recorded in [PROVENANCE.md](../PROVENANCE.md).

The release audit found and fixed real standalone issues:

1. Missing standalone test/runtime dependencies.
2. Missing semantic model-shape validation and integer-overflow guards in the
   `.cbin` loader.
3. Incorrect MLA RoPE shape validation.
4. Unchecked CUDA synchronization, profiler, and diagnostic-file failures.
5. A benchmark scheduler that could place all baseline runs before all candidate
   runs despite claiming thermal interleaving.
6. Unbounded NCU graph replay; launch skip/count are now explicit and recorded.
7. Cross-block reduction consumers now use coherent `__ldcg` loads.
8. The clean standalone Python extension now links the required normalization
   CUDA source.

### Qwen3-0.6B optimization progression

#### 1. Production-activation GPTQ W4 vocabulary head

The original W8 vocabulary head was replaced with a group-256 W4 head calibrated
against the real native execution boundary. Calibration reproduces the production
RMSNorm reduction, INT8 activation codes, FP32 scales, and per-64 activation sums.
This moved the paired engine from about 304 tok/s to **350.3 tok/s** while passing
the available perplexity screens.

#### 2. Selective W4 value projections and TRI2

The original tri-projection launcher accepted only W8 V. A W4 V tensor therefore
fell back to a Q/K pair plus a separate V launch and lost most of its byte saving.
The templated TRI2 path supports a W4 or W8 third projection without expanding the
weights.

- W8-V fused QKV: 19.050 us/layer measured by Nsys.
- W4-V TRI2: 16.009 us/layer.
- Total GPU-kernel saving: approximately 40.47 us/token.

Converting every `v_proj` reached 360.9 tok/s but failed source/code quality. The
accepted sensitivity-selected set is layers
`[1,2,4,5,8,10,12,13,14,21,22,25,26]`. It measured **355.2 tok/s**, +16.84%
versus shipped, with +0.761% WikiText-2 and +2.866% source/code perplexity.
See [the TRI2 report](../reports/W4_VPROJ_TRI2_PHASE_REPORT.md).

#### 3. Group-128 W4 gate/up projections

Every `gate_proj` and `up_proj` was recalibrated from group 64 to group 128.
For the model's K dimensions this retains full eight-warp participation while
halving scale/offset metadata and reducing group-loop work. The exact executed
saving is 5,505,024 bytes/token.

NCU measured the following average changes in the fused gate/up kernel:

| Counter | Group 64 | Group 128 |
| --- | ---: | ---: |
| Detailed replay duration | 29.05 us | **27.51 us** |
| DRAM bytes read | 3.56 MB | **3.37 MB** |
| Warp instructions | 467,376 | **426,672** |
| Global-load instructions | 40,128 | **37,056** |
| Branch instructions | 12,192 | **8,352** |

This produced the current **359.6 tok/s** artifact. Converting `down_proj` as
well was measured and rejected because source/code perplexity increased by
3.58%, above the 3% gate.

The accepted artifact contains 329.817 MB of executed linear bytes/token and
4.32355 serialized bits/weight across its W4 tensors. Its SHA-256 is
`cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34`.

### W3 research: correct arithmetic, unsuccessful representation

The W3 program produced working quantizers, deterministic formats, real-weight
SM 7.5 DP4A kernels, activation-sum offset handling, selected-channel correction,
Hadamard variants, calibrated range fitting, local and full-Hessian GPTQ, mixed
W3/W4 blocks, and fixed-codebook W3-LUT formats.

Arithmetic validation separates kernel correctness from model approximation:

- Python versus exact serialized CPU evaluation: maximum absolute difference
  no greater than 9.41e-6;
- CUDA versus exact serialized CPU: maximum relative L2 no greater than
  2.22e-4 and minimum cosine 0.999999976; and
- Compute Sanitizer reported zero memory errors on the six-shape real-weight
  diagnostic.

The best conventional layer-14 `down_proj` quality results were:

| Format | Effective storage | Squared error / shipped W4 |
| --- | ---: | ---: |
| Symmetric W3 RTN | 3.25 bpw | 14.21x |
| Asymmetric W3 RTN | 3.5002 bpw | 7.91x |
| Calibrated asymmetric + Hadamard | 3.5002 bpw | 5.06x |
| Local GPTQ | 3.5002 bpw | 5.07x |
| Full-Hessian GPTQ + Hadamard + act-order | 3.5002 bpw | **2.81x** |
| Mixed W3/W4 blocks | 3.75 bpw | 2.98x |

The real-weight asymmetric W3 kernels were fast: eligible projection latency
fell from 66.773 to 55.288 us/layer, a measured 1.208x kernel speedup. Once
unchanged work was included, however, the complete-model improvement was only
an estimated 1.0966x and was not integrated. Quality also remained materially
worse than shipped W4. See the [Phase B report](../research/w3/results/phaseB/REPORT.md)
and [stage debug audit](../research/w3/results/phaseB/DEBUG_AUDIT.md).

The later fixed-codebook W3-LUT screen serialized and read back every candidate
before evaluating 15 real MLP tensors across five representative layers:

| Candidate | Source error / W4 | WikiText-2 error / W4 |
| --- | ---: | ---: |
| Uniform W3 | 6.11x | 23.13x |
| Gaussian W3-LUT | **5.52x** | 20.67x |
| Empirical W3-LUT | 5.54x | **20.64x** |

Full-Hessian GPTQ-LUT still measured 5.05x W4 error on source/code and 5.72x
on WikiText-2. Storage passed at 3.5002 bpw, but quality failed before CUDA
kernel development. Profiling an unrelated W3 kernel would not measure this
rejected representation. See [the W3-LUT report](../reports/W3_LUT_SCREEN_REPORT.md).

### Qwen2.5-1.5B and 3B execution

The standalone engine was also audited on larger dense models. These are
measured CUDA-graph, batch-one decode results:

| Model artifact | Context | Median throughput | Median latency | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B W4/W8 | 128 | **137.07 tok/s** | 7.296 ms | 1,248 MiB |
| Qwen2.5-1.5B W4/W8 | 1,024 | **128.96 tok/s** | 7.755 ms | 1,278 MiB |
| Qwen2.5-3B W4/W8 RTN | 128 | **84.71 tok/s** | 11.804 ms | 1,948 MiB |
| Qwen2.5-3B W4/W8 RTN | 1,024 | **78.94 tok/s** | 12.668 ms | 1,986 MiB |

The 1.5B artifact reproduces the historical Carthage precision layout, but no
new held-out perplexity evaluation was run. The 3B artifact uses deterministic
RTN because no calibrated GPTQ artifact was locally available; its throughput
and CUDA-path correctness are valid for those exact bytes, but its quality is
not claimed equivalent to GPTQ.

Representative NCU captures show that the dominant kernels are already close
to the physical bandwidth limit:

- 1.5B W4 pair: 172.26 GB/s, 92.45% DRAM throughput;
- 1.5B W8 head: 185.12 GB/s, 96.69%;
- 3B W4 pair: 173.29 GB/s, 91.64%; and
- 3B W8 head: 185.70 GB/s, 96.97%.

The optional pair+SiLU fusion was left disabled after thermally interleaved,
bit-exact A/B tests measured regressions of 0.84% on 1.5B and 0.92% on 3B.
Full details are in [the 1.5B/3B release audit](../reports/RELEASE_AUDIT_1P5B_3B.md).

A final-binary five-round rerun at context 128 and 256 generated tokens measured
**361.9 tok/s** for Qwen3-0.6B, **138.0 tok/s** for Qwen2.5-1.5B, and
**85.4 tok/s** for Qwen2.5-3B. Fresh Nsys and bounded NCU captures show that
dense projections consume 79.4%, 92.9%, and 93.7% of GPU time respectively,
with representative heads at 95.75%--96.97% DRAM throughput. See the
[final three-model profile](../reports/FINAL_THREE_MODEL_PROFILE_20261020.md) and
its retained raw reports for the complete attribution.

The Phase C final executable was rerun after adding the target-state capture,
explicit profiler context, and offline research tools. Five thermally
interleaved runs measured **361.8, 138.0, and 85.4 tok/s**, respectively, with
616, 1,248, and 1,948 MiB peak VRAM. Fresh final-binary Nsys/NCU captures
attribute 78.30%, 92.93%, and 93.70% of their instrumented GPU sums to dense
qGEMV; representative vocabulary heads reached 95.70%, 96.66%, and 96.97%
DRAM throughput. The production path therefore did not regress. Nsys kernel
sums are used for attribution rather than substituted for the thermally
interleaved wall-throughput measurements.

### Phase C: multi-token and trellis-code falsification

The corrected context-128 four-row verifier costs 4.111 ms, so 500 tok/s
requires at least 2.0555 emitted tokens per pass even with a zero-cost proposer.
A document-disjoint EAGLE-3-style causal proposer produced only 1.261 tokens/pass on
source/code and 1.330 on WikiText-2. Its zero-draft-cost ceiling is below the
current engine. This closes that trained proposer, not the official EAGLE-3
methodology.

The audit found that the earlier 4.606 ms verifier number was measured at the
CLI's hidden context-300 default. `rowcost` and `vprof` now accept and record
the requested context. Fresh R=4 NCU also shows a real multi-row-only
optimization opportunity: its W4 head reaches 82.05% DRAM / 49.71% SM versus
95.70% / 25.24% at R=1, while attention becomes 12.7% of the instrumented
pass. This does
not rescue the measured proposer, which remains below even the ordinary-engine
break-even acceptance, but it changes the next speculative gate.

A pinned-upstream QTIP 3-bit trellis screen serialized at 3.0339 bpw and was
substantially better than scalar W3, but measured 1.269x shipped-W4 squared
error on source/code and 2.967x on WikiText-2 at layer-14 `down_proj`. Upstream
runtime kernels require newer FP16-MMA paths and provide no SM75 DP4A decoder.
It therefore failed before CUDA integration. Exact capture alignment, four
Compute Sanitizer tools, a byte-identical 453-record repeated stage trace, raw
acceptance curves, projection metrics, and the decision boundary are recorded in the
[Phase C report](../reports/PHASE_C_SPECULATIVE_QTIP_REPORT_20261021.md).

### Phase D: measured gap, W4 composition, and tree screen

Phase D directly tested the claim that 0.85--1.05 ms/token was recoverable
between bandwidth-saturated kernels. Fresh Nsys accounting shows otherwise:
CUDA kernels occupy **95.51%** of the covered single-stream timeline,
within-token gaps 3.06%, and inter-token gaps 1.43%. The mean start-to-start
cycle in the instrumented run is 3.079 ms; the largest individual gap is only
1.152 us. The residual against the nominal DRAM byte floor is not idle time.

Two candidate speedups were measured:

| Candidate | Measured paired speedup | Quality/performance gate | Decision |
| --- | ---: | --- | --- |
| Gate/up NC=1 (192 CTAs) | +0.513% | below locked +1% integration gate | retain NC=2 default |
| All W4 V + W4-g128 head | +1.156% | WT2 +2.338%; extended source +3.199% | quality fail |

The W4 candidate is an important negative result: its 4K source screen passed,
but the full held-out evaluation did not. A bounded rescue retaining W8 at the
two worst V layers still measured +2.059% WikiText-2 and was stopped.

The saved proposer was also replayed over explicit R=2/R=4/R=8 fixed-node
trees. Branching improved some acceptance curves, but the best impossible
zero-draft-cost ceiling was only **354.9 tok/s**. Because that is already below
the current R=1 engine, no tree-attention CUDA runtime was built.

That Phase D checkpoint passed 217 Python tests (23 skipped), all affected
defined-order CUDA references, and low-level plus end-to-end Compute Sanitizer
memcheck with zero errors. The current repository has since advanced to the
larger validation count reported above. Full Phase D commands, hashes, profiler
captures, candidate artifacts, and raw paths are in
[the Phase D report](../reports/PHASE_D_400_RESULTS.md).

### Phase E: external sub-4-bit and structured-sparsity audit

Phase E checked the new public-method suggestions against the actual TU117
constraints before starting more kernel work. EVA's published speed path is a
specialized VQ hardware architecture; MicroScopiQ publishes algorithm/RTL
material rather than an SM75 W3A8 kernel; ET-VK's vector-load lesson is already
present as `uint4` loads; Pipeline-Native Transformers requires a newly trained
CPU-first architecture; and MagnumQuant's own documentation records MQ3
collapse at 0.8B. Those headline speed claims are not Carthage measurements.

The one directly relevant new quantizer, ADMM-Q, was implemented as a
paper-derived, engine-format projection screen with diagonal preconditioning,
300 ADMM iterations, one grid-refresh opportunity, group-64 asymmetric W3,
FP16 metadata, deterministic packing, and exact readback. On 64 evenly sampled
rows of real L14 `down_proj`, it improves calibration error 12.3% over the prior
full-Hessian GPTQ W3 result, but remains **2.169× shipped-W4 calibration error**,
**1.747× code error**, and **4.030× WikiText-2 error** at **3.502604 serialized
bpw**. It fails the projection gate, so no CUDA kernel was written.

An oracle structured-FFN screen also failed. Even with perfect knowledge of the
actual post-SwiGLU activation and zero routing/mask cost, skipping only 10.42%
of L14 down-projection groups raises squared error to **3.97× W4 on code** and
**8.87× on WikiText-2**. At a speed-relevant 29.17% skip, the ratios are 11.55×
and 28.75×. Dynamic group sparsity cannot recover from an oracle-quality fail.

Code, exact commands, debug contracts, public-evidence classification, and raw
measurements are in [the Phase E report](../reports/PHASE_E_EXTERNAL_DIRECTIONS.md).
The no-training constraint and the remaining measured roadmap are consolidated
in [the inference-only roadmap](../reports/INFERENCE_ONLY_ROADMAP.md). Its exact
linear-deduplication audit finds zero shareable linears across the current
0.6B, 1.5B, and 3B artifacts, closing lossless cross-layer sharing.

#### Calibrated recipes recovered from the old engine

A read-only audit of the old repository found no missing dense CUDA fast path:
all old dense execution flags and kernels are already present or superseded
here. It did identify better GPTQ/Hadamard precision layouts. To separate
artifact quality from engine code, archived and current artifacts were executed
through the **same standalone binary** in five thermally interleaved rounds:

| Model | Calibrated W4-head candidate | Current local artifact | Measured gain | Candidate peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | **173.665 tok/s** | 137.161 tok/s | **+26.61%** | 1,204 MiB |
| Qwen2.5-3B | **90.011 tok/s** | 84.781 tok/s | **+6.17%** | 2,126 MiB |

Bounded NCU captures show the mechanism is byte reduction, not a broken W8
kernel. The 1.5B W4 head takes 724.19 us at 95.32% DRAM throughput versus
1.30 ms for the W8 head at 96.69%. The 3B W4 head takes 961.47 us versus
1.73 ms for W8. The old Qwen3 artifact was slower than the current artifact
under the same binary, so there is no Qwen3 rollback opportunity.

Quality determines promotion:

- The 3B candidate has strong historical evidence (`lm_nll=2.3453`, task
  accuracy 67.8, and an admissible delta versus its GPTQ/Hadamard W8-head
  reference), but those gates must be reproduced here.
- The 1.5B candidate is **performance GO / quality unresolved**. Its initial
  quality table rejected the recipe at `+0.0598` NLL, while a later paired
  retest reported `+0.0140 [-0.018,+0.044]` and marked it admissible.

The Qwen3 fusion bundle is not portable by assumption: on the 1.5B candidate,
the head fusion was neutral while the body fusion bundle regressed throughput
by 1.28%. Per-model tuning remains mandatory. See
[the full borrowing audit](../reports/OLD_ENGINE_BORROW_AUDIT.md) and its retained
paired reports/NCU captures. The next integration step is to regenerate these
recipes from the local BF16 checkpoints and rescore them; the standalone engine
does not depend on archived `.cbin` files.

### Negative results preserved

The repository records rejected candidates so they are not repeatedly rebuilt
from optimistic assumptions:

- selected-channel W3 correction and naive W3/W4 mixtures;
- scalar W3-LUT and conventional group W3;
- group-128 `down_proj` and all-layer W4 `v_proj`;
- large-group head chunk splitting and active-warp variants that do not beat
  the promoted composition;
- RB1/RB2 tail-wave redistribution;
- exact vocabulary-prefix pruning;
- prompt/output n-gram speculation and unrelated external drafting;
- rank-256 and token-conditioned low-rank speculative transitions;
- structured layer removal without recovery training; and
- lossless W4 entropy coding.

For example, the best global n-gram screen produced only 1.0145 output tokens
per pass. The token-conditioned transition reached 29.0% agreement on WikiText-2
and 37.2% on source/code, insufficient for 500 tok/s even if proposal cost were
zero. Removing only two transformer layers increased perplexity by 10.65% on
WikiText-2 and 16.30% on source/code. Even an impossible zero-overhead W4 Shannon
entropy bound predicts only 387 tok/s. See
[the architecture falsification report](../reports/ARCHITECTURE_500_FALSIFICATION.md).

#### Residual and byte hypotheses tried and closed

This table is the deduplication record for the final 400 tok/s investigation.
Do not repeat one of these mechanisms without a materially different
hypothesis or numerical contract.

| Hypothesis | Measured outcome | Decision |
| --- | --- | --- |
| RB1/RB2 tail redistribution | Exact remaps, but both regressed paired throughput | Closed |
| SK1 inter-CTA split-K | 0/180 exact; imbalance 1.274x to 1.055x; 76.28% DRAM; two-kernel path slower | Closed at NCU/latency gate |
| RI2 regular two-stream ILP | 0/180 exact; 54.25% DRAM; invocation-weighted latency +13.4% | Closed at NCU gate |
| RP3 96-column/24-warp shape | Corrected to 11 CTAs; 0/180 exact; 61.27% DRAM; latency +1.40% | Closed at NCU gate |
| GP1 packed-W4 preload | 0/360 exact; 74.18% versus 74.48% DRAM; neutral latency | Closed at NCU gate |
| Residual-to-consumer megakernel | Global RMSNorm and per-64 A8 rounding prohibit tilewise consumer start under defined-order equality | Closed at dependency gate before CUDA |
| Deterministic vector PTQ | 2.2555 serialized bpw; layer-14 `down_proj` error 11.05x--27.64x W4 across all held-out domains | Closed at Stage A; no decoder built |

The residual details are in
[the split-K audit](../reports/RESIDUAL_SPLITK_AUDIT.md),
[the gate/up audit](../reports/GATEUP_NCU_AUDIT.md),
[the overlap preregistration](../reports/PREREG_RESIDUAL_OVERLAP.md), and
[the final ILP audit](../reports/RESIDUAL_ILP_FINAL_AUDIT.md). The byte screen is
in [the vector-PTQ report](../reports/VECTOR_PTQ_STAGE_A_REPORT.md).

### Honest stopping point and remaining gap

At 359.6 tok/s, the accepted short-context engine consumes 2.781 ms/token.
The 500 tok/s objective permits 2.000 ms/token, leaving a **0.781 ms/token
(28.1%)** gap. The current artifact streams 329.817 MB of executed linear data
per token; its nominal-bandwidth pure-byte floor is 1.718 ms before attention,
KV traffic, reductions, nonlinear work, unpacking, or graph gaps.

Therefore:

- **500 tok/s has not been achieved.**
- The accepted model is quality-gated on two perplexity datasets, not proven
  identical or better than shipped W4.
- The task-suite gate passes on the point estimate (-1.33 points) but is
  unconfirmed at 95% confidence (lower bounds -2.73 / -2.53; ARC-Easy -2.6 / -4.4).
- The 3B RTN model has no held-out quality validation.
- No tested W3 representation preserves W4-level projection quality.
- Long-context speedup falls below the +15% target.

The evidence-backed result is the **359.6 tok/s W4 engine**. Under the
inference-only scope, the previously proposed distilled proposer,
recovery-trained width/depth reduction, and training-aware compression paths are
not candidates. They remain in historical reports only as superseded research
notes.

The remaining generic work is deliberately narrower:

1. bounded, bit-exact scheduling/fusion experiments, retained only if paired
   end-to-end timing exceeds the predeclared materiality gate;
2. calibration-only W4 group/precision selection with held-out quality gates;
3. any genuinely new fixed-rate post-training representation only behind a
   preregistered offline W4-quality gate; the executed 12-cell vector family is
   closed and must not be expanded post hoc; and
4. exact, zero-weight speculative proposal sources only when their measured
   acceptance clears the measured verifier break-even.

Gap removal alone cannot reach 400: all measured gaps total 4.49%, and the
tested pair-kernel geometry gained only 0.513%. A fresh matched NCU/Nsys audit,
however, measures body dense qGEMVs at **71.38% time-weighted DRAM**. After
correcting the Nsys wall-accounting mismatch, raising the below-target dense
families to a common **83.83%** estimates 400 tok/s. Therefore
400 was a credible diagnostic target before the residual screen, but is now
**residual-gated**, not a general body-kernel claim. With the measured residual
and saturated head held fixed, a modeled 95% DRAM rate for every other dense
family reaches only **389.3 tok/s**; even an impossible 100% reaches only
**396.5 tok/s**. SK1 fixed the residual imbalance but made the combined path
slower, and the first legal consumer-overlap proposal fails the defined-order
dependency gate. The accepted result therefore remains 359.6 tok/s. The
evidence still provides no credible generic route to 500 tok/s without a new
quality-preserving representation or a workload with strong exact zero-weight
proposals.

The bounded vector-PTQ family has now also failed its offline gate, so it does
not provide that representation. Under the current no-training scope, 400
remains a mathematical residual/byte target but has no surviving implemented
candidate; 500 has no credible generic path.
