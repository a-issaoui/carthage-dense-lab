# Carthage Dense W4A8 — standalone

This repository is a standalone Carthage dense-inference lab. It contains the
production W4/W8 engine, the W5/W6 high-bit-plane path, and the W3 research
quantizers and CUDA kernels. Production inference uses per-token INT8
activations, DP4A, and CUDA graphs. Weight precision is selected per tensor;
validated recipes may use either a calibrated W4 or conservative W8 vocabulary
head.

## Evidence-backed stopping conclusion

The current GTX 1650 result is **359.6 tok/s**, measured in 11 thermally
interleaved paired runs and passing the available WikiText-2, source/code and
VRAM gates. Under the current inference-only, no-training and defined-order
constraints, **400 tok/s has no surviving measured or preregistered path, and
500 tok/s is closed for the tested representations and proposal mechanisms**.

| Claim | Classification | Status |
| --- | --- | --- |
| 359.6 tok/s | Measured | Accepted production result |
| 389.3 tok/s | Modeled | Every non-residual dense family at 95% DRAM |
| 396.5 tok/s | Modeled upper bound | Those families at impossible 100% DRAM, residual/head frozen |
| 400 tok/s | Closed candidate set | Requires a residual or byte lever; every bounded candidate failed its gate |
| 500 tok/s | Closed under current scope | Requires training, a relaxed numerical contract, or a new Stage-A-passing representation |

The single 366.14 tok/s run in the final residual audit is deliberately excluded
from this table: it is a one-run thermal-state sanity check, not a paired result.

This is an **inference-only** project. Training, fine-tuning, QAT, LoRA,
distillation, recovery training, and learned checkpoint-specific proposers or
routers are outside its scope. Deterministic post-training quantization and
calibration remain supported deployment steps. The exact boundary is defined
in [the inference-only scope contract](docs/INFERENCE_ONLY_SCOPE.md).

## What is included

- Native no-PyTorch executable: `build/carthage-native`
- C ABI shared library: `build/libcarthage_dense.so`
- Python ctypes wrapper: `runtime/native_dense.py`
- Production W4/W8 DP4A, attention, normalization, MLA, and fusion kernels
- BF16/Hugging Face to deterministic `.cbin` conversion
- Optional dense GPTQ calibration producing Carthage W4 weights
- Standalone held-out LM/task quality item generation, scoring, and paired
  bootstrap comparison
- W5/W6 GPTQ high-bit-plane packing, conversion, and reference tests
- Symmetric and asymmetric W3 research formats, serialized artifacts, and
  stage-level CUDA correctness diagnostics
- Defined-order CUDA arithmetic and fusion correctness tests

All build and runtime source is local. The Qwen3-0.6B and Qwen2.5 BF16
checkpoints, local tokenizer assets, shipped `.cbin` files, calibration
activations, and held-out text are under `models/`, `research/w3/artifacts/`,
and `data/`. Large binary assets are intentionally ignored by Git. Historical
reports may name the read-only source checkout or archived model paths for
provenance, but no active build, import, or default runtime path resolves code
from them; `tests/test_standalone.py` enforces this recursively.

## Current verified Qwen3-0.6B result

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

See [the group-128 body report](reports/W4_GROUP128_BODY_REPORT.md) for raw
paths, hashes, correctness tests, Compute Sanitizer, Nsys, NCU, rejected
candidates, and reproduction commands. The measured attempts to bridge the
remaining gap to 500 tok/s are summarized in
[the architecture falsification report](reports/ARCHITECTURE_500_FALSIFICATION.md).
The subsequent fixed-codebook W3-LUT premise and full-Hessian follow-up are
documented in [the W3-LUT screen](reports/W3_LUT_SCREEN_REPORT.md); they fail
the W4-relative projection-quality gate and were not integrated into production.
The later target-greedy causal-proposer and pinned-upstream QTIP screens are in
[the Phase C report](reports/PHASE_C_SPECULATIVE_QTIP_REPORT_20261021.md).
The subsequent exact timeline accounting, pair-geometry A/B, mixed-W4
composition screen, and fixed-budget speculative-tree replay are in
[the Phase D report](reports/PHASE_D_400_RESULTS.md). No Phase D candidate
passed every gate, so the verified artifact above remains current.
The later matched NCU/Nsys audit resolves the difference between graph-gap and
per-kernel headroom: dense qGEMVs are 75.43% time-weighted DRAM overall and
71.38% excluding the head. Same-session accounting requires a common 83.83%
target for a production-normalized 400 tok/s estimate. See
[the weighted dense-kernel report](reports/DENSE_WEIGHTED_NCU_400.md). The first
exact inter-CTA split-K candidate was numerically correct but failed its 80%
NCU gate; source-level profiling localizes its latency stalls to the GEMV loop,
not the partial-buffer store/readback. See
[the residual audit](reports/RESIDUAL_SPLITK_AUDIT.md). A dependency audit also
rejects the proposed residual-to-consumer megakernel before implementation:
the consumer cannot start until global RMSNorm and per-64 A8 quantization are
complete without changing defined-order behavior. See
[the overlap preregistration](reports/PREREG_RESIDUAL_OVERLAP.md). The separate
gate/up preload experiment is exact and sanitizer-clean, but remains at 74.18%
DRAM and was rejected before paired timing; see
[the gate/up audit](reports/GATEUP_NCU_AUDIT.md).
The preregistered deterministic vector-PTQ screen was then executed without a
CUDA decoder. Its calibration-selected 2.2555-bpw artifact measured
11.05x--27.64x shipped-W4 squared output error across five held-out domains and
failed the locked 1.30x gate at the first projection anchor; see
[the vector-PTQ report](reports/VECTOR_PTQ_STAGE_A_REPORT.md).
The final residual tests are also complete. A regular two-output ILP kernel and
the corrected 11-CTA/24-warp, 96-column kernel are both defined-order exact and
sanitizer-clean for memory, initialization and synchronization, but measure
54.25% and 61.27% DRAM respectively on the dominant rotated family and are
slower than production. Neither reached paired timing. A local vectorized DRAM
copy sustains 173.02 GB/s (90.1% of the clock-derived 192.03 GB/s bus rate), so
the failure is not explained by an external 159 GB/s ceiling. See
[the final residual ILP audit](reports/RESIDUAL_ILP_FINAL_AUDIT.md).
The prompt path now omits vocabulary projections whose logits were discarded
between prefill chunks. It is bit-identical at the final logits/greedy boundary,
but the production 512-row chunk gains only +0.17% at 4K and is classified as
performance-neutral; see [the prefill report](reports/PREFILL_INTERMEDIATE_HEAD_REPORT.md).

## Achievements and current research status

### Executive result

The strongest verified result is the Qwen3-0.6B artifact above. All performance
numbers in this table are measured in thermally interleaved paired runs rather
than compared across unrelated sessions.

| Metric | Shipped baseline | Current engine |
| --- | ---: | ---: |
| Short-context throughput | 304.1 tok/s | **359.6 tok/s** |
| Median latency | 3.288 ms/token | **2.781 ms/token** |
| Speedup | -- | **1.1825x (+18.25%)** |
| Peak VRAM | 626 MiB | **690 MiB** |
| WikiText-2 perplexity | 24.411695 | **24.788609 (+1.544%)** |
| Source/code perplexity | 11.122799 | **11.371740 (+2.238%)** |

This passes the available +15% short-context throughput, WikiText-2, second-domain,
and 3,400 MiB VRAM gates. It is not a claim of identical or better quality: both
measured perplexities degrade slightly but remain within their specified limits.
The task-suite gate (500 ARC-Easy, HellaSwag and LAMBADA items per set, pinned
upstream data) was first run on 2026-10-25: task accuracy changed by **-1.33
points** on both held-out sets (gate: no worse than -2), but the 95% paired
bootstrap lower bounds (-2.73, -2.53) cross -2, and ARC-Easy alone loses 2.6-4.4
points. It is therefore inside the gate on the point estimate and **unconfirmed
at 95% confidence**; see [the audit](reports/CLAUDE_FULL_REPO_AUDIT.md).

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
standalone changes are recorded in [PROVENANCE.md](PROVENANCE.md).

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
See [the TRI2 report](reports/W4_VPROJ_TRI2_PHASE_REPORT.md).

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

### Real-context performance

Teacher-forced one-row decode after a real prefill gives:

| Starting context | Shipped | Current | Speedup | Current median / p95 latency |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 307.42 tok/s | **365.09 tok/s** | **+18.76%** | 2.739 / 2.775 ms |
| 1,024 | 255.61 tok/s | **293.68 tok/s** | **+14.89%** | 3.403 / 3.432 ms |
| 4,096 | 157.77 tok/s | **170.89 tok/s** | **+8.32%** | 5.855 / 5.917 ms |

The short-context gain must not be generalized to long contexts: attention and
KV-cache traffic consume a larger fraction of latency as context grows.

### Debugging and numerical assurance

The forensic debug build records an ordered trace at every logical forward
boundary. FP16 records contain hashes, finite/NaN/Inf counts, dimensions, and
min/max/mean/L2 statistics. Activation-quantization records additionally contain
the exact INT8 codes, FP32 scales, and INT32 per-64 sums. The analyzer rejects
missing or reordered stages, incomplete layers, non-finite values, invalid
scales/sums, and nondeterministic repeats.

This tracing exposed simulation differences that ordinary tolerance checks had
hidden: 877 FP16 RMSNorm values and 252 INT8 activation codes differed across
29.36 million audited values. The calibrators now call the actual production
CUDA RMSNorm and quantization kernels, including the production Hadamard
rounding boundary.

Current validation evidence includes:

- latest Python suite: **307 passed, 2 skipped** (both skips by design)
  (`reports/tests/claude_audit/pytest_pass2_final.xml`; audit fixes in
  [the repository audit](reports/CLAUDE_FULL_REPO_AUDIT.md));
- complete `make test CUDA_ARCH=sm_75`: **PASS**, including the native CUDA
  reference binaries and their selected Python suites;
- W4/W8 defined-order GEMV: 0/608 mismatches;
- W5/W6 high-bit-plane suite: 0/1,352 mismatching outputs;
- fused head, QKV, attention, normalization, quantization, gate/up, and residual
  reference suites: zero differences;
- repeat execution, one-row versus multi-row, request order, slot placement,
  and eager versus graph decode checks;
- Compute Sanitizer `memcheck`, `initcheck`, and `synccheck`: zero errors on the
  exercised low-level paths; and
- end-to-end `memcheck`: zero errors on the tested 0.6B, 1.5B, and 3B models.

#### Resolved: accepted fused residual racecheck report

The raw source defaults leave the residual fusions disabled; the accepted
359.6 tok/s configuration enables them. Earlier racecheck runs reported hazards
in `qgemv2_resnorm_quant_kernel`, previously attributed to the last-arriving-block
ticket protocol. The 2026-10-24 audit showed they were a shared-memory artifact:
the compiler widened the read of `part[8]` into an aligned 128-bit load that also
covered the last bytes of the neighbouring `sy[]` array. Aligning `part` to 16 bytes
removes the overlap, and the accepted fused configuration now reports 0 racecheck
hazards. The inter-CTA ticket protocol (global memory, outside racecheck's scope)
is argued valid under the PTX memory model in
[the audit report](reports/CLAUDE_FULL_REPO_AUDIT.md). No finite test campaign is
described as proving the engine "perfect."

The latest rejected residual research paths add 0/180 reference differences
each. RI2 uses 16 CTAs/8 warps and two regular output streams per lane; RP3 uses
the realizable 11 CTAs/24 warps for 96 columns per CTA. Their NCU results close
the final independent-stream and persistent-shape hypotheses without changing
the production default.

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
worse than shipped W4. See the [Phase B report](research/w3/results/phaseB/REPORT.md)
and [stage debug audit](research/w3/results/phaseB/DEBUG_AUDIT.md).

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
rejected representation. See [the W3-LUT report](reports/W3_LUT_SCREEN_REPORT.md).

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
Full details are in [the 1.5B/3B release audit](reports/RELEASE_AUDIT_1P5B_3B.md).

A final-binary five-round rerun at context 128 and 256 generated tokens measured
**361.9 tok/s** for Qwen3-0.6B, **138.0 tok/s** for Qwen2.5-1.5B, and
**85.4 tok/s** for Qwen2.5-3B. Fresh Nsys and bounded NCU captures show that
dense projections consume 79.4%, 92.9%, and 93.7% of GPU time respectively,
with representative heads at 95.75%--96.97% DRAM throughput. See the
[final three-model profile](reports/FINAL_THREE_MODEL_PROFILE_20261020.md) and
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
[Phase C report](reports/PHASE_C_SPECULATIVE_QTIP_REPORT_20261021.md).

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
[the Phase D report](reports/PHASE_D_400_RESULTS.md).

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
measurements are in [the Phase E report](reports/PHASE_E_EXTERNAL_DIRECTIONS.md).
The no-training constraint and the remaining measured roadmap are consolidated
in [the inference-only roadmap](reports/INFERENCE_ONLY_ROADMAP.md). Its exact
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
[the full borrowing audit](reports/OLD_ENGINE_BORROW_AUDIT.md) and its retained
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
[the architecture falsification report](reports/ARCHITECTURE_500_FALSIFICATION.md).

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
[the split-K audit](reports/RESIDUAL_SPLITK_AUDIT.md),
[the gate/up audit](reports/GATEUP_NCU_AUDIT.md),
[the overlap preregistration](reports/PREREG_RESIDUAL_OVERLAP.md), and
[the final ILP audit](reports/RESIDUAL_ILP_FINAL_AUDIT.md). The byte screen is
in [the vector-PTQ report](reports/VECTOR_PTQ_STAGE_A_REPORT.md).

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

## Hardware target

The build auto-detects the installed GPU compute capability. On the target GTX
1650 it produces native `sm_75` SASS with no PTX fallback:

```bash
make -j4
```

To state the target explicitly:

```bash
make -j4 CUDA_ARCH=sm_75
```

CUDA 13.2, a C++17 compiler, OpenMP, AVX2/FMA/F16C, and an NVIDIA driver are
required. The AVX instructions are used by the optional CPU expert path; dense
models remain GPU-resident.

The build also creates `build/cudaprops`, which lets the Python wrapper resolve
the copied hardware profile and choose measured OpenMP settings. If the machine
does not match a profile, the wrapper safely falls back to its conservative L0
settings.

## Correctness tests

Build and run the standalone native tests:

```bash
make test CUDA_ARCH=sm_75
```

The main GEMV test covers W4 and W8, group sizes 64 and 128, optional offsets
and bias, one through sixteen activation rows, fused pair execution, and a
defined-order CPU reference. Additional tests compare the optimized norm,
quantization, KV-cache, attention, and fused paths with the paths they replace.

The standalone boundary test recursively scans native, CUDA, Python, scripts,
and the nested W3 research build. It rejects imports or build inputs from a
sibling production checkout. Both the top-level and nested W3 benchmarks now
compile the vendored `kernels/carthage_qlinear.cu`, and activation diagnostics
load the locally built `carthage_qlinear` extension.

### Forensic stage debugging and profiling

The opt-in debug build checks CUDA launch status at every logical forward-stage
boundary. `CARTHAGE_STAGE_DEBUG` records ordered FP16 tensor statistics/hashes
and the exact INT8 activation codes, FP32 scales, and per-64 activation sums;
the analyzer rejects non-finite tensors, invalid scales, incorrect sums,
missing layers/stages, and nondeterministic repeat runs.

```bash
make debug CUDA_ARCH=sm_75
CUDA_LAUNCH_BLOCKING=1 \
  CARTHAGE_STAGE_DEBUG=reports/debug/trace1.jsonl \
  ./build/carthage-native-debug dump model.cbin reports/debug/dump1.bin 1,2,3,4
CUDA_LAUNCH_BLOCKING=1 \
  CARTHAGE_STAGE_DEBUG=reports/debug/trace2.jsonl \
  ./build/carthage-native-debug dump model.cbin reports/debug/dump2.bin 1,2,3,4
python3 tools/analyze_stage_trace.py reports/debug/trace1.jsonl \
  --compare reports/debug/trace2.jsonl
cmp reports/debug/dump1.bin reports/debug/dump2.bin
```

Use Compute Sanitizer separately for memory, initialization, synchronization,
and race diagnostics. Nsight Systems and bounded Nsight Compute captures use a
single reproducible wrapper and retain the exact command and tool version in a
sidecar JSON file:

```bash
compute-sanitizer --tool memcheck ./build/test_u06d_ref
compute-sanitizer --tool initcheck ./build/test_u06d_ref
compute-sanitizer --tool synccheck ./build/test_u06d_ref
python3 tools/profile_decode.py model.cbin --tool nsys --mode decodeprof \
  --context 128 --iterations 16 --name audit/model_ctx128
python3 tools/profile_decode.py model.cbin --tool ncu --mode decodeprof \
  --context 128 --iterations 2 --kernel 'regex:qgemv2_pair_kernel.*' \
  --launch-count 1 --set detailed --name audit/model_w4pair
```

The forensic modes synchronize and copy device state, so they are correctness
tools and must never be used for performance timing.

Profiler sidecars include executable and model SHA-256 hashes, context, row
count, iterations, profiler section set, exact command, and tool version. This
prevents a report captured from an older binary or a hidden context default
from being mistaken for final-code evidence.

## Convert a model

The converter uses the Python CUDA extension to quantize and repack weights.
Install the Python dependencies and build that extension first:

```bash
python3 -m pip install -r requirements.txt
make python-ext CUDA_ARCH=sm_75
python3 tools/convert.py Qwen/Qwen3-0.6B models/qwen3-0.6b-w4.cbin \
  --bits 4 --group 64 --head-bits 8 --max-len 4096
```

For the calibrated production-style W4 path, fit GPTQ weights and pass the
result to the converter:

```bash
python3 scripts/gptq_dense.py Qwen/Qwen3-0.6B --group 64
python3 tools/convert.py Qwen/Qwen3-0.6B models/qwen3-0.6b-gptq-w4.cbin \
  --bits 4 --group 64 --head-bits 8 \
  --prequant models/gptq/Qwen3-0.6B-w4g64.safetensors
```

The converter writes to a temporary file and atomically renames it only after
serialization succeeds.

## Standalone quality evaluation

`tools/quality.py` builds deterministic set-A/set-B WikiText windows using the
local Qwen tokenizers, invokes the native `llscore` path, retains every score,
and computes paired bootstrap intervals. With no task-data argument it performs
the LM screen. Supplying fixed ARC-Easy, HellaSwag, and LAMBADA subset JSON also
enables the task gate:

```bash
python3 tools/quality.py items qwen2
python3 tools/quality.py run q15_reference models/cbin/reference.cbin B
python3 tools/quality.py run q15_candidate models/cbin/candidate.cbin B
python3 tools/quality.py delta q15_reference q15_candidate B

# Full task suite from pinned upstream revisions (data/tasks/manifest.json):
python3 tools/fetch_task_data.py
python3 tools/quality.py items qwen3 --task-data data/tasks
```

The tool uses only repository-relative defaults. Generated items, native score
rows, commands, metrics, and comparison results live under
`reports/quality/suite/`.

## Run and benchmark

The CBIN stores weights, not launch policy. The accepted Qwen3-0.6B result used
the following flags, which are read once by the `Engine` constructor:

```bash
export CARTHAGE_PAIR_SILUFUSE=1
export CARTHAGE_O_RESFUSE=1
export CARTHAGE_D_RESFUSE=1
export CARTHAGE_HEAD_ARGMAX=1
export CARTHAGE_HEAD_NC=2
export CARTHAGE_HEAD_ACTIVE_WARPS=0
```

A bare native command uses conservative source defaults and is therefore not a
reproduction of the 359.6 tok/s configuration:

```bash
./build/carthage-native bench /absolute/path/model.cbin 128 256
```

For interactive use, the checked-in wrapper recognizes the accepted artifact
and applies its measured flags before creating the engine:

```bash
./tools/chat.py
# Use --raw-runtime only for a deliberate source-default comparison.
```

The direct executable applies conservative OpenMP settings before startup. For
direct Python use, apply the named configuration before construction:

```python
from runtime.native_dense import NativeDense
from runtime.production_config import apply_accepted_environment

model = "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin"
apply_accepted_environment(model)
engine = NativeDense(model, max_len=4096)
tokens, stats = engine.stream([1, 2, 3], 128, on_token=print)
engine.close()
```

Explicit caller-set values override the named configuration for controlled A/B
tests. They must still be set before `NativeDense`/`Engine` construction.

Run `./build/carthage-native` without arguments for all native CLI modes.

## Format boundary

The production engine reads W4, W5, W6, and W8 artifacts. W3 currently remains
a separately measured research path because its tested quality does not meet
the shipped W4 baseline; it must pass quality gates before full-model use.

See [PROVENANCE.md](PROVENANCE.md) for the exact production commit and
[docs/NATIVE_RUNTIME.md](docs/NATIVE_RUNTIME.md) for the `.cbin` layout and
runtime details.
