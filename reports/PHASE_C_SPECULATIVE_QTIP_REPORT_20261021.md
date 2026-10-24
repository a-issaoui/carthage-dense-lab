# Phase C: learned chain proposer and QTIP distortion screen

Date: 2026-10-21  
Device: NVIDIA GeForce GTX 1650 (TU117, SM 7.5, 14 SMs)  
Driver: 610.57.04  
CUDA compiler: 13.2.51  
Nsight Systems: 2025.6.3  
Nsight Compute / Compute Sanitizer: 2026.1.0  
Final executable SHA-256: `22bff6daa702f0b42a01645d072848077c23f9a06cdffd8bf72df827655f8ce2`

## Decision

**NO-GO for CUDA integration of both candidates screened in this phase.**

This is not a claim that official EAGLE-3, DFlash, or QTIP can never work. It
means the implementations actually measured here do not clear their required
offline gates:

- The EAGLE-3-style causal chain proposer emits only **1.261 target tokens per
  verifier pass on source/code** and **1.330 on WikiText-2**. At matched context
  128, the measured R=4 verifier alone needs 2.0555 emitted tokens/pass for 500
  tok/s even with a physically impossible zero-cost proposer. Including this
  proposer's optimistic bandwidth-floor cost raises the requirement to 2.221.
- Pinned-upstream QTIP 3-bit quantization is much better than scalar W3, but its
  layer-14 `down_proj` squared output error is **1.269x shipped W4 on
  source/code and 2.967x on WikiText-2**. It therefore fails the deliberately
  permissive cross-domain projection screen of at most 1.5x W4 error.
- QTIP's upstream inference kernels use FP16 MMA paths for newer NVIDIA
  architectures. There is no measured TU117 DP4A decoder. A CUDA speed claim
  for this representation would therefore be fabricated.

The production engine was not changed by either rejected experiment.

## Claim classification

| Result | Classification |
| --- | --- |
| 361.8 / 138.0 / 85.4 tok/s final three-model rerun | Measured, five interleaved runs |
| R=1..16 verifier costs | Measured native CUDA execution |
| Proposer prefix acceptance and emitted tokens/pass | Measured offline on held-out target-greedy states |
| Proposer 284.0--299.5 tok/s | Upper-bound estimate from measured verifier plus optimistic draft byte floor |
| QTIP projection error and 3.0339 file bpw | Measured from the serialized artifact |
| QTIP TU117 speed | Unmeasured; no compatible kernel exists |
| Complete-model QTIP/proposer quality | Unrun; offline gates failed first |

## 1. Corrected target-state capture

### Bug found by stage debugging

The first capture prototype generated a continuation with production `w1` and
replayed it through an S=16 prefill dump. That replay is not semantically
identical to a sequence of S=1 decode calls. Exact serialized-head checks found
1/8 current-state and 3/24 future-state argmax mismatches in a smoke sample.
Those data were invalidated and retained only as historical v1 artifacts in
the non-`_decode` directories.

The corrected native `greedydump` path:

1. prefills the prompt;
2. performs genuine eager S=1 greedy decode calls;
3. captures the residual before layer 0 and after every transformer layer;
4. stores N+1 token IDs for N states; and
5. requires every ID to match a separate fresh-process, graph-backed `w1`
   continuation exactly.

Capture uses eager launches only because every-depth diagnostic copies require
synchronization and cannot execute during CUDA graph capture. This is a data
capture mechanism, not a latency benchmark. The independent `w1` equality
check ties its token semantics back to production graph execution.

### Debug evidence

- Exact W4-head alignment on the final screen: 0/256 current-state mismatches
  and 0/768 future-state mismatches for calibration, source/code, and
  WikiText-2 independently.
- Every binary dump has an exact expected byte count, SHA-256, and all-finite
  FP16 scan.
- Two fresh `w1` processes must produce identical continuations.
- Calibration/evaluation document separation is checked using the underlying
  source-text SHA and document IDs, not token offsets or generated item-file
  identity.
- Compute Sanitizer on the exact final native capture path: memcheck 0 errors,
  initcheck 0 errors, synccheck 0 errors, and racecheck 0 hazards. Every tool
  emitted byte-identical residual and token artifacts.
- A separately rebuilt `CARTHAGE_DEBUG_LAUNCH` binary recorded 453 ordered
  stage records twice: 339 FP16 tensors and 113 A8 quantization boundaries.
  The analyzer found zero non-finite tensors, invalid scales, activation-sum
  mismatches, missing stages, or repeat-run mismatches; the two binary dumps
  and two JSONL traces are byte-identical.
- The final repository-wide Python run reports 234 tests, zero failures, zero
  errors, and 23 hardware/data-dependent skips. The complete native reference
  target also passes: defined-order W4/W8/fused CUDA references have zero
  mismatches, and both synthetic and real-weight W3 arithmetic harnesses have
  zero implementation-correctness failures (independent of W3's rejected
  approximation quality).

The final audit also caught a context mismatch in the profiling CLI: `rowcost`
and `vprof` silently used context 300 even when the surrounding experiment was
context 128. Both commands now accept, validate, execute, and record an
explicit context. The context-300 logs are preserved; all gates below use the
new context-128 measurement.

Raw sanitizer outputs are in
`reports/debug/phase_c_final_{memcheck,initcheck,synccheck,racecheck}_20261021.txt`.
The detailed stage result is
`reports/debug/phase_c_final_stage_audit_20261021.json`.

## 2. Measured verifier economics

The native target already supports 1--16 verification rows. These are measured
wall latencies, not the dense/non-dense analytical approximation:

| Rows | Verifier latency | 500 tok/s tokens/pass required, zero draft cost |
| ---: | ---: | ---: |
| 1 | 2.772 ms | -- |
| 2 | 3.455 ms | 1.728 |
| 3 | 3.769 ms | 1.885 |
| 4 | **4.111 ms** | **2.0555** |
| 5 | 4.881 ms | 2.441 |
| 8 | 5.420 ms | 2.710 |
| 16 | 9.032 ms | 4.516 |

For three drafts, the measured proposer below has an optimistic 0.1101 ms
bandwidth floor per autoregressive step. Its calculated total is therefore
4.4413 ms/pass and 500 tok/s requires 2.2206 emitted tokens/pass. The
zero-draft-cost break-even against the measured 2.7640 ms ordinary step is
1.487 tokens/pass; including the same draft floor raises break-even to 1.607.
This is specific to R=4, context 128, and three autoregressive drafts—not a
universal speculative-decoding threshold.

Raw data:

- `reports/performance/speculation/final_gu128all_rowcost_ctx128_20261021.txt`
- `reports/performance/speculation/final_gu128all_500tps_gates_ctx128_20261021.json`
- `research/mtp/eagle3/results/chain_docs80_v32k_w512_e5_ctx128_recalc.json`
- `tools/speculation_gate.py`

## 3. EAGLE-3-style causal proposer screen

This is explicitly an **EAGLE-3-style falsification prototype**, not a faithful
reproduction of the paper's full training recipe. It fuses target residuals at
depths 7, 14, and 28, uses one causal transformer layer, predicts directly
through a compact subset of the exact serialized W4 head, feeds its own tokens
back during rollout loss/evaluation, and applies an auxiliary hidden-state MSE.

The largest screen used:

- 32 WikiText-2 and 48 source/code document-distinct calibration rollouts;
- 8 WikiText-2 and 8 source/code held-out rollouts;
- 15,120 training examples and 1,512 held-out examples per domain;
- width 512, 8 heads, three drafts, five epochs;
- 32,768 candidate tokens and 5,253,120 trainable parameters; and
- deterministic seed 20261021.

### Results

| Evaluation | Candidate coverage | Prefix histogram (0/1/2/3 drafts) | Emitted tokens/pass | Zero-draft ceiling | Estimated with draft floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source/code | 95.150% | 1264 / 155 / 39 / 54 | **1.2612** | 306.8 tok/s | 284.0 tok/s |
| WikiText-2 | 95.216% | 1170 / 228 / 71 / 43 | **1.3300** | 323.5 tok/s | 299.5 tok/s |

The pooled positions are serially correlated within documents, so they are not
misreported as 1,512 independent samples. A saved-checkpoint rerun by document
measured source/code rates from 1.0053 to 1.8624 and WikiText-2 rates from
1.0000 to 1.7989 tokens/pass. The large spread confirms domain/document
sensitivity; neither pooled domain mean reaches the 1.487 zero-cost break-even
gate, and several individual documents receive almost no speculative benefit.

The zero-draft ceilings are already below the current 361.8 tok/s engine, and
both emitted-token rates are below even the 1.487 zero-cost break-even gate.
No CUDA proposer implementation can rescue this trained model with the current
R=4 verifier. An 8K/width-256
ablation and a 32K/width-512 ten-epoch ablation reached the same regime
(1.18--1.30 emitted tokens/pass). The 32K candidate coverage of about 95.2%
shows that compact-vocabulary misses are a rejection source, but the much lower
16--23% first-draft accuracy is the larger failure. More epochs or vocabulary
rows alone did not
produce the factor-of-two acceptance increase required.

What is falsified: this architecture, training set scale, loss, and candidate
strategy. What is not falsified: a faithful, much larger in-family EAGLE-3 or
one-pass DFlash training program. Such a program must still clear the measured
acceptance gate before any CUDA runtime work.

Primary files:

- `tools/make_greedy_feature_dumps.py`
- `native/carthage_native.cpp` (`greedydump`)
- `research/mtp/eagle3_chain_screen.py`
- `research/mtp/eagle3/results/chain_docs80_v32k_w512_e5.json`
- `research/mtp/eagle3/results/chain_docs80_v32k_w512_e5_per_document.json`
- `reports/performance/speculation/eagle3_chain_docs80_v32k_w512_e5_20261021.txt`

## 4. Pinned-upstream QTIP 3-bit screen

The official QTIP repository is preserved unmodified at
`research/vendor/qtip_upstream`, commit
`e90c6688c8dfae326a3a81b5eb032db7c6680ec0`, GPL-3.0. The screen uses its
bitshift trellis codebook, Viterbi quantizer, LDLQ compensation, and Hadamard
incoherence routines. Carthage supplies only the real projection, activation
Hessian, serialized-W4 reference, checks, and report.

Configuration: L=16, K=3, V=2, 9-bit table index, 16x16 tiles, full
1,048,576-sample Gaussian k-means LUT, scale override 0.9, damping 0.01,
262,144 calibration tokens, seed 20261021. Quantization took 113.74 seconds.

### Serialization and arithmetic checks

- Shape: layer-14 `down_proj`, 1024 x 3072.
- Logical trellis rate: exactly 3.0 bpw.
- Actual `torch.save` artifact: 1,192,969 bytes = **3.033877 bpw**, including
  sign vectors, global scale, LUT, and container overhead.
- Packed-index round trip: exact.
- Reconstructed rotated weights after reload: max absolute difference 0.
- Incoherence-transform inverse: checked before quantization.

### Held-out projection quality

| Domain | QTIP rel-L2 p50 / p99 | QTIP cosine | QTIP squared error | Shipped W4 squared error | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source/code | 0.10765 / 0.13768 | 0.994187 | 16,865.29 | 13,289.57 | **1.269x** |
| WikiText-2 | 0.10447 / 0.13419 | 0.994520 | 13,465.19 | 4,537.57 | **2.967x** |

QTIP is materially stronger than the earlier scalar W3 family, whose best
screens were roughly 2.8x to 20x W4 error depending on method and domain. It is
still not W4-like across both held-out domains. The 0.9 scale run improved the
WikiText-2 ratio only from 3.034x to 2.967x, so another local scale tweak was
not justified.

Primary files:

- `research/qtip/upstream_distortion_screen.py`
- `research/qtip/results/l14_down_qtip3_scale090.json`
- `research/qtip/artifacts/l14_down_qtip3_scale090.pt`
- `reports/performance/speculation/qtip3_l14_down_scale090_20261021.txt`

## 5. Final production rerun and fresh profiler attribution

No rejected research path was linked into production. The final executable was
benchmarked in five randomized complete rounds, prompt 128, generation 256:

| Artifact | Median tok/s | Range | Latency | Weights | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B quality-gated W4/W8 | **361.8** | 361.7--362.1 | 2.764 ms | 471.7 MiB | 616 MiB |
| Qwen2.5-1.5B W4/W8 | **138.0** | 137.9--138.1 | 7.246 ms | 1,111.8 MiB | 1,248 MiB |
| Qwen2.5-3B W4/W8 RTN | **85.4** | 85.3--85.4 | 11.710 ms | 1,796.9 MiB | 1,948 MiB |

Fresh 16-token Nsys traces attribute 78.30%, 92.93%, and 93.70% of their GPU
kernel sums to dense qGEMV kernels. The instrumented kernel sums are 2.857,
7.228, and 11.694 ms/token. The 1.5B/3B sums match ordinary wall latency; the
0.6B trace is 3.4% slower than its interleaved benchmark, so it is used only
for within-trace attribution, not as the production throughput number.

Fresh bounded NCU captures:

| Model / kernel | Duration | DRAM throughput | Memory rate | SM throughput | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B W4 head | 442.75 us | **95.70%** | 182.71 GB/s | 25.24% | 94.79% |
| 0.6B W4 gate/up pair | 25.15 us | 82.95% | 145.62 GB/s | 22.61% | 95.93% |
| 1.5B W8 head | 1.30 ms | **96.66%** | 185.04 GB/s | 16.15% | 95.92% |
| 1.5B W4 gate/up pair | 91.71 us | 91.17% | 172.64 GB/s | 25.92% | 97.65% |
| 3B W8 head | 1.73 ms | **96.97%** | 185.69 GB/s | 15.91% | 97.74% |
| 3B W4 gate/up pair | 148.32 us | 92.52% | 173.65 GB/s | 25.03% | 98.63% |

This reconfirms the bottleneck: repeatedly streamed model bytes, especially
the transformer body. It does not support launch overhead, occupancy, or DP4A
compute as the dominant remaining short-context limit.

### The R=4 verifier is not at its hardware floor

An independent red-team review correctly challenged treating 4.111 ms as
immutable. Fresh matched-context R=4 Nsys/NCU shows:

- W4 qGEMV is 42.3% of the instrumented pass, fused W4 gate/up is 29.2%, and
  attention is 12.7%.
- The R=4 W4 head takes 519.49 us at 82.05% DRAM and 49.71% SM throughput,
  versus the R=1 head's 442.75 us at 95.70% DRAM and 25.24% SM.
- R=4 attention takes 18.74 us/layer at only 18.82% DRAM but 44.85% SM.

Thus multi-row verification has a distinct compute/small-grid optimization
opportunity even though R=1 is bandwidth-saturated. However, this measured
proposer would need the complete pass below 3.67 ms even with zero draft cost
merely to beat 361.8 tok/s, or below about 3.34 ms with its draft floor.
Reaching 500 tok/s with its 1.33 tokens/pass would require a total pass below
2.66 ms. Verifier work is an enabling experiment for a stronger proposer, not
a path by itself to the mission target.

Raw outputs:

- `reports/performance/final_three_models_phase_c_ctx128_20261021.json`
- `profiles/phase_c_final/{06b,15b,3b}_ctx128.nsys-rep`
- `profiles/phase_c_final/{06b,15b,3b}_{head,pair}.ncu-rep`
- `profiles/phase_c_final/06b_r4_ctx128.nsys-rep`
- `profiles/phase_c_final/06b_r4_{head,attention}_ctx128.ncu-rep`
- matching `.kernels.csv`, `.details.csv`, `.log`, and `.metadata.json` files

Every refreshed profile sidecar records the final executable SHA-256, model
SHA-256, context, iteration count, section set, exact command, and profiler
version. The final pytest XML is
`reports/tests/final_phase_c_pytest_20261021.xml`; the complete native test log
is `reports/tests/final_phase_c_make_test_after_context_fix_20261021.txt`.

## 6. Reproduction commands

```bash
# Complete legacy CUDA/reference suite plus all Phase C unit tests
make test

# Exact production-state captures (repeat for document-disjoint index sets)
python3 tools/make_greedy_feature_dumps.py \
  --model models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --items data/wikitext2-test-128x128.llscore \
  --out research/mtp/eagle3/eval_wt2_docs8 \
  --indices 40,41,42,44,45,46,47,48 --prompt-tokens 64 --sequence-tokens 256

# Largest causal proposer screen
python3 research/mtp/eagle3_chain_screen.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  research/mtp/eagle3/cal_wt2_docs32 \
  --cal-extra research/mtp/eagle3/cal_source_docs48 \
  --eval wt2=research/mtp/eagle3/eval_wt2_docs8 \
  --eval source=research/mtp/eagle3/eval_source_docs8 \
  --depths 7,14,28 --drafts 3 --candidate-vocab 32768 \
  --width 512 --heads 8 --epochs 5 --batch 24 --debug-rows 256 \
  --rowcost reports/performance/speculation/final_gu128all_rowcost_ctx128_20261021.txt \
  --out research/mtp/eagle3/results/chain_docs80_v32k_w512_e5.json

# QTIP distortion screen
python3 research/qtip/upstream_distortion_screen.py --seed 20261021 \
  --damp 0.01 --scale-override 0.9 \
  --artifact research/qtip/artifacts/l14_down_qtip3_scale090.pt \
  --out research/qtip/results/l14_down_qtip3_scale090.json

# Final three-model throughput rerun
python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  models/cbin/qwen2.5-3b-w4g64-head8-rtn.cbin \
  --runs 5 --prompt 128 --tokens 256 --seed 20261021 \
  --out reports/performance/final_three_models_phase_c_ctx128_20261021.json
```

## 7. Ranked next directions

1. **Recovery-trained regular width/depth reduction or a distilled smaller
   target.** This attacks the repeatedly streamed transformer body while
   preserving regular DP4A matrices. The no-recovery layer-deletion result does
   not falsify structured reduction with recovery training.
2. **A bounded R=4 verifier optimization probe, then faithful in-family
   speculative training only at substantially larger scale.** The multi-row
   path is not saturated like R=1. First establish a realistic optimized
   verifier cost; then derive a new configuration-specific acceptance gate.
   This phase's small EAGLE-3-style model remains closed.
3. **Trellis/vector quantization gated first by an SM75 decoder feasibility
   probe, then recovery/QAT.** QTIP is the first sub-4-bit screen to approach W4 on
   one domain, but PTQ misses badly on the other and its upstream kernel cannot
   run on TU117. Both quality and instruction-cost gates must pass before a
   full runtime.

## Final answer to the research question

The current engine remains a strong W4 result, but **500 tok/s has not been
achieved**. The measured evidence says conventional R=1 kernel polishing will
not close the gap. This particular learned proposer does not supply enough
accepted tokens per weight load, and this QTIP PTQ artifact does not preserve
W4-like projection quality across domains. The next credible work must change
the model with recovery training or produce a much stronger target-conditioned
proposer before any additional CUDA implementation is justified.
