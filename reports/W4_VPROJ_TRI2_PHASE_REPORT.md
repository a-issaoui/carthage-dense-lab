# Carthage Dense Lab — W4 V-projection / TRI2 report

Date: 2026-10-20 (Africa/Tunis)  
Repository: `/home/anarchy/Dev/nvidia`  
Production source `/home/anarchy/Dev/gpu`: read-only and unchanged

## Decision

**GO** for the 13-layer mixed W8/W4 `v_proj` artifact as an experimental Pareto improvement.  It passes the two
available perplexity gates and measures **355.2 tok/s**, **+16.84%** versus the shipped 304.0 tok/s reference and
**+1.40%** versus the current 350.3 tok/s W4-head engine.

**NO-GO** for claiming the 500 tok/s objective or complete quality equivalence.  The task-suite gate is unrun, and
500 tok/s requires 2.000 ms/token versus the measured 2.815 ms/token.  Neither converting every `v_proj` (quality
failure, 360.9 tok/s) nor the tested exact speculative proposers closes that gap.

Every number below is labelled as measured, calculated, or estimated.  No unrun gate is marked passed.

## Hardware and software

- **Measured device query:** GTX 1650, compute capability 7.5, **14 SMs**, 4,096 MiB advertised / 3,904,372,736
  CUDA-visible bytes, 1 MiB L2, 128-bit memory bus, nominal 6.001 GHz memory clock.
- **Calculated vendor-clock peak:** 192.032 GB/s (`2 * 6.001 GHz * 16 bytes`).
- Driver 610.57.04; NVCC 13.2.51; PyTorch 2.11.0+cu130.
- Raw device record: `reports/debug/device_properties_20261020.txt`.

## Artifact and storage

Candidate:
`models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin`, SHA-256
`f1e3bbb77a9de79b98bd2bea29ad2fe33b8055dd909f140d920f8a36837e1e7b`.

Converted `v_proj` layers: **1, 2, 4, 5, 8, 10, 12, 13, 14, 21, 22, 25, 26**.  Their format is ordinary
asymmetric W4, group 64, with packed 4-bit codes and FP16 scale/offset: **4.500 serialized bits/weight**.  The W4
head is group 256: **4.125 serialized bits/weight**.

| Artifact | Executed linear bytes/token | Classification |
|---|---:|---|
| Shipped W8-head reference | 421.933 MB | calculated from serialized tensors |
| W4 group-256 head, V still W8 | 341.712 MB | calculated from serialized tensors |
| Mixed V `wide13` | **335.322 MB** | calculated from serialized tensors |
| All V at W4 | about 328 MB | calculated; fails source quality |

The separate 160.444 MB embedding table is resident, but decode gathers one 1,056-byte row; it is not streamed in
full every token.  The candidate removes **6.390 MB/token** versus the current W4-head artifact.  Full serialized
inspection reports no errors and a 500,190,720-byte file.  Raw inspection:
`reports/artifacts/vproj_v4wide13_exact_inspect.json`.

## Calibration correctness audit

The original calibrators used algebraically equivalent PyTorch RMSNorm/A8 code.  That did not reproduce the CUDA
kernel's 256-thread FP32 reduction tree at every rounding boundary.  Across 28 layers and 29.36M tested activation
values, the audit found:

- 877 differing FP16 RMSNorm values;
- 252 differing INT8 codes;
- worst reconstructed-activation relative L2 difference 0.01684%;
- worst absolute difference 1.3607, caused by a scale/code boundary on large late-layer activations.

Both calibrators now call the exported production CUDA `rms_norm` and `quantize_per_token` kernels and reconstruct
the exact `q * fp32_scale` values consumed by DP4A.  The legacy artifact and report were preserved with
`legacy-sim` names.  Exact recalibration changed the safetensors hash from
`ae0534cb...` to `fb39fe2b...`; per-layer reconstruction ratios moved by at most about 0.30% relative and did not
change the conclusion.

Raw audit: `reports/debug/activation_semantics_all_layers.json`.  Exact calibration:
`reports/artifacts/vproj_w4g64_prod_gptq_all_mse.json`.

## Quality

| Evaluation | Shipped W4 | Current W4 head | Mixed V `wide13` | Candidate vs shipped | Gate | Verdict |
|---|---:|---:|---:|---:|---:|---|
| WikiText-2, 16,384 tokens | 24.411695 | 24.606607 | **24.597363** | **+0.761%** | <= +2% | PASS |
| Carthage source/code, 4,096 tokens | 11.122799 | 11.389578 | **11.441620** | **+2.866%** | <= +3% | PASS |
| Task suite | — | — | not run | — | <= 2 points | **UNVERIFIED** |

The source evaluation uses the repository's fixed 32 windows.  Four windows were also used during the projection
screen, so it is not fully untouched with respect to subset selection; 28/32 windows were untouched.  WikiText-2
documents are disjoint from the training calibration set.  These caveats prevent a production-quality claim.

Raw summary: `reports/quality/v4wide13_exact_summary.json`.

## Paired performance

Command environment: CUDA graph execution, `PAIR_SILUFUSE=1`, `O_RESFUSE=1`, `D_RESFUSE=1`, `HEAD_ARGMAX=1`,
`HEAD_NC=2`, `RES_BALANCED=0`, `TRI1=1`; prompt 128; decode 512; 11 thermally interleaved runs per artifact.

| Artifact | Median | Mean | Range | VRAM | vs shipped |
|---|---:|---:|---:|---:|---:|
| Shipped | 304.0 tok/s | 303.991 | 303.7–304.2 | 626 MiB | 1.0000x |
| Current W4 head | 350.3 tok/s | 350.291 | 349.6–350.5 | 702 MiB | 1.1523x |
| Mixed V `wide13` | **355.2 tok/s** | **355.182** | **354.8–355.4** | **696 MiB** | **1.1684x** |

Candidate latency is 2.8153 ms/token.  Improvement over the current W4-head engine is **1.0140x (+1.40%)**.
Raw paired report: `reports/performance/v4wide13_exact_vs_baselines_paired_128_512.json`.

## TRI2 kernel and profiler evidence

The old tri-projection launcher accepted only W8 V.  W4 V silently fell back to a Q/K pair plus a separate V launch,
which erased almost all byte savings.  `qgemv2_tri_kernel<B3>` now supports B3=4 or 8 without expanding weights.

- **Measured Nsys, normal graph:** W8-V TRI kernel 19.050 us/layer; W4-V TRI2 16.009 us/layer.
- **Measured Nsys:** total GPU kernel sum falls from 2.7634 to 2.7229 ms/token, saving 40.47 us/token.  Launch count
  remains 171/token.
- **Measured NCU basic (profiler-instrumented):** W4-V TRI2 19.17 us average, 81.55% DRAM throughput, 64
  registers/thread, 89.28% achieved occupancy.  W8-V TRI is 22.25 us, 81.17% DRAM, 64 registers/thread, 84.45%
  achieved occupancy.  NCU durations include instrumentation and must not replace Nsys timing.

Raw profiles:

- `profiles/g256_current/qwen3_decode.nsys-rep`
- `profiles/v4wide13_exact/qwen3_decode.nsys-rep`
- `profiles/v4wide13_exact/tri_basic.ncu-rep`

## Correctness and safety

- TRI1/TRI2 fused versus separate: **0/2 differing cases**.
- Generic GEMV reference: **0/608 mismatches**.
- Head GEMV+argmax: **0/40 mismatches**.
- Fused norm/quant, SiLU, attention, O-residual and down-residual contracts: all byte-identical.
- Compute Sanitizer on the integrated candidate: **0 errors**.
- Full `make test`: all native binaries passed; Python suites **6 + 11 + 1 tests passed**.
- Two duplicate test-only `CK` macro warnings were fixed and both affected reference binaries re-passed.

Raw logs:
`reports/debug/tri2_gemv_ref_exact_recheck.txt`, `reports/debug/u06d_ref_exact_recheck.txt`,
`reports/debug/v4wide13_compute_sanitizer.txt`, and `reports/debug/full_make_test_v4tri2.txt`.

## 500 tok/s analysis

The target needs 2.000 ms/token, a **0.815 ms** reduction from `wide13`.

**Calculated pure-byte bound:** 335.322 MB / 192.032 GB/s = 1.746 ms/token, or 572.7 tok/s, before attention,
RoPE, reductions, synchronization, or graph-node gaps.  Therefore 500 is not forbidden by weight bytes alone.
However, adding the currently measured context-128 attention + RoPE cost (~0.327 ms) already gives 2.073 ms, or
482 tok/s, even while assuming every weight byte reaches theoretical peak bandwidth and all other overhead vanishes.
This is a conditional ceiling, not a proof that attention cannot improve.

**Measured R=1 observation:** end-to-end payload rate is 119.1 GB/s.  The 92 us gap between 2.723 ms GPU kernel sum
and 2.815 ms wall time is too small for launch removal to reach 500.  Deleting the complete 445 us head would still
leave roughly 2.37 ms/token (~422 tok/s) at the current body cost.

Conclusion: ordinary R=1 kernel tuning can still recover a few percent, but not the required 40.8%.

## Multi-token verification and early-exit falsification

Exact verifier measurements on `wide13`:

| Rows R | Wall time/pass | Perfect-acceptance ceiling |
|---:|---:|---:|
| 1 | 2.854 ms | 350 tok/s |
| 2 | 3.704 ms | 540 tok/s |
| 4 | 4.634 ms | 863 tok/s |
| 8 | 6.486 ms | 1,233 tok/s |

At R=4, a zero-cost proposer needs at least 2.317 output tokens/pass (1.317 accepted drafts) to reach 500.  Existing
prompt lookup measures only 1.05 tokens/pass and 1.03x on six code prompts.  The optimistic global n-gram screen is
also negative.  The external Qwen2.5 draft is 0.47–0.57x, and the rank-256 MTP screen has only 15.3% first-horizon
acceptance.

An exact-CUDA early-head screen was added before building a self-draft runtime.  It uses candidate-generated residual
dumps and the serialized production W4 head.  Its final-depth logits are **bit-identical** to the native dump for all
1,215,488 checked last-row logits across both domains.

| Early depth | WikiText-2 one-step agreement | Source/code one-step agreement |
|---:|---:|---:|
| 8 | 6.93% | 2.15% |
| 16 | 13.28% | 4.10% |
| 20 | 25.29% | 24.32% |
| 24 | 52.54% | 61.33% |

Depth 8 is approximately the deepest proposal that could fit the R=4 perfect-acceptance cost budget; its agreement is
negligible.  Depth 24 is both below the zero-cost agreement screen and nearly as expensive as the target.  **NO-GO on
an untrained early-exit/self-draft head.**

Raw timing/profiles:
`reports/performance/speculation/v4wide13_exact_rowcost.txt`,
`profiles/speculation/v4wide13_r{1,2,4,8}_nsys.nsys-rep`,
`profiles/speculation/v4wide13_r4_qgemv_basic.ncu-rep`,
`profiles/speculation/v4wide13_r4_attention_basic.ncu-rep`.
Early-exit data: `reports/performance/speculation/v4wide13_early_exit_screen.json`.

## Ranked next directions

1. **Distilled in-family speculative proposer, trained for this exact target.**  The verifier can exceed 500, but only
   with high prefix acceptance and proposal cost around or below 1 ms/token.  A small Qwen3-compatible draft or
   recurrent multi-token head should be trained against the quantized target's greedy distribution; the unrelated
   Qwen2.5 draft and untrained early exit are closed.
2. **Structured layer/width pruning with recovery training.**  Reaching 500 at R=1 needs operation and byte removal
   across the 255 MB body, not another metadata tweak.  Screen layer/MLP-width sensitivity, then short distillation;
   retain regular dense DP4A shapes.  This is approximate and must pass the full task suite.
3. **Block/codebook compression feasibility before a kernel.**  Measure W4 code entropy and block-vector distortion
   on all projection classes.  Continue only if serialized traffic can fall by at least ~25% with regular coalesced
   decode and W4-level reconstruction.  Conventional W3, selected-channel correction, and naive W3/W4 blocks remain
   closed.

Persistent-kernel and further fusion work remains useful for incremental R=1 gains, but it is not presented as a path
to 500 tok/s.

## Reproduction commands

```bash
# Exact V calibration
python3 tools/calibrate_gptq_w4_vproj.py \
  models/cbin/qwen3-0.6b-gptq-had-v8-head4.cbin research/head_calibration/wt_train \
  models/gptq/qwen3-0.6b-vproj-w4g64-prod-gptq-all-mse.safetensors \
  --eval wt2=research/vproj_calibration/wt2_eval \
  --eval source=research/vproj_calibration/source_eval --layers all --mse \
  --report reports/artifacts/vproj_w4g64_prod_gptq_all_mse.json

# Reference and safety gates
make test
compute-sanitizer --tool memcheck --error-exitcode 99 \
  ./build/carthage-native bench models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin 128 8

# Paired decode (with the CARTHAGE_* environment recorded in the JSON)
python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  models/cbin/qwen3-0.6b-gptq-had-v8.cbin \
  models/cbin/qwen3-0.6b-head-w4g256-prod-gptq.cbin \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin \
  --runs 11 --prompt 128 --tokens 512 \
  --out reports/performance/v4wide13_exact_vs_baselines_paired_128_512.json

# Nsys/NCU wrappers (set the same CARTHAGE_* environment first)
python3 tools/profile_decode.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin \
  --tool nsys --mode decodeprof --context 128 --iterations 20 --name v4wide13_exact/qwen3_decode
python3 tools/profile_decode.py models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin \
  --tool ncu --mode vprof --rows 4 --iterations 1 --set basic \
  --kernel 'regex:.*qgemv2_kernel.*' --name speculation/v4wide13_r4_qgemv_basic
```

Future promotion rule: every performance-affecting change must include a deterministic reference/debug test,
Compute Sanitizer for new memory access patterns, paired end-to-end timing, Nsys timeline evidence, and NCU counters
for the changed kernel.  Data-only and compile-hygiene changes require deterministic validation but no meaningless NCU
pass.
