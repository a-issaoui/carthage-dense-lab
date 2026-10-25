# Carthage Dense Lab: calibrated W4 group-128 body experiment

Date: 2026-10-20  
Hardware: NVIDIA GeForce GTX 1650, TU117/Turing, 14 SMs, SM 7.5, 4,096 MiB, 128-bit GDDR6  
Repository: `/home/anarchy/Dev/nvidia` (standalone); `/home/anarchy/Dev/gpu` was not modified

## Decision

**GO for the calibrated W4 group-128 gate/up artifact as the current short-context engine.**

The promoted artifact is:

`models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

- SHA-256: `cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34`
- Measured paired short-context decode: **359.6 tok/s**, versus **304.1 tok/s** shipped
- Measured speedup: **1.1825x (+18.25%)**
- WikiText-2 16K perplexity: **24.788609**, **+1.544%** versus shipped
- Source/code 4K perplexity: **11.371740**, **+2.238%** versus shipped
- Measured peak VRAM in the 128/512 paired benchmark: **690 MiB**
- Calculated streamed linear bytes: **329.817120 MB/token**

This is not a path to 500 tok/s by itself. At a real 4,096-token starting context, the measured gain falls to
8.32% because attention and KV traffic become a larger fraction of latency.

## What changed

The accepted artifact combines independently calibrated changes:

1. Production-activation GPTQ W4 `lm_head`, group 256.
2. Production-activation GPTQ W4 `v_proj` on the 13 previously accepted layers
   `[1, 2, 4, 5, 8, 10, 12, 13, 14, 21, 22, 25, 26]`.
3. Production-activation GPTQ W4 `gate_proj` and `up_proj` on all 28 layers, group 128 instead of group 64.
4. Existing exact fused decode kernels: QKV/TRI2, pair+SiLU+quantize, output residual fusion, down residual fusion,
   and fused vocabulary-head argmax.

No conventional W3 tensor is used in the promoted model. W3 remains available in the standalone research tree and
continues to fail the established quality screen.

## Exact production-activation calibration

The native `qdump` path records the inputs to the two MLP quantization boundaries:

- stage 1: the exact per-64 A8 input shared by `gate_proj` and `up_proj`;
- stage 2: the exact per-64 A8 input to `down_proj` after fused SiLU-product quantization.

Each record contains the serialized INT8 codes, FP32 scales, and INT32 sums used by CUDA. Both the native writer and
Python reader revalidate every per-64 activation sum. Calibration used 4,096 rows; WikiText-2 and source/code each used
1,024 document-disjoint held-out rows for projection screening.

The all-MLP group-128 candidate was rejected: converting `down_proj` as well produced +3.58% source/code perplexity
on the 4K screen, above the +3% gate. The accepted candidate therefore changes gate/up only.

## Serialized storage and byte accounting

All byte claims below come from serialized tensor sizes, not formulas alone.

| Quantity | Result | Classification |
| --- | ---: | --- |
| Accepted `.cbin` file size | 494,685,440 bytes | measured from file |
| All serialized linear storage | 490,260,480 bytes | parsed from header |
| W4 payload | 290,127,872 bytes | parsed from header |
| W4 metadata | 23,468,032 bytes | parsed from header |
| W4 effective storage across W4 tensors | 4.32355 bpw | calculated from serialized bytes |
| Gate/up group-128 saving | 5,505,024 bytes/token | exact serialized delta |
| Executed linear bytes/token | 329,817,120 bytes | calculated, embedding table excluded |

The resident W8 embedding table is counted in file/VRAM storage but decode gathers one row; it is not streamed as a
full matrix every token. The W4 head is streamed.

At the device's 192.032 GB/s nominal bandwidth, the pure-byte lower bound is 1.718 ms/token, or 582.2 tok/s. This is a
**calculated impossible ideal**: it excludes attention, KV traffic, reductions, launch gaps, unpacking and all
nonlinear work. The measured 359.6 tok/s corresponds to 118.6 GB/s of executed-linear payload at end-to-end level.

## Quality

Both comparisons use the real native serialized execution path and the shipped W4 transformer/W8-head model as the
reference.

| Evaluation | Shipped | Accepted | Relative change | Gate | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| WikiText-2, 128 x 128 tokens | 24.411695 | 24.788609 | +1.544% | <= +2% | PASS |
| Source/code, 32 x 128 tokens | 11.122799 | 11.371740 | +2.238% | <= +3% | PASS |

The task-suite accuracy gate is **unmeasured** because this standalone repository does not contain a task-suite dataset
or evaluator. It is not marked passed.

The group-1024-head composition was also falsified:

- all gate/up + group-1024 head: WikiText-2 16K = 24.970110, +2.287%, **quality FAIL**;
- conservative 13-layer gate/up + group-1024 head: WikiText-2 16K = 24.829174, +1.710%, quality pass, but
  358.4 tok/s versus 359.6 tok/s for the accepted group-256 model, **performance NO-GO**.

## Paired performance

All measurements are thermally interleaved by `tools/bench_models.py` under the machine-wide measuring lock. The main
comparison uses 11 runs per model, 128 prompt tokens and 512 timed decode tokens.

| Model | Median tok/s | Range | Latency | Peak VRAM |
| --- | ---: | ---: | ---: | ---: |
| Shipped `qwen3-0.6b-gptq-had-v8.cbin` | 304.1 | 303.9-304.2 | 3.288 ms/token | 626 MiB |
| Accepted group-128 gate/up | **359.6** | 359.3-359.8 | **2.781 ms/token** | 690 MiB |

Measured speedup: **+18.25%**. This clears the +15% short-context paired-decode and 3,400 MiB VRAM gates.

### Real starting-context decode

`decodebench` performs teacher-forced one-row decode after a real prefill and reports median throughput over five
interleaved process runs, each containing three timed repetitions of 128 decode tokens.

| Starting context | Shipped | Accepted | Speedup | Accepted median / p95 token latency |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 307.42 tok/s | **365.09 tok/s** | **+18.76%** | 2.739 / 2.775 ms |
| 1,024 | 255.61 tok/s | **293.68 tok/s** | **+14.89%** | 3.403 / 3.432 ms |
| 4,096 | 157.77 tok/s | **170.89 tok/s** | **+8.32%** | 5.855 / 5.917 ms |

The optimization does not meet +15% at 1,024 or 4,096 context. The short-context headline must not be generalized to
long-context workloads.

## Numerical and memory-safety audit

- Two independent `detcheck` processes produced identical 9,723,904-byte FP32 output files with SHA-256
  `b16a8992033493b9f3807659097e4598d8b0edfa10f63a9306c8c07fa3f0f4b4`.
- Repeat, one-row versus four-row, request ordering, slot placement, and eager versus graph comparisons were bit exact.
- The known chunk-16 prefill versus GEMM prefill axis was not bit exact (15/16 argmax agreement); this is an existing
  different-kernel association difference, not a decode regression.
- `make test`: 608/608 GEMV cases, 80/80 HA2/HA3 head cases, all fused reference matrices, 1,352 high-bit cases, all
  real serialized W3 arithmetic checks, and 18 Python tests passed.
- Compute Sanitizer, low-level GEMV reference: **0 errors**.
- Compute Sanitizer, end-to-end accepted model: **0 errors**.

## Nsys and NCU bottleneck evidence

Nsys, 20 actual-context decode tokens:

| Metric | Group 64 gate/up | Group 128 gate/up | Delta |
| --- | ---: | ---: | ---: |
| Pair+SiLU kernel average | 25.482 us | 24.417 us | -1.065 us/layer |
| Pair+SiLU kernel sum/token | 713.505 us | 683.679 us | **-29.826 us/token** |
| All GPU kernel sum/token | 2,727.387 us | 2,714.740 us | -12.647 us/token in this capture |

The per-kernel saving predicts 359.31 tok/s from the 355.5 tok/s predecessor; the measured paired result is 359.6
tok/s. The all-kernel Nsys delta is noisier because unrelated kernels ran slightly slower in the second capture.

NCU profiles all 28 fused pair launches. Launch geometry remains 96 blocks x 256 threads, 64 registers/thread and
100% theoretical occupancy.

| NCU metric, average per launch | Group 64 | Group 128 | Delta |
| --- | ---: | ---: | ---: |
| Duration, detailed replay | 29.05 us | 27.51 us | -5.30% |
| DRAM bytes read | 3.56 MB | 3.37 MB | -0.19 MB |
| L2 requested bytes | 3.72 MB | 3.52 MB | -0.20 MB |
| Warp instructions | 467,376 | 426,672 | -8.71% |
| Global-load instructions | 40,128 | 37,056 | -7.66% |
| Branch instructions | 12,192 | 8,352 | -31.50% |
| Achieved occupancy | 92.05% | 92.24% | neutral |

The speedup is therefore explained by lower real memory traffic and fewer group-loop instructions. It is not an
occupancy artifact.

## Current bottleneck and the 500 tok/s goal

At 359.6 tok/s the short-context budget is 2.781 ms/token. Reaching 500 tok/s requires 2.000 ms/token, a further
**781 us/token** reduction (28.1%). The accepted W4 group change saved roughly 30 us/token in the affected projection
sum. Repeating metadata reductions cannot close the remaining gap.

For exact single-token decode, 329.8 MB of executed linear traffic already imposes a 1.718 ms ideal byte floor at
nominal bandwidth before attention and all overhead. A robust 500 tok/s design therefore needs one of:

1. exact multi-token verification with a much stronger near-zero-cost proposer;
2. regular structured model reduction with recovery training/distillation;
3. a new sub-W4 representation that survives full-model quality, unlike the tested uniform W3 family.

Prompt/context n-gram lookup, unrelated external drafts, the tested rank-256 MTP head, exact vocabulary pruning,
selected-channel W3 correction, and naive mixed W3/W4 blocks are already measured negative directions and should not
be repeated unchanged.

## Reproduction

Environment recorded in `reports/debug/mlp_g128/environment_versions.txt`:

- driver 610.57.04;
- CUDA compiler 13.2;
- NCU 2026.1;
- Nsys 2025.6.3;
- Python 3.12.13;
- native binary SHA-256 `6f5eadff1e338ff28c86c0d790aa569206636825f84d281e33361f8576e38d0a`.

Core commands:

```bash
# The CBIN does not embed launch policy. Set the accepted runtime flags before
# constructing Engine; bare source defaults are a different, slower configuration.
export CARTHAGE_PAIR_SILUFUSE=1
export CARTHAGE_O_RESFUSE=1
export CARTHAGE_D_RESFUSE=1
export CARTHAGE_HEAD_ARGMAX=1
export CARTHAGE_HEAD_NC=2
export CARTHAGE_HEAD_ACTIVE_WARPS=0

# Exact MLP calibration artifact
python3 tools/calibrate_gptq_w4_mlp.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13.cbin \
  research/mlp_g128/cal_wt/meta.json \
  models/gptq/qwen3-0.6b-mlp-w4g128-prod-gptq-all-mse.safetensors \
  --eval wt2=research/mlp_g128/eval_wt2/meta.json \
  --eval source=research/mlp_g128/eval_source/meta.json \
  --group 128 \
  --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27 \
  --projections gate,up,down --mse \
  --report reports/artifacts/mlp_w4g128_prod_gptq_all_mse.json

# Structural inspection
python3 tools/inspect_cbin.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --out reports/artifacts/promoted_gu128all_inspect.json

# Full reference suite and memory safety
make test CUDA_ARCH=sm_75
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/test_gemv_ref
compute-sanitizer --tool memcheck --error-exitcode 99 \
  ./build/carthage-native bench \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin 10 1

# Paired end-to-end benchmark
python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  models/cbin/qwen3-0.6b-gptq-had-v8.cbin \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --runs 11 --prompt 128 --tokens 512 --seed 20261020 \
  --out reports/performance/mlp_g128_promoted_vs_shipped_paired_128_512.json

# Nsys and NCU wrappers
python3 tools/profile_decode.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --tool nsys --mode decodeprof --context 128 --iterations 20 \
  --name mlp_g128/g128_guall_decode
python3 tools/profile_decode.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --tool ncu --mode decodeprof --context 128 --iterations 1 --set detailed \
  --kernel 'regex:.*qgemv2_pair_silu_quant_kernel.*' \
  --name mlp_g128/g128_pair_silu_detailed
```

Raw results are under:

- `reports/artifacts/mlp_w4g128_prod_gptq_all_mse.json`
- `reports/quality/mlp_g128_4k_summary.json`
- `reports/quality/wikitext2/mlp_g128_16k_summary.json`
- `reports/performance/mlp_g128_promoted_vs_shipped_paired_128_512.json`
- `reports/performance/mlp_g128_promoted_vs_shipped_ctx{128,1024,4096}_decodebench.json`
- `reports/debug/mlp_g128/`
- `profiles/mlp_g128/`
