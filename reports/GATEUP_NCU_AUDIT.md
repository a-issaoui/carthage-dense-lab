# Gate/up source-level NCU audit and GP1 preload screen

Date: 2026-10-24  
GPU: NVIDIA GeForce GTX 1650 GDDR6, TU117, SM 7.5, 14 SMs  
Model: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

## Decision

Gate/up is limited primarily by the GEMV weight-load dependency chain, not its
fused SiLU/quant epilogue. GP1, an exact packed-W4 preload experiment, reduces
PC-sampled long-scoreboard events but transfers pressure to LG throttle and
barriers. It does not improve latency or DRAM utilization and fails the locked
80% NCU promotion gate. No paired timing was run.

## Baseline source attribution

The representative production gate/up launch records 373 PC samples:

| Region | All samples | Long scoreboard | LG throttle | Barrier |
| --- | ---: | ---: | ---: | ---: |
| GEMV body | 332 (89.0%) | **184/187 (98.4%)** | **60/60** | 15/27 |
| Ticket + SiLU/quant epilogue | 41 (11.0%) | 3/187 | 0/60 | 12/27 |

The dominant PCs are the packed-weight load consumers at `w4_unpack`, scale
loads, and DP4A. This rules out epilogue removal as the main route to the
previously estimated gate/up saving.

## GP1 experiment

`CARTHAGE_PAIR_PREFETCH=1` selects a distinct
`qgemv2_pair_silu_quant_prefetch_kernel` for one-row W4 NC2 launches. It loads a
chunk's 16 packed words before unpack/DP4A, while preserving every integer and
FP32 operation and the existing fused epilogue.

Correctness and safety:

- defined-order reference: **0/360 differing cases**;
- symmetric, explicit-offset, and bias variants;
- group 64 and 128, repeated launches, and CUDA-graph replay;
- Compute Sanitizer memcheck/initcheck/synccheck: 0 errors;
- racecheck: 0 errors and 0 warnings.

Same-final-binary NCU comparison, 28 launches each:

| Kernel | Duration | DRAM | SM | Registers | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Production NC2 | 27.56 us | **74.48%** | 19.81% | 64 | 84.50% |
| GP1 preload | 27.54 us | **74.18%** | 19.79% | 64 | 83.59% |

GP1 source counters move in the expected but insufficient direction:

| Counter | Production | GP1 |
| --- | ---: | ---: |
| Long-scoreboard samples | 187 | **153** |
| LG-throttle samples | 60 | **77** |
| Barrier samples | 27 | **51** |

The compiler preserved 64 registers/thread. Greater load-to-use distance lowers
long-scoreboard sampling, but the extra live load stream raises issue throttle
and does not move wall latency. The machine gate records **74.18% < 80%** in
`reports/performance/final06b_gateup_gp1_ncu_gate.json`.

The prior NC1 geometry experiment remains the best measured gate/up candidate:
it gained 1.92% at the kernel and only 0.513% paired end to end, below the 1%
promotion gate. GP1 does not improve that conclusion.

## Evidence

- `profiles/inference_only/final06b_gateup_first_source_ctx128.*`
- `profiles/inference_only/final06b_gateup_gp1_baseline_basic_ctx128.*`
- `profiles/inference_only/final06b_gateup_gp1_candidate_basic_ctx128.*`
- `profiles/inference_only/final06b_gateup_gp1_candidate_source_ctx128.*`
- `reports/performance/final06b_gateup_pc_attribution.json`
- `reports/performance/final06b_gateup_gp1_pc_attribution.json`
- `reports/debug/gp1_memcheck.log`
- `reports/debug/gp1_initcheck.log`
- `reports/debug/gp1_synccheck.log`
- `reports/debug/gp1_racecheck.log`

## Reproduction contract

The final binary and model hashes used by the screen are:

```text
carthage-native  44a1e42d31fa724ff656c642e151f5179b2c3092183135d676ad5999488b6792
test_u06d_ref    0b587bdcca4a9b4efbc38bf8f7ffe33ee2a687fc9efa9cab198e741bd201bf50
model            cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34
```

Toolchain: CUDA 13.2 compiler, driver 610.57.04, Nsight Compute 2026.1,
Nsight Systems 2025.6.3, Python 3.12.13. Device discovery reports a GTX 1650,
compute capability 7.5, 4,096 MiB; the engine's device probe reports 14 SMs.

The candidate is disabled by default. Exactness can be reproduced with:

```bash
CARTHAGE_TEST_PAIR_ONLY=1 ./build/test_u06d_ref
CARTHAGE_PAIR_PREFETCH=1 ./build/test_u06d_ref
```

The same-binary NCU comparison used the production fusion environment plus the
following two captures. The wrapper metadata beside each report contains the
fully expanded NCU command.

```bash
export CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_D_RESFUSE=1
export CARTHAGE_HEAD_ARGMAX=1 CARTHAGE_HEAD_NC=2 CARTHAGE_HEAD_ACTIVE_WARPS=0

python3 tools/profile_decode.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --tool ncu --name inference_only/final06b_gateup_gp1_baseline_basic_ctx128 \
  --mode vprof --rows 1 --context 128 --iterations 1 \
  --kernel 'regex:qgemv2_pair_silu_quant_kernel.*' --launch-count 28 --set basic

CARTHAGE_PAIR_PREFETCH=1 python3 tools/profile_decode.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --tool ncu --name inference_only/final06b_gateup_gp1_candidate_basic_ctx128 \
  --mode vprof --rows 1 --context 128 --iterations 1 \
  --kernel 'regex:qgemv2_pair_silu_quant_prefetch_kernel.*' \
  --launch-count 28 --set basic
```

The current full regression checkpoint is **255 passed, 23 skipped** in
`reports/tests/final_residual_ilp_pytest.xml`; `make test CUDA_ARCH=sm_75` also
passes all native reference executables. The earlier 245-test record was the
historical gate/up checkpoint, not the final repository state.

## Implication

The straightforward gate/up levers are now measured: NC1 is a sub-gate +0.513%
end-to-end win, while explicit packed-weight preload is neutral. Further
gate/up work must change the number of independent memory operations or the
short-kernel scheduling model; merely rescheduling the same scalar coalesced
loads is closed.
