# Time-weighted dense-qGEMV NCU audit

Date: 2026-10-24  
GPU: NVIDIA GeForce GTX 1650 GDDR6, TU117, SM 7.5, 14 SMs  
Model: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

## Decision

**400 tok/s is mathematically open but residual-gated.** The earlier 376.5
tok/s calculation is only the zero-gap ceiling with current kernel durations.
A matched NCU/Nsys capture shows material transformer-body bandwidth headroom,
but the subsequent exact residual screen and dependency audit close the first
two mechanisms proposed to recover the required residual time.

This is not a 400 tok/s performance claim. The accepted measured result remains
359.6 tok/s. The new result identifies a credible, quality-neutral kernel target
that would still have to be implemented and measured. The exact split-K screen
failed (`reports/RESIDUAL_SPLITK_AUDIT.md`), and consumer overlap cannot begin
before the global RMSNorm/A8 boundary under the current numerical contract
(`reports/PREREG_RESIDUAL_OVERLAP.md`).

## Capture contract

Both profiles used the current executable and accepted artifact at context 128
with the exact production fusion flags:

```text
CARTHAGE_PAIR_SILUFUSE=1
CARTHAGE_O_RESFUSE=1
CARTHAGE_D_RESFUSE=1
CARTHAGE_HEAD_ARGMAX=1
CARTHAGE_HEAD_NC=2
CARTHAGE_HEAD_ACTIVE_WARPS=0
```

NCU profiled one CUDA-graph decode pass, filtered to `qgemv*`, using kernel
replay and the basic SpeedOfLight set. Nsys profiled 20 graph passes. NCU replay
perturbs duration, so NCU supplies utilization while Nsys supplies production
time weights. The corrected Nsys wrapper uses `--capture-range-end=stop`, keeps
the target log, and records the exact profiled-session wall time printed by
`vprof`. The analyzer rejects missing roles and verifies that Nsys instance
counts equal NCU invocations times 20.

An initial NCU capture without the production environment was explicitly
discarded after its metadata showed unfused pair/head/residual symbols. It is
retained under `profiles/inference_only/final06b_qgemv_basic_ctx128*` as a
debug record, not used in any conclusion.

## Measured result

| Dense role | Launches/token | Nsys time/token | NCU DRAM | NCU SM | Occupancy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fused residual O/down + norm/quant, rotated | 55 | 802.67 us | **62.06%** | 14.91% | 55.56% |
| Fused gate/up + SiLU + quant | 28 | 725.52 us | **74.78%** | 19.90% | 84.37% |
| W4-V fused QKV | 13 | 221.87 us | **81.43%** | 23.18% | 87.60% |
| W8-V fused QKV | 15 | 305.88 us | **80.63%** | 21.44% | 84.78% |
| Plain final residual path | 1 | 16.12 us | **68.52%** | 16.07% | 55.98% |
| W4-g256 head + argmax | 1 | 447.50 us | **94.21%** | 26.03% | 98.68% |

Same-session Nsys dense-qGEMV sum: **2,519.57 us/token**.  
Same-session body-dense sum excluding head: **2,072.06 us/token**.  
Same-session all-GPU-kernel sum: **2,919.91 us/token**.  
Same-session target wall time: **3.0460 ms/token**.

The kernel sum is now below the wall time. The earlier 2.781 ms production
baseline came from an unprofiled paired session and is not mixed with these raw
microseconds. Nsys slows this run, so projections first compute a relative
saving against 3.0460 ms and then apply that fraction to the independently
measured 2.781 ms production reference.

Duration-weighted NCU DRAM utilization:

- all dense qGEMVs: **75.43%**;
- transformer-body dense qGEMVs, excluding head: **71.38%**.

This directly rejects the hypothesis that the time-weighted body is already at
93--95% DRAM. The head is at the bus; the body is not.

## What 400 requires

The internally consistent diagnostic model holds bytes and work fixed, scales
each below-target category inversely with its NCU DRAM percentage, and computes
the saved fraction of the 3.0460 ms profiled wall. That fraction is then applied
to the accepted 2.781 ms production reference. Categories already above the
target are not slowed.

| Common DRAM target | Profiled-session saving | Production-normalized estimate |
| ---: | ---: | ---: |
| 83% | 9.524% | **397.43 tok/s** |
| 85% | 10.900% | **403.57 tok/s** |
| 90% | 14.074% | 418.48 tok/s |
| 95% | 17.036% | 433.42 tok/s |

The production-normalized common target required for exactly 400 tok/s is
**83.83%**. At that target, normalized savings decompose as follows:

| Family | Estimated saving | Share of required 281 us |
| --- | ---: | ---: |
| Residual O/down, including plain final path | **193.01 us** | **68.7%** |
| Gate/up | 71.52 us | 25.5% |
| QKV | 16.47 us | 5.9% |
| Head | 0 | 0% |

These rows are **estimated**, not measured. They assume fixed traffic and
perfect inverse scaling and therefore overstate what arbitrary code changes will
achieve. In particular, the fused residual path combines a short 32-CTA GEMV
with synchronization, residual, norm, and quantization work; its 62% cannot be
raised to 95% by deleting gaps. Prior RB1/RB2 redistribution attempts regressed.

The useful conclusion is narrower: moving the below-target body families to
approximately 84% is arithmetically sufficient for 400. That is close to the
already measured QKV level and therefore credible enough for a bounded kernel
program. It is not guaranteed.

## Residual-frozen ceiling after SK1

SK1 fixed residual SM imbalance but failed the 80% promotion gate and increased
combined latency. Holding both residual roles and the already-saturated head at
their measured times changes the program materially. The table below uses the
same 3.0460 ms profiled session and applies its relative saving to the accepted
2.781 ms production reference; it does not mix raw microseconds across runs.

| Target for gate/up and QKV only | Profiled-session saving | Production-normalized estimate |
| ---: | ---: | ---: |
| 83% | 84.78 us | 369.88 tok/s |
| 85% | 112.28 us | 373.34 tok/s |
| 90% | 175.67 us | 381.59 tok/s |
| 95% | **232.38 us** | **389.28 tok/s** |
| 100% | 283.43 us | 396.47 tok/s |

Thus, even an impossible 100% DRAM target for every non-residual body family
does not reach 400 while residual and head are frozen. The earlier approximate
391 tok/s figure becomes **389.3 tok/s** under the corrected same-session
normalization. The machine-readable calculation is
`reports/performance/inference_only_dense_weighted_ncu_residual_frozen.json`.
The 400 tok/s objective is now **residual-gated**, not merely body-kernel-gated.

## Ranked kernel work

1. **Fused residual O/down path** — 818.8 us/token including the plain final
   path, 62%--69% DRAM, about 28% of profiled GPU kernel time. This is the first
   kernel to inspect in detailed NCU. Detailed NCU and the failed exact SK1
   split are recorded in `reports/RESIDUAL_SPLITK_AUDIT.md`. The proposed
   residual/consumer megakernel is rejected at the dependency gate in
   `reports/PREREG_RESIDUAL_OVERLAP.md`; a successor must preserve the global
   normalization boundary rather than assume tilewise consumer availability.
2. **Fused gate/up path** — 725.5 us/token, 74.8% DRAM. NC=1 already gained
   only 0.513% end to end, so the next experiment must change memory-level
   scheduling rather than repeat the same grid-width test. The subsequent GP1
   packed-weight preload was exact but measured 74.18% DRAM and failed its 80%
   gate; see `reports/GATEUP_NCU_AUDIT.md`.
3. **QKV** — 527.8 us/token, roughly 81% DRAM. It needs only a small improvement
   to reach the 84% diagnostic target; avoid harming TRI2 fusion.
4. **Head** — 447.5 us/token, 94.2% DRAM. Do not spend a kernel cycle here.

No numerical quality trade is involved in this path. Every candidate still
requires defined-order reference equality, Compute Sanitizer, NCU, and paired
thermally interleaved end-to-end timing.

## Final residual closure

The subsequently preregistered RI2 and RP3 candidates are documented in
`reports/RESIDUAL_ILP_FINAL_AUDIT.md`. RI2's two regular output streams reduce
the grid to 16 CTAs, halve measured occupancy and regress the rotated kernel by
13.4%. RP3 corrects the proposed geometry to 11 CTAs x 96 columns, raises
occupancy to 74.4%, but remains at 61.27% DRAM and regresses invocation-weighted
latency by 1.40%. Both fail the 80% NCU promotion gate. Together with SK1,
RB1/RB2, GP1, and the dependency rejection of residual-to-consumer overlap,
these results close the bounded residual kernel program. The 359.6 tok/s
production default is unchanged.

## Raw evidence

- `profiles/inference_only/final06b_qgemv_production_basic_ctx128.ncu-rep`
- `profiles/inference_only/final06b_qgemv_production_basic_ctx128.details.csv`
- `profiles/inference_only/final06b_qgemv_production_basic_ctx128.metadata.json`
- `profiles/inference_only/final06b_production_nsys_ctx128.nsys-rep`
- `profiles/inference_only/final06b_production_nsys_ctx128.kernels.csv`
- `profiles/inference_only/final06b_production_nsys_ctx128.metadata.json`
- `profiles/inference_only/final06b_production_nsys_wall_ctx128.log`
- `profiles/inference_only/final06b_production_nsys_wall_ctx128.nsys-rep`
- `profiles/inference_only/final06b_production_nsys_wall_ctx128.kernels.csv`
- `reports/performance/inference_only_dense_weighted_ncu_same_session.json`
- `tools/analyze_dense_ncu.py`

## Reproduction

```bash
export CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_D_RESFUSE=1
export CARTHAGE_HEAD_ARGMAX=1 CARTHAGE_HEAD_NC=2 CARTHAGE_HEAD_ACTIVE_WARPS=0

python3 tools/measuring_lock.py run -- python3 tools/profile_decode.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --tool ncu --name inference_only/final06b_qgemv_production_basic_ctx128 \
  --mode vprof --rows 1 --context 128 --iterations 1 \
  --kernel 'regex:qgemv.*' --launch-count 256 --set basic

python3 tools/measuring_lock.py run -- python3 tools/profile_decode.py \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin \
  --tool nsys --name inference_only/final06b_production_nsys_wall_ctx128 \
  --mode vprof --rows 1 --context 128 --iterations 20

python3 tools/analyze_dense_ncu.py \
  --ncu profiles/inference_only/final06b_qgemv_production_basic_ctx128.details.csv \
  --nsys profiles/inference_only/final06b_production_nsys_wall_ctx128.kernels.csv \
  --iterations 20 \
  --wall-log profiles/inference_only/final06b_production_nsys_wall_ctx128.log \
  --reference-ms 2.781 --targets 83,85,90,95 --goal 400 \
  --out reports/performance/inference_only_dense_weighted_ncu_same_session.json
```
