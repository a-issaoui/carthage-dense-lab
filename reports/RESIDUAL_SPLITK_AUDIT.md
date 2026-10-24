# Residual-path detailed NCU and exact split-K screen

Date: 2026-10-24  
GPU: NVIDIA GeForce GTX 1650 GDDR6, TU117, SM 7.5, 14 SMs  
Model: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

## Decision

Detailed NCU confirms that the fused residual O/down path has both substantial
SM tail imbalance and memory-dependency stalls. The first exact inter-CTA
split-K candidate fixes most of the imbalance but **fails the locked 80% DRAM
promotion gate** and is slower once its required exact epilogue is included.
It is therefore a negative research result and was not admitted to paired
end-to-end timing. The production default remains unchanged.

## Baseline detailed counters

All captures used the accepted production fusion environment. Launch 0 is the
first O projection; launch 1 is the following MLP down projection.

| Kernel | Grid / block | NCU DRAM | Duration | Long scoreboard | Barrier | max/avg active SM cycles |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First residual O | 32 / 256 | 58.37% | 13.82 us | 66.07% | 5.55% | 1.274x |
| First residual down | 32 / 256 | 68.49% | 18.02 us | 68.86% | 4.76% | 1.221x |
| First fused gate/up | 96 / 256 | 74.22% | 28.06 us | 57.31% | 7.73% | 1.053x |

NCU reports 0.57 waves/SM for the 32-CTA residual launch. That metric is
normalized by the four resident 256-thread CTAs possible per SM; it is not the
naive `32/14` wave count. The direct per-SM active-cycle counters nevertheless
show a real 22--27% maximum-versus-average imbalance for residual, versus only
5.3% for gate/up. Long-scoreboard stalls are simultaneously dominant, so this
is not a tail-only problem.

RB1/RB2 were audited in `kernels/carthage_qlinear.cu`: both remap output columns
from 32 to 28 CTAs while retaining the same eight in-CTA K slices. Neither is an
inter-CTA K split, so the experiment below was genuinely new.

## SK1 exact split-K design

`CARTHAGE_RES_SPLITK=1` is an opt-in research switch. The first kernel launches
64 CTAs: two four-warp K partitions for each original 32-column tile. It writes
the eight original FP32 slice accumulators to 32 KiB of scratch. A second
256-thread kernel adds those values in the original `t=0..7` order, applies the
bias, and executes the existing residual/RMSNorm/A8 epilogue. The production
default and serialized model are unchanged.

Correctness and safety:

- defined-order reference: **0/180 differing cases**;
- eager and CUDA-graph repeats included;
- Compute Sanitizer memcheck: 0 errors;
- initcheck: 0 errors;
- synccheck: 0 errors;
- racecheck: 0 errors and 0 warnings.
- current complete standalone Python suite: **255 passed, 23 skipped**
  (`reports/tests/final_residual_ilp_pytest.xml`). The earlier 245-test record
  was the historical SK1 checkpoint, not the final repository state.
- complete native and selected-Python `make test CUDA_ARCH=sm_75`: **PASS**;
  this includes 0/608 defined-order GEMV differences, 0/180 SK1 residual
  differences, 0/1,352 W5/W6 high-bit differences, and all fused reference
  suites.

## Performance gate

| SK1 component | Invocations/token | NCU duration | NCU DRAM | Registers | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| Weight-streaming split kernel | 56 | 13.21 us average | **76.28%** | 56 | **FAIL <80%** |
| Rotated exact epilogue | 55 | 4.75 us average | 5.83% | 60 | overhead |
| Plain exact epilogue | 1 | 4.58 us | 6.53% | 58 | overhead |

For the first O launch, split-K reduces max/avg active SM cycles from 1.274x to
1.055x, proving that it fixes the tail imbalance. But long-scoreboard stalls
increase from 66.07% to 76.08% because each CTA now exposes only four useful
warps. The first split weight kernel reaches 72.32% DRAM and 11.10 us; the exact
epilogue then costs roughly 4.7 us. Across all layers, NCU reports about 18.0 us
combined versus about 16.0 us for the production fused family under replay.

### PC-sampled stall location

A separate `SourceCounters` capture resolves whether the new partial-buffer
traffic caused the 76.08% aggregate long-scoreboard result:

| Component | Total PC samples | Long-scoreboard samples | LG-throttle samples |
| --- | ---: | ---: | ---: |
| SK1 GEMV load/unpack loop | 150 | **117** | 2 |
| SK1 final partial store | 0 | **0** | 0 |
| Separate partial readback region | 3 | 1 | 1 |
| Remaining norm/quant epilogue | 2 | 0 | 0 |

All 117 long-scoreboard samples in the weight-streaming kernel occur in its
load/unpack/DP4A loop; none occur at `partial[t*N+col] = acc`. The readback
kernel has too few samples to support a percentage comparison, but it records
only one long-scoreboard sample. Its material problem is its measured 4.75 us
launch, not a pathological partial-buffer store pattern. Store-layout polishing
therefore cannot rescue SK1; the four-warp loss of latency hiding is confirmed.

Machine records:

- `reports/performance/final06b_residual_splitk_main_pc_attribution.json`;
- `reports/performance/final06b_residual_splitk_epilogue_pc_attribution.json`.

The machine-readable gate is
`reports/performance/inference_only_residual_splitk_final_ncu_gate.json`; it
exits nonzero with measured DRAM 76.28% against the locked 80% threshold. Per the
preregistered order, no paired throughput claim was made.

## Raw evidence

- `profiles/inference_only/final06b_residual_first_full_ctx128.*`
- `profiles/inference_only/final06b_residual_second_full_ctx128.*`
- `profiles/inference_only/final06b_gateup_first_full_ctx128.*`
- `profiles/inference_only/final06b_residual_first_stalls_ctx128.*`
- `profiles/inference_only/final06b_residual_second_stalls_ctx128.*`
- `profiles/inference_only/final06b_gateup_first_stalls_ctx128.*`
- `profiles/inference_only/final06b_residual_splitk_basic_ctx128.*`
- `profiles/inference_only/final06b_residual_splitk_final_basic_ctx128.*`
- `profiles/inference_only/final06b_residual_splitk_first_stalls_ctx128.*`
- `profiles/inference_only/final06b_residual_splitk_first_source_ctx128.*`
- `profiles/inference_only/final06b_residual_splitk_epilogue_source_ctx128.*`
- `reports/debug/sk1_memcheck.log`
- `reports/debug/sk1_initcheck.log`
- `reports/debug/sk1_synccheck.log`
- `reports/debug/sk1_racecheck.log`
- `tools/check_ncu_kernel_gate.py`

## Implication

Residual remains the dominant opportunity, but a two-kernel exact K split is
closed. Any next candidate must retain at least eight useful warps of memory
latency hiding while improving CTA balance, or eliminate the separate exact
epilogue. It must still clear 80% NCU DRAM before paired testing and at least 1%
paired end-to-end improvement before promotion.
