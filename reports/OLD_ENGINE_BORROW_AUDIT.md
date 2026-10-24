# Old-engine borrowing audit

Date: 2026-10-20  
Old tree: `/home/anarchy/Dev/gpu` (read-only)  
Standalone tree: `/home/anarchy/Dev/nvidia`  
GPU: NVIDIA GeForce GTX 1650, TU117, 14 SMs, SM 7.5

## Conclusion

The old engine does not contain a missing dense CUDA fast path that should be
copied into the standalone engine. The standalone dense implementation is a
strict functional superset: every old dense `CARTHAGE_*` execution flag is
present, the hardware profile is identical, and the current qlinear/forward
sources contain the old QGEMM2 prefill path, dense fusions, CUDA graphs, and
attention implementations plus later work.

There is nevertheless a high-value borrowing opportunity in the old **model
recipes and calibrated artifacts**:

1. Qwen2.5-1.5B GPTQ + Hadamard with a W4 head and more W4 body projections.
2. Qwen2.5-3B GPTQ + Hadamard with a W4 head.
3. The old quality suite and fixed evaluation inputs, needed to decide whether
   those recipes can become standalone defaults.

This is a representation/calibration win, not an old-kernel win.

## Identical-binary performance screen

All rows below were executed by the same standalone executable
`build/carthage-native` (SHA-256
`694d2d335085823a3d0af0a4386b4db381d4c17e58718e3c377e30c1e3b64893`), at
context 128 with 128 timed decode tokens, five native repetitions and five
randomized complete process rounds under `tools/measuring_lock.py`.

| Model | Candidate from old tree | Current standalone artifact | Measured uplift | Candidate VRAM |
| --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | **173.665 tok/s** | 137.161 tok/s | **+26.61%** | 1,204 MiB |
| Qwen2.5-3B | **90.011 tok/s** | 84.781 tok/s | **+6.17%** | 2,126 MiB |

The 1.5B old served artifact also measured 137.203 tok/s, confirming that the
large gain belongs to the GPTQ/Hadamard W4-head recipe and is not an old/new
engine-code difference.

Raw reports:

- `reports/performance/old_q15_head4_same_binary_paired.json`
- `reports/performance/old_q3b_head4_same_binary_paired.json`

### Serialized layouts

The 1.5B candidate has 169 W4 and 29 W8 linears, 5.0163 aggregate serialized
linear bpw, and 1,066.8 MiB resident weights. The current 1.5B artifact has 140
W4 and 57 W8 linears, 6.0305 aggregate linear bpw, and 1,111.8 MiB resident
weights. The candidate therefore replaces the current W8 head/down-heavy
layout with a calibrated W4-heavy layout; it is not merely a different kernel
launch policy.

The 3B candidate uses 2,126 MiB peak VRAM versus 1,948 MiB for the current RTN
artifact. It remains comfortably below the 3,400 MiB watchdog limit, but the
178 MiB cost must be retained in the trade-off.

## Nsight Compute evidence

Bounded one-launch NCU captures used CUDA graph node profiling and retained the
exact command, environment, tool version, report, CSV export, and sidecar
metadata.

| Model | Head | Duration | DRAM throughput | Memory bandwidth | Occupancy |
| --- | --- | ---: | ---: | ---: | ---: |
| 1.5B candidate | W4 fused head/argmax | **724.19 us** | 95.32% | 182.29 GB/s | 99.10% |
| 1.5B current | W8 head | 1.30 ms | 96.69% | 185.12 GB/s | 96.78% |
| 3B candidate | W4 fused head/argmax | **961.47 us** | 95.41% | not in basic set | 99.08% |
| 3B current | W8 head | 1.73 ms | 96.97% | 185.70 GB/s | 98.18% |

Both formats saturate DRAM. The W4 win is due to fewer streamed bytes; there is
no evidence that the current W8 kernel is malfunctioning.

New captures:

- `profiles/old_engine_borrow/qwen15_w4head.ncu-rep`
- `profiles/old_engine_borrow/qwen15_w4head.details.csv`
- `profiles/old_engine_borrow/qwen15_w4head.metadata.json`
- `profiles/old_engine_borrow/qwen3b_w4head.ncu-rep`
- `profiles/old_engine_borrow/qwen3b_w4head.details.csv`
- `profiles/old_engine_borrow/qwen3b_w4head.metadata.json`

Current W8 comparison captures are under `profiles/release_audit/`.

## Fusion attribution

The Qwen3 winning fusion bundle must not be enabled blindly on Qwen2.5-1.5B.

| Candidate configuration | Median throughput | Effect vs base |
| --- | ---: | ---: |
| Base | 173.755 tok/s | reference |
| Fused W4 head/argmax only | 173.807 tok/s | +0.03% (noise) |
| Qwen3-oriented body fusion bundle | 171.535 tok/s | **-1.28%** |
| All tested fusions | 172.032 tok/s | **-1.05%** |

Keep the candidate's base body path. The negative result is preserved in:

- `reports/performance/old_q15_head4_new_fusions_paired.json`
- `reports/performance/old_q15_head4_fusion_attribution.json`

## Quality status

Performance eligibility and quality eligibility are separate.

- **Qwen2.5-3B:** the old set-B record reports `lm_nll = 2.3453`, task accuracy
  67.8, and an admissible delta versus its GPTQ/Hadamard W8-head reference
  (`+0.0024` NLL and `+0.44` task points). This is the strongest immediate
  promotion candidate, subject to reproducing those gates in this repository.
- **Qwen2.5-1.5B:** the old set-B record reports `lm_nll = 2.4701` and task
  accuracy 64.2. Old certification evidence is conflicting: the initial table
  rejected it against the served reference at `+0.0598` NLL, while a later
  retest reported `+0.0140 [-0.018,+0.044]` NLL and marked it admissible. It is
  therefore a **performance GO / quality UNRESOLVED**, not a new default.

The current standalone repository does not contain the old `tools/quality.py`
or its fixed `benchmarks/data/wt2_test_ids_qwen.txt`. Importing and adapting
that reproducible quality harness is the next prerequisite; copying the opaque
artifact alone would not satisfy the standalone requirement.

## What not to copy

- No old dense `carthage_qlinear.cu`, forward, attention, prefill, CUDA-graph,
  or hardware-profile implementation is missing from the standalone engine.
- Old speculative/BPTS runtimes solve different problems. BPTS is valuable for
  adding 7B-under-4GB support, but does not improve current dense R=1 kernels.
- Prompt/draft speculation can remain an optional code/structured-text mode;
  it is not a general 500 tok/s solution because the standalone n-gram screen
  already measured insufficient acceptance on the tested mixed workload.

## Recommended sequence

1. Port the old fixed quality harness/data into the standalone repository.
2. Recreate the 1.5B and 3B GPTQ/Hadamard W4-head recipes with the standalone
   converter, recording calibration provenance rather than depending on an
   external opaque file.
3. Rerun WikiText-2, second-domain perplexity and task gates. Promote 3B first
   if reproduced; promote 1.5B only if its conflicting quality record resolves.
4. Keep per-model tuning: base body execution for Qwen2.5, current fused path
   for the accepted Qwen3 configuration.

## Commands

```bash
python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  /models/gpu/cbin/qwen2.5-1.5b-gptq-had-v8-head4.cbin \
  /models/gpu/cbin/qwen2.5-1.5b-served.cbin \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  --runs 5 --prompt 128 --tokens 128 --mode decodebench --inner-reps 5 \
  --seed 20261020 --out reports/performance/old_q15_head4_same_binary_paired.json

python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  /models/gpu/cbin/qwen2.5-3b-gptq-had-v8-head4.cbin \
  models/cbin/qwen2.5-3b-w4g64-head8-rtn.cbin \
  --runs 5 --prompt 128 --tokens 128 --mode decodebench --inner-reps 5 \
  --seed 20261023 --out reports/performance/old_q3b_head4_same_binary_paired.json
```
