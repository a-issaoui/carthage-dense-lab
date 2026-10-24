# Final residual ILP and persistent-shape audit

Date: 2026-10-24  
GPU: NVIDIA GeForce GTX 1650 GDDR6, TU117, SM 7.5, 14 SMs  
Model: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`

## Decision

Both remaining residual hypotheses are **closed at the preregistered NCU gate**.
They are defined-order exact and memory/synchronization-sanitizer clean, but
neither reaches 80% DRAM or beats the production fused kernel. No paired
end-to-end benchmark was run because the promotion gate failed. The production
default remains unchanged at the validated 359.6 tok/s.

The result closes two genuinely different mechanisms:

- RI2 gives every thread two independent, regular packed-weight streams but
  reduces the grid from 32 to 16 CTAs.
- RP3 uses three eight-warp K-slice groups in a 24-warp CTA, but the realizable
  96-column geometry launches 11 CTAs and leaves three of 14 SMs idle.

## Corrected geometry

The proposed `14 CTAs x 96 columns` description was arithmetically invalid for
1024 outputs. `ceil(1024/96) = 11`, not 14. Eleven CTAs cover 1056 column slots
(3.125% beyond N) and occupy 11 SMs. Fourteen 96-column CTAs would launch 1344
slots, 320 of them inactive. The correction and locked gates were recorded in
`reports/PREREGISTER_RESIDUAL_ILP.md` before the final measurements.

## Local bandwidth ceiling

A standalone 256 MiB `uint4` copy, using 56 CTAs and 256 threads, measured:

| Measurement | Result |
| --- | ---: |
| CUDA-event median (100 runs) | 3.102944 ms |
| Aggregate read + write bandwidth | **173.020 GB/s** |
| Clock-derived bus rate | 192.032 GB/s |
| Fraction of nominal | **90.10%** |
| NCU replay bandwidth | 171.67 GB/s |
| NCU DRAM throughput | 89.67% |

The vectorized benchmark has zero spills and uses 12 registers in the ordinary
build (NCU reports 16). It is a read+write copy rather than the read-dominated
GEMV pattern; the existing head measurement of about 185 GB/s remains the more
relevant upper reference for read-dominated model weights. The local results
disprove using an unrelated 159 GB/s web measurement as this device's ceiling.

`nvidia-smi` reports 4096 MiB physical memory. CUDA exposes 3723 MiB usable to
the process; these are different quantities, not contradictory device probes.

## RI2: two independent output streams

RI2 selects `qgemv2_body<4,1,2>` through `CARTHAGE_RES_ILP=2`:

- 16 CTAs, 8 warps/CTA, 64 columns/CTA;
- 63 registers (plain) / 64 registers (rotated);
- zero stack, spill loads, or spill stores;
- the same in-launch residual/RMSNorm/A8 epilogue and last-arriver ticket.

Correctness and safety:

- 0/180 defined-order residual cases differ, including repeats and graph replay;
- Compute Sanitizer memcheck: 0 errors;
- initcheck: 0 errors;
- synccheck: 0 errors.

Same-final-binary NCU result:

| Family | Grid | Duration | DRAM | Occupancy | Registers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline plain (1 invocation) | 32 x 256 | 18.21 us | 66.40% | 55.43% | 58 |
| RI2 plain | 16 x 256 | 20.93 us | 56.93% | 27.84% | 63 |
| Baseline rotated (55 invocations) | 32 x 256 | 16.01 us | 61.95% | 55.44% | 58 |
| RI2 rotated | 16 x 256 | 18.15 us | 54.25% | 28.63% | 64 |

Invocation-weighted latency regresses from 16.05 to 18.20 us (**+13.4%**).
The second independent stream does not recover the latency hiding lost when the
grid is halved. RI2 therefore fails both the 80% DRAM and lower-latency gates.

## RP3: 96 columns, 24 warps

RP3 is selected with `CARTHAGE_RES_ILP=3`:

- 11 CTAs, 24 warps/CTA, 96 columns/CTA;
- three independent eight-warp groups, one per 32-column tile;
- 54 registers/thread, 5156 bytes shared memory;
- zero stack, spill loads, or spill stores;
- only the first eight warps execute the fused global epilogue after every
  warp participates in the required block-wide barriers.

Correctness and safety match RI2: 0/180 differences, and zero memcheck,
initcheck, or synccheck errors.

Same-final-binary NCU result:

| Family | Grid | Duration | DRAM | Occupancy | Registers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline plain (1 invocation) | 32 x 256 | 18.50 us | 67.23% | 55.74% | 58 |
| RP3 plain | 11 x 768 | 18.43 us | 66.35% | 72.22% | 54 |
| Baseline rotated (55 invocations) | 32 x 256 | 15.99 us | 61.80% | 55.44% | 58 |
| RP3 rotated | 11 x 768 | 16.22 us | 61.27% | 74.44% | 54 |

Invocation-weighted latency regresses from 16.03 to 16.26 us (**+1.40%**).
The extra active warps raise achieved occupancy, but do not raise DRAM
utilization; the three idle SMs and the same weight load-to-use chain consume
the benefit.

A full-section capture of the second RP3 invocation reports 18.18 us, 67.25%
DRAM, 72.55% occupancy, and 0.79 waves/SM. PC sampling records 123
long-scoreboard samples out of 201 total. The dominant PCs are the metadata and
packed-weight load/unpack/DP4A loop (`kernels/carthage_qlinear.cu` lines
1141--1159 in this build), not the final stores. This agrees with the SK1 and
GP1 localization: the durable bottleneck is the dependent GEMV load/unpack
chain.

## Racecheck qualification

Racecheck reports hazards for both candidates at the inherited inter-CTA
last-arriving-block protocol. The production fused residual kernel has the same
documented limitation: CUDA racecheck does not model the combination of
`__threadfence`, atomic ticket election, and coherent `__ldcg` consumer loads
as a grid barrier. The warnings are retained verbatim and are not called a
clean result. Defined-order graph replay and memcheck/initcheck/synccheck all
pass, but RP3 and RI2 are rejected on performance regardless.

## Evidence and commands

- bandwidth: `reports/performance/tu117_dram_copy_256mib.txt`
- bandwidth NCU: `reports/performance/tu117_dram_copy_ncu.csv`
- RI2 logs: `reports/debug/ri2/`
- RP3 logs: `reports/debug/rp3/`
- RI2 NCU: `profiles/inference_only/final06b_ri2_{baseline,candidate}_basic_ctx128.*`
- RP3 NCU: `profiles/inference_only/final06b_rp3_{baseline,candidate}_basic_ctx128.*`
- RP3 full capture: `profiles/inference_only/final06b_rp3_second_full_ctx128.*`
- RP3 PC attribution: `reports/performance/rp3/source_attribution.json`

```bash
make build/bench_dram_bw CUDA_ARCH=sm_75
python3 tools/measuring_lock.py run -- ./build/bench_dram_bw 256 100

make build/test_u06d_ref CUDA_ARCH=sm_75
env CARTHAGE_TEST_ILP_ONLY=1 ./build/test_u06d_ref
env CARTHAGE_TEST_RP3_ONLY=1 ./build/test_u06d_ref
```

The NCU wrapper commands and complete environment are preserved in each
profile's `.metadata.json` sidecar.

Final repository validation:

- `make test CUDA_ARCH=sm_75`: PASS; the residual reference appears four times
  (production/RB2, SK1, RI2, RP3), each with 0/180 differing cases;
- full Python suite: **255 passed, 23 skipped** in
  `reports/tests/final_residual_ilp_pytest.xml`;
- native log: `reports/tests/final_residual_ilp_make_test.log`;
- executable SHA-256:
  `04b96933825dc4a724716fa9ad8cb2faedce8d8ac88c713f34d095389ff69239`.

A final 100-step, context-128 production-default sanity run from that executable
measured 2.7312 ms/token (366.14 tok/s) in its current thermal state. This
single run confirms that neither opt-in switch perturbs the default path; it is
not substituted for the accepted 11-run thermally interleaved 359.6 tok/s
result. Raw output is
`reports/performance/final_residual_ilp_default_sanity.txt`.

## Consequence

All bounded post-hoc byte hypotheses and all residual kernel hypotheses tested
in this program are now negative. The verified state under the no-training,
generic-dense-model constraint remains:

- **359.6 tok/s measured and quality-gated**;
- **389.3 tok/s modeled** if every non-residual body family reaches 95% DRAM;
- **396.5 tok/s modeled** even at impossible 100% DRAM for those families;
- 400 tok/s has no surviving measured or preregistered implementation path;
- 500 tok/s requires fewer bytes per accepted token or more accepted tokens per
  weight traversal, neither of which passed the bounded inference-only screens.

The research kernels remain opt-in evidence. They are not production defaults.
