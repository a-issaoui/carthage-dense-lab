# Standalone release audit and Qwen2.5 1.5B/3B results

Date: 2026-10-20  
Target: NVIDIA GeForce GTX 1650 (TU117, SM 7.5)  
Release executable SHA-256: `694d2d335085823a3d0af0a4386b4db381d4c17e58718e3c377e30c1e3b64893`

## Outcome

The standalone W4/W5/W6/W8 engine, loader, model converter boundary, debug path,
benchmark harness, and the dense forward path used by Qwen2.5 1.5B and 3B were
audited and tested. The audit found and fixed real issues in standalone
packaging, model-shape validation, diagnostic I/O/error handling, thermal A/B
ordering, and cross-block visibility. It did not find a CUDA arithmetic mismatch
in the exercised release paths.

No finite test campaign can prove that a nontrivial CUDA engine is “perfect.”
The strongest defensible conclusion is that the exercised paths are
deterministic, stage-complete, reference-equivalent under their documented
floating-point association contract, and clean under `memcheck`, `initcheck`,
and `synccheck`. One `racecheck` caveat is retained explicitly below.

### Measured batch-one decode throughput

All numbers below are **measured**, not projected. They use CUDA graphs,
teacher-forced single-stream decode, 128 timed tokens, five native repetitions
per process, and five complete randomized/interleaved process rounds under the
machine measuring lock. `tok/s` is the median of the five process results.

| Model artifact | Context | Median tok/s | Median latency | Process range | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B W4/W8 | 128 | **137.07** | 7.296 ms/token | 137.02–137.34 | 1,248 MiB |
| Qwen2.5-1.5B W4/W8 | 1,024 | **128.96** | 7.755 ms/token | 128.90–129.02 | 1,278 MiB |
| Qwen2.5-3B W4/W8 RTN | 128 | **84.71** | 11.804 ms/token | 84.66–84.79 | 1,948 MiB |
| Qwen2.5-3B W4/W8 RTN | 1,024 | **78.94** | 12.668 ms/token | 78.90–78.98 | 1,986 MiB |

Raw reports:

- `reports/models/qwen15_qwen3b_final_ctx128.json`
- `reports/models/qwen15_qwen3b_final_ctx1024.json`

The reports record the exact executable hash, every command, per-run token
latency and p95, environment, GPU query, seed, and raw throughput values.

## Artifact identity and quality boundary

### Qwen2.5-1.5B

- Path: `models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin`
- SHA-256: `495b4183b598318dc7c0c16f0e7e0dcabf69d604359c07f2f9044f63aafaabe6`
- Serialized bytes: 1,165,930,240; measured resident weight report: 1,111.8 MiB.
- 140 W4 group-64 linears: 4.50088 serialized bits/weight.
- 57 W8 linears, including the tied W8 embedding/head and W8 value/down
  projections: 8.25018 serialized bits/weight.
- Aggregate linear storage: 6.03050 bits/weight.

This reproduces the repository's historical served 1.5B precision layout. The
present run is a performance and numerical-execution audit; it is not a new
held-out perplexity evaluation.

### Qwen2.5-3B

- Path: `models/cbin/qwen2.5-3b-w4g64-head8-rtn.cbin`
- SHA-256: `7f072407966dc7cabd8950d582672d4bbe3b409fc1e445d4b43d2cd33fc857ba`
- Serialized bytes: 1,884,273,920; measured resident weight report: 1,796.9 MiB.
- 252 transformer-body W4 group-64 linears: 4.50053 serialized bits/weight.
- Tied W8 embedding/head: 8.25 serialized bits/weight.
- Aggregate linear storage: 4.87863 bits/weight.

The 3B artifact was quantized with deterministic RTN because a calibrated GPTQ
3B artifact was not locally available. Its measured throughput and CUDA-path
correctness are valid for these exact bytes, but **its model quality must not be
presented as equivalent to the historical GPTQ model**. No 3B perplexity or
task-quality gate was run in this audit.

Machine-readable inventories are in `reports/models/qwen15_inspect.txt` and
`reports/models/qwen3b_inspect.txt`; conversion logs are retained beside them.

## Debugging coverage

### Stage-by-stage forward tracing

The opt-in forensic build now checks launch status at every logical boundary
and records an ordered JSONL trace. Each FP16 stage contains a content hash,
finite/NaN/Inf counts, min/max/mean/L2 statistics, dimensions, layer, and row
identity. Every activation-quantization boundary additionally copies and checks:

- the exact packed INT8 activation codes;
- FP32 per-64 scales;
- the activation sums consumed by offset-aware DP4A kernels;
- finite and nonnegative scales; and
- recomputed sums against serialized device sums.

The trace analyzer enforces sequence continuity, all expected stages, complete
layer coverage, finite values, valid scales/sums, and byte-identical repeat
records.

| Artifact | Records | FP16 stages | A8 stages | Non-finite | Bad scales/sums | Repeat mismatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.5B | 453 | 339 | 113 | 0 | 0 | 0 |
| 3B | 581 | 435 | 145 | 0 | 0 | 0 |

The independent binary hidden-state/logit dumps and activation dump hashes also
match between repeat runs. Reports:

- `reports/debug/release_audit/qwen15_release_trace_analysis.json`
- `reports/debug/release_audit/qwen3b_trace_analysis.json`

### Reference and sanitizer results

| Check | Result |
| --- | --- |
| W4/W8 GEMV defined-order reference | 0/608 mismatches |
| Fused vocabulary head/argmax | 0/80 mismatches |
| Fused Q/K/V tri-projection | 0/2 mismatches |
| Fused norm + A8 quantization | 0/96 mismatching buffers |
| F2 fused family | 0/770 mismatching buffers |
| W5/W6 high-bit-plane reference suite | 0/1,352 mismatching outputs |
| Fused attention + quantization | 0/216 differences |
| Fused gate/up + SiLU + quantization | 0/360 differences |
| Residual projection + norm + quantization | 0/180 differences |
| Compute Sanitizer `memcheck` (low-level) | 0 errors |
| Compute Sanitizer `initcheck` (low-level) | 0 errors |
| Compute Sanitizer `synccheck` (low-level) | 0 errors |
| End-to-end `memcheck`, 0.6B/1.5B/3B | 0 errors each |

The release code deliberately uses a last-arriving-block reduction protocol:
producer blocks store partials, execute `__threadfence()`, increment an atomic
ticket, and the last block consumes all partials. This is the same ordering
pattern documented in NVIDIA's [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-c-programming-guide/index.html).
The consumer loads were
hardened to coherent `__ldcg` loads. Compute Sanitizer `racecheck` nevertheless
reports 152 errors and 28 warnings on the fused residual kernel because it does
not establish the ticket protocol as a barrier between arbitrary blocks. The
diagnostic is preserved at
`reports/debug/release_audit/sanitizer_u06d_racecheck_visibility.log`; it was not
suppressed or relabeled as a clean racecheck. Reference equality plus clean
memory/init/sync checks support the implementation, but this remains a stated
tool-interpretation caveat rather than a claimed zero-warning result.

The final complete Python suite passed 180 tests with 23 skips, including the
benchmark-order regression test. Its output is recorded as
`reports/debug/release_audit/pytest_full_release2.log`.

## Issues found and fixed

1. **Incomplete standalone copy.** `make_tiny.py`, `make_oracle.py`, and
   `serving_env.py` were absent, which prevented MLA oracle and flag-equivalence
   tests. The exact required implementations were brought into this repository;
   oracle generation now has deterministic built-in prompts when the old
   external prompt manifest is absent.
2. **Model semantic validation gap.** Per-tensor bounds could pass even when a
   corrupted header declared linear shapes incompatible with static runtime
   buffers. The loader now validates attention, MLP, embedding, head, and model
   relationships before allocation or execution, with integer-overflow guards
   and a malformed-artifact regression test.
3. **MLA RoPE validation bug.** The loader previously applied the standard
   `head_dim` rule to MLA. It now validates MLA using `qk_rope` and standard
   attention using `head_dim`.
4. **Unchecked diagnostics.** CUDA synchronization/profiler calls and debug
   output opens/writes/closes could fail silently. They now raise explicit
   errors.
5. **False thermal interleaving.** A global seeded shuffle could put every A run
   before every B run. The harness now randomizes within complete rounds, with a
   deterministic regression test.
6. **Unbounded NCU replay.** Graph-heavy decode could replay hundreds of
   matching launches. The wrapper now supports and records `--launch-skip` and
   `--launch-count`.
7. **Cross-block consumer visibility.** Last-block consumers now use coherent
   global loads for published partial results.

The production tree at `~/Dev/gpu` was read only. All copied code, artifacts,
tests, logs, and reports live in this repository.

## Nsight bottleneck analysis

These figures are **measured** from 16-token CUDA-graph decode captures at
context 128. Percentages are shares of GPU kernel time, not end-to-end CPU wall
time.

### 1.5B

| Kernel class | Total / 16 tokens | Share | Mean launch |
| --- | ---: | ---: | ---: |
| W4 fused gate/up pair | 39.481 ms | 34.1% | 88.13 us |
| W8 standalone projections (principally value/down) | 36.137 ms | 31.2% | 80.66 us |
| W8 vocabulary head | 20.769 ms | 18.0% | 1.298 ms |
| Fused Q/K/V | 6.417 ms | 5.5% | 14.32 us |
| W4 standalone projection | 4.673 ms | 4.0% | 10.43 us |

NCU measured the representative W4 pair at 172.26 GB/s, 92.45% DRAM
throughput, 92.06 us, 98.91% achieved occupancy, and 64 registers/thread. The
W8 head reached 185.12 GB/s, 96.69% DRAM throughput, 1.30 ms, 96.78% achieved
occupancy, and 64 registers/thread.

### 3B

| Kernel class | Total / 16 tokens | Share | Mean launch |
| --- | ---: | ---: | ---: |
| W4 fused gate/up pair | 82.969 ms | 44.3% | 144.04 us |
| W4 standalone projections | 53.279 ms | 28.5% | 46.25 us |
| W8 vocabulary head | 27.614 ms | 14.8% | 1.726 ms |
| Fused Q/K/V | 11.467 ms | 6.1% | 19.91 us |

NCU measured the representative W4 pair at 173.29 GB/s, 91.64% DRAM
throughput, 148.54 us, 98.50% achieved occupancy, and 64 registers/thread. The
W8 head reached 185.70 GB/s, 96.97% DRAM throughput, 1.73 ms, 98.18% achieved
occupancy, and 64 registers/thread.

Raw reports and CSV exports are under `profiles/release_audit/`. The dominant
kernels are already memory-bandwidth limited. Fusing gate/up is valuable in
structure, but the optional `PAIR_SILUFUSE` implementation was correctly left
disabled: bit-exact interleaved A/B runs measured -0.84% on 1.5B and -0.92% on
3B.

## Why 500 tok/s is not attainable here with R=1 micro-optimization

This conclusion is **calculated from measured artifact bytes and measured NCU
bandwidth**, not an achieved benchmark.

At the best measured 185.1–185.7 GB/s kernel bandwidth, streaming only the
serialized linear storage once already gives optimistic lower bounds of about
6.29 ms/token (159 tok/s) for the 1.5B artifact and 10.13 ms/token (98.7 tok/s)
for the 3B artifact. Real decode must also execute attention, normalization,
RoPE, reductions, and graph nodes, so the measured 137.07 and 84.71 tok/s are
consistent with the physical traffic floor.

Five hundred tok/s allows only 2 ms/token and approximately 370 MB of traffic at
185 GB/s. The exact 1.5B and 3B artifacts contain about 1.164 GB and 1.882 GB of
linear storage. Therefore 500 tok/s cannot be reached for these models with
single-token `R=1` kernel tuning while retaining these bytes. It requires
amortizing a weight pass across multiple accepted tokens, or changing the model
or representation enough to remove most of the traffic.

The next engineering priorities are therefore:

1. exact multi-token verification with a genuinely near-zero-cost proposer
   (prompt/output n-gram lookup is the lowest-risk first screen);
2. calibrated W4 conversion of the 1.5B W8 value/down projections and W8 head,
   with complete perplexity/task gates before calling it quality-preserving;
3. architecture-level sparsity or a smaller/distilled model, rather than more
   launch-level tuning of already 92–97% DRAM-saturated kernels.

## Reproduction

```bash
# Build and complete tests
make -j4 CUDA_ARCH=sm_75
make debug CUDA_ARCH=sm_75
make test CUDA_ARCH=sm_75
python3 -m pytest -q

# Final thermally interleaved measurements
python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  models/cbin/qwen2.5-3b-w4g64-head8-rtn.cbin \
  --runs 5 --prompt 128 --tokens 128 --mode decodebench --inner-reps 5 \
  --out reports/models/qwen15_qwen3b_final_ctx128.json
python3 tools/measuring_lock.py run -- python3 tools/bench_models.py \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  models/cbin/qwen2.5-3b-w4g64-head8-rtn.cbin \
  --runs 5 --prompt 1024 --tokens 128 --mode decodebench --inner-reps 5 \
  --out reports/models/qwen15_qwen3b_final_ctx1024.json

# Deterministic stage trace (repeat with trace2/dump2, then compare)
CUDA_LAUNCH_BLOCKING=1 \
  CARTHAGE_STAGE_DEBUG=reports/debug/release_audit/qwen15_release_trace1.jsonl \
  ./build/carthage-native-debug dump \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  reports/debug/release_audit/qwen15_release_dump1.bin 1,2,3,4
python3 tools/analyze_stage_trace.py \
  reports/debug/release_audit/qwen15_release_trace1.jsonl \
  --compare reports/debug/release_audit/qwen15_release_trace2.jsonl

# Whole-decode timeline and bounded kernel counter capture
python3 tools/profile_decode.py \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  --tool nsys --mode decodeprof --context 128 --iterations 16 \
  --name release_audit/qwen15_ctx128
python3 tools/profile_decode.py \
  models/cbin/qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin \
  --tool ncu --mode decodeprof --context 128 --iterations 2 \
  --kernel 'regex:qgemv2_pair_kernel<4.*' --launch-count 1 --set detailed \
  --name release_audit/qwen15_w4pair
```

Toolchain: CUDA runtime 13.2, driver API 13.3, NVCC 13.2.51, Nsight Compute
2026.1, and Nsight Systems 2025.6.3. The device audit records 14 SMs, compute
capability 7.5, a 128-bit memory bus, 1 MiB L2, and 3,904,372,736 CUDA-visible
bytes in `reports/debug/release_audit/cudaprops_final.txt`.
