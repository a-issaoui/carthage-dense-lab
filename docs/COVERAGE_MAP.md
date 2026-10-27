# Coverage map: each guarantee x the tests that exercise it (ROADMAP V7)

Format from `gpu:docs/COVERAGE_MAP.md`, dense paths only. A guarantee is as wide as its cells: an empty cell is a
listed gap, not an assumption.

- "make test" = the Makefile `test` target. Every GPU file there runs under the measuring lock and fails, not skips,
  when its model, binary or Python dependency is missing (ROADMAP rule 8). One documented exception:
  `bench_w3a_real` needs a git-ignored research dump and prints SKIP without it.
- "pytest" = only in the full suite, `python3 tools/measuring_lock.py run -- python3 tools/run_suite.py` (one pytest
  process per file; skips there are counted, not failed).
- "release" = `tools/release_gate.py check` or `tools/determinism_matrix.py`, run per release, not per commit.
- "hook" = `scripts/pre-commit` (fast; runs with no GPU visible and no inherited pytest options; install: `ln -sf ../../scripts/pre-commit
  .git/hooks/pre-commit`).

Production artifact: `qwen3-0.6b-head-w4g256-v4wide13-gu128safe13` (P06). Recommended flags: PAIR_SILUFUSE,
O_RESFUSE, D_RESFUSE, HEAD_ARGMAX, TRW1.

## 1. Determinism contract (reports/determinism/2026-10-27-matrix.md)

| Axis | FP16 | KV8V | KV8 | Where |
| --- | --- | --- | --- | --- |
| same process repeat; K-row step vs K one-row steps; batched, either order; slot mirrored; other rows' contexts; eager vs graph | make test | make test | make test | `test_dt1r_rows.py` (`detcheck`, P06, max_len 2,304 / 4,096) |
| staggered joins and an early leave (tokens + fp32 logits) | make test | make test | make test | `test_determinism_join.py` (`detjoin`) |
| process restart, max_len change, OMP threads, thread binding | release | release | release | `tools/determinism_matrix.py run/report` (~25 min) |
| prefill chunk size (class B: reproduces itself) | release | release | release | `determinism_matrix.py` (chunk-16 digest equal in all processes) |
| sampled decode under batching / joins | **gap** | **gap** | **gap** | P2 / P3 (per-request RNG) |

## 2. Byte-identical tier against the last release (ROADMAP rule 4)

| Check | Path | Configurations | Where |
| --- | --- | --- | --- |
| detcheck fp32 logits + axes | one-row + multi-row decode, graphs | default FP16; recommended FP16 / KV8V / KV8 | `tools/release_gate.py check` |
| detgen 4 x 256 tokens + logits digest | serving path `step_greedy` | same | same |
| detjoin | joins between steps | same | same |
| llscore 8 x (128 + 128) | prefill (> 16 rows: GEMM), scoring | same | same |
| tfscore 2 + 2 windows of 4,096 | long-context one-row decode | recommended FP16 / KV8V | same |
| golden tiny model | loader, W4 / W8 / W6-qhigh | same | same |
| Compute Sanitizer memcheck / initcheck | golden + 2,048-token production prefill | recommended FP16 | `release_gate.py check --sanitize`, `make sanitize` |
| Compute Sanitizer racecheck / synccheck | golden + 256-token production prefill (2,048 exceeds 2 h under racecheck) | recommended FP16 | same |
| SASS hash of every kernel vs the release; library kernels = executable kernels | all kernels | n.a. | `release_gate.py check`, `release_gate.py kernels` |
| a build is timed only if byte-identical to a gated one | both binaries | n.a. | `bench/baselines/run.py` via `release_gate.gated()`; `test_release_gate.py` (make test, hook) |

## 3. Kernels against references (native test programs and their sweeps, make test)

| Kernel | Test |
| --- | --- |
| GEMV W4 / W8 (defined summation order), head argmax, every `CARTHAGE_GEMV` / `CARTHAGE_GEMV_NC1` setting; quantiser instantiations; NC=1 = NC=2 on an offset (GPTQ) model; fused kernels tested as compiled (SASS equal to the reference binary's) | `test_gemv_ref`, `test_gemv_nc_exact.py` |
| W5 / W6 (qhigh) | `test_hb_ref` |
| norm / quantiser | `test_nq1_ref` |
| KV1 layout; KV8 / KV8V writers and readers; AS1 1K-4K; DT1 vs fp64 (FP16, KV8); DT1R rows vs one row | `test_kv1_ref`, `test_kv8_ref`, `test_as1_ref`, `test_dt1_ref` |
| TRW1 under FP16 / KV8 / KV8V | `test_trw1_ref` |
| fusions (U06) | `test_u06d_ref` |
| PA2 prefill attention vs fp64, chunk independence | `test_prefill_flash` |
| PA1 prefill attention (the PA2 fallback) vs the per-row kernel, byte for byte | `test_prefill_attn` |
| head dims 32-256 | kernel tests only; model-level tests use 64 and 128 |
| launch coverage (every engine instantiation launched by some reference case) | **gap**: needs a CUPTI tracer (`gpu:build/libcutrace.so`), not ported |

## 4. Loader and format (docs/FORMAT.md)

| Guarantee | Where |
| --- | --- |
| corrupted geometry / tensors / file refused, never a signal, hang or CUDA fault | `test_loader_fuzz.py` (make test) |
| golden file read bit-exactly by today's reader, rebuilt byte-exactly by today's writers | `test_format_golden.py` (make test) |
| payload checksum, `requires`, malformed checksum field | `test_format_golden.py` |
| JSON reader | `test_json` (make test) |
| truncated / out-of-range inputs of the CLI modes | `test_native_validation.py` (pytest) |

## 5. Correctness against an independent reference

| Guarantee | Where |
| --- | --- |
| native = Python oracle bit-exactly, dense tiny Llama / Llama with biases, W4 and W8 | `test_native_dense_tiny.py` (make test) |
| native = Python oracle, MoE / MLA (frozen) | `test_native_moe.py`, `test_native_mla.py` (pytest) |
| every dense family vs transformers at W8 | **gap**: V4 |
| Python engine vs HF fp16 | `test_engine.py` (pytest; skips models not in the HF cache) |
| fused flags = unfused tokens | `test_audit_fixes.py`, `test_u06_flags_engine.py` (pytest) |
| `KV8V=auto` selection | `test_kv8v_auto.py` (pytest) |
| prefill head skip keeps the digest | `test_prefill_skip.py` (pytest) |
| legacy `carthage_dp4a` / `carthage_qlinear` bindings refuse bad arguments (devices, sizes, int ranges, overlaps, opt-in index ranges) | `test_dp4a_ops.py`, `test_qlinear.py` (pytest; the device-equality cases need two GPUs and skip on this machine) |

## 6. C API, sampling, serving

| Guarantee | Where |
| --- | --- |
| C ABI greedy = certified session; boundaries; callbacks; bad sampling args | `test_native_dense.py` (pytest; 1.5B artifact) |
| sampler draw-for-draw | `test_sampling` (make test) |
| HTTP server | **gap**: P1 |

## 7. Test infrastructure

| Guarantee | Where |
| --- | --- |
| the per-file runner fails on a failing, erroring or hung file and still runs the rest | `test_run_suite.py` (make test, hook) |
| the release gate's refusals (tampered release, unsafe tag, ungated build, sanitizer not run) | `test_release_gate.py` (make test, hook) |

## Gaps (open)

- Sampled decode under batching / joins (P2, P3).
- Launch coverage of the reference tests (CUPTI tracer not ported).
- Every dense family vs transformers (V4).
- NATIVE_RUNTIME.md accuracy claims for real models (cosine > 0.9999, 128-token greedy match, perplexity within 0.1%)
  have no automated test; the tiny-model oracle test covers the bit-exact claim's wiring only.
- "Nothing allocated per token on the decode path": no test.
- Golden outputs not recorded under KV8.
- The C API library's host code is tested only by `test_native_dense.py` (pytest, not make test).
- Mamba (frozen): no test.
