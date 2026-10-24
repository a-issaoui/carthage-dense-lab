# Repository audit and fixes (2026-10-24)

Branch: `claude/full-audit` (base `4a9ee65`; pre-existing PH1 work committed unchanged as `5c56d3a`).
Hardware: GTX 1650 (TU117, sm_75, 14 SMs, 4,096 MiB), driver 610.57.04, CUDA 13.2 (nvcc V13.2.51), Python 3.12.13.
Accepted artifact: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`
(SHA-256 `cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34`).

Scope of this pass: a skeptical correctness/tooling audit, followed by fixing every confirmed issue. No new
performance candidate was implemented. The accepted decode result is **not** re-claimed or changed. Only the
no-regression paired check below was run.

## 1. Headline findings

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | High (silent wrong output) | `CARTHAGE_HEAD_ARGMAX=1` with `CARTHAGE_FUSE_NQ=0` returned a stale `argmax_` buffer as the greedy token: callers re-derived "fused head ran" instead of asking. | Fixed + test |
| 2 | High (measurement validity) | `bench_models.py`, `profile_decode.py`, `quality.py` and `runtime/native_dense.py` never applied the accepted launch flags, so they silently measured or served the raw-default (unfused) path. | Fixed + test |
| 3 | Medium | Six launch-policy flags (`CARTHAGE_RES_BALANCED/_ILP/_SPLITK`, `CARTHAGE_HEAD_NC/_CHUNK_SPLIT/_ACTIVE_WARPS`) were re-read on every launch. Captured graphs froze one value while eager passes re-read it, and invalid values silently disabled the fused residual kernel. | Fixed + test |
| 4 | Medium (documentation was wrong) | The "accepted fused residual racecheck warning" is **not** the inter-CTA ticket protocol. Racecheck checks shared memory only; the hazard is a compiler-widened `LDS.128` over-reading 4 bytes of `sy[]` (see §3). | Fixed: racecheck now 0 hazards |
| 5 | Medium | Malformed `.cbin` gaps: no MLA / shared-expert shape checks; norm flags without norm tensors (null device pointer); `moe_inter == 0` → integer divide-by-zero; unsupported `head_dim` only caught after the KV allocation; unchecked JSON number casts (UB on nan/inf/1e300, silent int narrowing); tensor offsets not checked for the 256-byte alignment host reads rely on. | Fixed + tests |
| 6 | Medium | `quality.py` gated on the point estimate although it computes a bootstrap CI (480 scored tokens per split); `CARTHAGE_GATE_DIGEST=1` score files failed to parse. | Fixed + test |
| 7 | Medium | Profiler analyzers: `analyze_nsys_gaps.py` defaulted to a token boundary absent in the production configuration; `analyze_dense_ncu.py` silently dropped unmatched qGEMV kernels from the "dense" time. | Fixed + tests |
| 8 | Medium | `bench_models.py` defaulted to `bench` mode (best of 3, decode starts at context 1 despite `--prompt 128`), discarded no warm-up, and compared per-arm medians rather than per-round pairs. | Fixed |
| 9 | Low | O20 long-context class missing from the graph key (MLA research flag); `dump` + graphs threw at capture; release builds never checked launch errors. | Fixed |
| 10 | Low | Python wrapper: ctypes wrapped ids ≥ 2³¹ to in-vocabulary tokens; no lock (concurrent calls / `close()` mid-stream = use-after-free). | Fixed + tests |
| 11 | Low | Greedy TTFT path copied the full 151,936-entry logits row to pageable memory and scanned it on the host, although the device argmax existed. Every intermediate prompt-reuse piece also projected the vocabulary. | Fixed (exact) |
| 12 | Low | Host greedy argmax picked token 0 on a NaN row while the device argmax ignores NaN. | Fixed |
| 13 | Low | `scripts/gptq_olmoe.py` read a non-existent path and fell back to downloading an unpinned dataset. `analyze_ncu_pc_samples.py` hard-coded the NCU install path. `measuring_lock` stopped its foreign-process watch silently. Benchmarks did not warn when run without the lock. | Fixed |
| 14 | Low | One-row fusions refused by their launchers were invisible. | Now a one-time stderr warning |
| 15 | Info | `docs/INFERENCE_ONLY_SCOPE.md` still claimed 83–97% DRAM for "the important dense kernels" and a credible 400 tok/s path, contradicting the README and the weighted NCU audit. | Corrected |

Verified correct (no change): header/tensor bounds and overflow guards, arena padding, `lin()` byte-size checks,
KV-overrun protection in `stage_rows`/`prefill`/`step`, C ABI exception containment, sampler edge cases, converter
256-byte alignment, and graph replay at any context (positions come from device buffers; attention grids are
sized from `max_len`). There is no calibration/evaluation leakage: calibration uses `data/wikitext2-train*`;
evaluation uses `data/wikitext2-test*` and `carthage-source*`; the speculation calibration and test prompts share
no prompt.

## 2. Changes by file

- `kernels/carthage_qlinear_opts.h` (new): `HeadArgmaxOpts`/`ResnormOpts`, parsed once with strict validation (an
  empty value means unset).
- `kernels/carthage_qlinear.cu`: the head-argmax and residual launchers take explicit options. An invalid
  `ResnormOpts` throws.
- `native/engine.h`, `native/engine_load.cu`:
  - option snapshot members;
  - `head_argmax_ran_` plus a per-graph map;
  - pinned `host_logits_`;
  - `warm_decode_graph()`;
  - loader validation (§1 row 5);
  - the MoE scratch allocate→free→reallocate sequence removed (final sizes unchanged);
  - the dead `pair_prefetch_` member removed.
- `native/engine_forward.cu`:
  - per-graph head flag via `graph_for()`;
  - O20 graph key;
  - graphs disabled under `dump`;
  - `cudaPeekAtLastError` at the end of `forward()`;
  - `prefill_rows`/`prefill`/`prefill_greedy`/`prefill_kv`;
  - `argmax_to_host`;
  - fusion-refusal warnings.
- `native/capi_dense.cpp`:
  - greedy `prepare()` uses `prefill_greedy`;
  - intermediate reuse pieces use `prefill_kv`;
  - the decode graph is warmed at `cdense_create`;
  - the prefill chunk is read once.
- `native/json.h`: exact-integer `i()` and checked `i32()`.
- `native/sampling.h`: `argmax_greedy` (the device rule), used by the C ABI and the CLI.
- `native/ops.cu`, `kernels/carthage_norm.cu`, `kernels/carthage_qlinear.cu`: `__align__(16)` on every `part[8]`
  shared array.
- `native/carthage_native.cpp`: `prefillprof` reports a consistent `first_token` (the XOR checksum was 0 for any
  even repetition count).
- `runtime/native_dense.py`:
  - accepted environment applied before construction;
  - int32 range checks;
  - re-entrant lock with busy detection;
  - deferred `close()` from inside `on_token`.
- `tools/bench_stats.py` (new): `launch_env`, paired per-round bootstrap CI, lock warning.
- `tools/bench_models.py`, `tools/profile_decode.py`, `tools/quality.py`, `tools/analyze_dense_ncu.py`,
  `tools/analyze_nsys_gaps.py`, `tools/analyze_ncu_pc_samples.py`, `tools/measuring_lock.py`,
  `scripts/gptq_olmoe.py`: §1 rows 2 and 6–8, 13.
- Tests:
  - new: `tests/test_audit_fixes.py` (12 cases), `tests/test_bench_stats.py`;
  - additions to `tests/test_quality.py`, `tests/test_analyze_dense_ncu.py`, `tests/test_nsys_gap_analysis.py`;
  - `tests/test_native_dense.py` now runs on the local 1.5B artifact. It was silently skipped because
    `qwen2.5-1.5b-served.cbin` does not exist in this tree.
  - `native/test_gemv_ref.cu` and `native/test_u06d_ref.cu` pass options explicitly and test the rejection of
    invalid values.

## 3. The racecheck report and the ticket protocol

**What racecheck actually reported.** `reports/debug/prefill_head_skip/racecheck_chunk1.log` lists 200 errors and
24 warnings between a read at `carthage_qlinear.cu:1104` (`tot += part[i]`) and a write at `:1111` (`sy[n] = z`).
These are two different `__shared__` arrays. The pre-fix SASS (`qgemv2_resnorm_quant_kernel<1,0>`) explains it:

```
s_last @0x000 (4 B), sy[1024] @0x004..0x803, part[8] @0x804..0x823
/*12d0*/ @!P2 STS [R29.X4+0x804], R22      // part[warp] = ss
/*12f0*/  LDS.U.128 R8, [0x800]            // part[0..2] widened to an aligned 16-byte load: also reads sy[1022..1023]
/*15c0*/  STS.U16 [R4+0x600], R8           // sy[tid+768] = z  (tid 254/255 write sy[1022..1023])
```

The over-read bytes are discarded, so results were never affected. It is nevertheless a genuine
read/write overlap by address, which racecheck correctly flags. After `__shared__ __align__(16) float part[8]`
the SASS stores `part` at 0x810 and loads exactly 0x810–0x82f. The accepted fused configuration, run under racecheck
(`compute-sanitizer --tool racecheck --racecheck-report all build/carthage-native decodebench <accepted> 3 3 1`
with `PAIR_SILUFUSE/O_RESFUSE/D_RESFUSE/HEAD_ARGMAX=1`), now reports **0 hazards (0 errors, 0 warnings)**:
`reports/debug/claude_audit/racecheck_accepted_aligned.log`.

**The inter-CTA protocol itself** is outside racecheck's scope (global memory), so it needs an argument rather than a
tool result. Per the PTX memory model:

- every thread executes `__threadfence()` (SASS `MEMBAR.SC.GPU`, i.e. `fence.sc.gpu`) after its `y` stores and its
  reads of `a/xs/asum`, then the block barrier;
- thread 0 then performs the relaxed gpu-scope `atomicAdd` on the ticket;
- the last arriver's block barriers and every consumer thread executes `fence.sc.gpu` before its `__ldcg(y)` loads
  and its `ao/xso/aso` writes.

The proof:

1. All `fence.sc` operations are totally ordered (Fence-SC order), and that order may not contradict causality.
2. Suppose a consumer fence F_c preceded some producer fence F_t. Then F_c would synchronize with F_t. The
   consumer's ticket RMW precedes F_c in program order, and the producer's ticket RMW follows F_t through program
   order and its CTA barrier. So the consumer's RMW would causally precede a producer RMW whose increment it
   observed. Coherence forbids that.
3. Hence F_t precedes F_c, so F_t synchronizes with F_c. Every producer write to `y` therefore happens-before the
   consumer's loads, and every producer read of `a/xs/asum` happens-before the consumer's aliasing writes.
4. The `atomicExch(ticket, 0)` reset is ordered before the next launch by stream order.

The protocol is valid under these premises. The argument assumes the RMW chain on the ticket carries observation
(PTX: morally strong RMWs on one location are totally ordered in coherence order). It does not depend on `__ldcg`;
the coherent load is belt-and-braces against L1 staleness. Note also that `sy`/`part` live in the last block only,
so the fixed hazard was never cross-CTA.

## 4. Verification evidence

| Check | Result | Raw path |
|---|---|---|
| `make test CUDA_ARCH=sm_75` (all native reference binaries + selected suites) | PASS. Includes HA2/HA3 0/80, gemv 0/608, NQ1 0/176, KV1 0/440, U06d (RB2, SK1, RI2, RP3 + invalid-value rejection) PASS | `reports/tests/claude_audit/make_test_final.log` |
| `python3 -m pytest -q` (full) | **281 passed, 23 skipped** (baseline at audit start: 259 passed, 23 skipped) | `reports/tests/claude_audit/pytest_final.{log,xml}`, baseline `pytest_baseline.*` |
| `tests/test_native_dense.py` on the 1.5B artifact (previously always skipped) + `tests/test_audit_fixes.py` | 27 passed | run under `measuring_lock` |
| MLA tiny-model bit-exactness (`tests/test_native_mla.py`), exercising the new MLA shape checks | passed (part of the full suite) | — |
| Racecheck, accepted fused config | 0 hazards | `reports/debug/claude_audit/racecheck_accepted_aligned.log` |
| No-regression paired decode A/B, context 128, 256 tokens, 7 shuffled rounds + warm-up, accepted flags, pre-fix `5c56d3a` vs post-fix | 358.88 vs 358.87 tok/s; paired ratio **×0.99978, 95% CI [0.99949, 1.00027]** (neutral) | `reports/performance/audit_fixes_decode_ab_ctx128.json` |

The S=1 decode graph contains the same kernels in the same order. The only device-side difference is the
`part[8]` shared-memory layout, and the A/B measurement agrees.

Not re-run here: Compute Sanitizer `memcheck`/`initcheck`/`synccheck` on the changed host paths. The kernels are
unchanged except for shared-memory alignment, and the existing PH1 logs cover them. The task-suite quality gate
also remains unrun: ARC-Easy/HellaSwag data exist only in the read-only `/home/anarchy/Dev/gpu` tree, and LAMBADA
is absent locally.

## 5. Known remaining items (not changed, by decision)

- Sampled (temperature > 0) decoding still copies full logits per token and allocates sampler vectors (~1.2–3.6 MB)
  per token. Sampling happens on the host by design; changing it is a performance candidate needing measurement, not
  a bug fix.
- Per-token staging still issues three small H2D copies. That is a decode micro-optimization candidate, unmeasured.
- The CLI subcommands `vprof`/`rowcost`/`batchprof` keep their context-300 default (recorded in their output).
  `profile_decode.py` now requires `--context` explicitly.
- `quality.py` LM windows ignore article boundaries and use the first 300,000 characters; split A was also used for
  screening decisions. These are methodology notes for promoting future artifacts, not code defects.

## 6. Reproduction

```bash
git checkout claude/full-audit
make -j6 native CUDA_ARCH=sm_75
make test CUDA_ARCH=sm_75
python3 -m pytest -q
python3 tools/measuring_lock.py run -- python3 -m pytest -q tests/test_native_dense.py tests/test_audit_fixes.py
CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_D_RESFUSE=1 CARTHAGE_HEAD_ARGMAX=1 \
  compute-sanitizer --tool racecheck --racecheck-report all build/carthage-native decodebench \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin 3 3 1
```
