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

Sanitizers and the task suite: see §5 and §7 (second pass).

## 5. Second pass: previously deferred items (2026-10-25)

Every item that the first pass left open was resolved or explicitly closed with a reason.

| Item | Resolution | Evidence |
|---|---|---|
| Sampled decoding allocated ~1.2–3.6 MB of sampler arrays and a new vocabulary-sized logits vector per token | `SampleWorkspace` + `Engine::decode_logits` reuse caller-owned buffers; the top_p ≥ 1 path no longer materializes id/probability arrays | `native/test_sampling.cpp`: 2,400 randomized draws (ties, T, top_p) identical to the `nucleus()` definition |
| Per-token staging issued three H2D copies | ids/slot/pos share one device block mirroring the pinned host rows; one `cudaMemcpy2DAsync` | paired decode A/B vs `99e6e8c`: ctx 128 **×1.0017 CI [1.0015, 1.0018]** (7/7 rounds), ctx 1,024 ×1.0008 CI [1.0006, 1.0012]; `reports/performance/staging_copy_decode_ab.json` |
| Greedy prefill for soft-capped / scaled-logit models could resolve saturated ties differently from the historical fp32 host argmax | `prefill_greedy` keeps the historical fp32 path when `final_softcap`/`logits_div` is active | code path |
| `std::max_element`-based `argmax_logits` (greedy sampler) | now the device rule (`argmax_greedy`) | `test_sampling` NaN case |
| JSON `(int)….i()` narrowing in the CLI and hardware profile | `i32()` everywhere an int is stored | build |
| MoE: misleading "slot layout" error for non-W4 experts | the bits check now runs first | `tests/test_native_moe.py` |
| MoE host routing allocated vectors per layer per token | reused member scratch (`moe_*`, `cx_*`) | `tests/test_native_moe.py` (below) |
| **No native MoE test existed** | `tests/test_native_moe.py`: tiny OLMoE / Qwen3-MoE / Mixtral, W4, both expert placements, with/without graphs | 3/3 bit-exact. The first attempt "failed" only because CPU experts (fp32 activations) were compared with a GPU-expert oracle. The Python `cpu` policy still keeps layers in VRAM unless `--expert-cache-mb 0`. With matching placements, every case is bit-exact. |
| `bench` CLI mode reported best-of-3 only | adds `*_median` fields and a `statistic` note (old keys kept) | — |
| CLI `vprof`/`rowcost`/`batchprof` silent context-300 default | default kept for script compatibility, but now announced on stderr | — |
| `prefillprof` median convention differed from `decodebench` | both nearest-rank lower median | — |
| `bench_prefill_head_skip.py`: per-arm medians, no warm-up, hard-coded qwen3 flags | warm-up process, `launch_env`, per-round paired ratio + CI, per-process GPU telemetry | — |
| Drivers did not take the GPU lock themselves; telemetry once per session | `ensure_locked()` re-executes under `measuring_lock` (opt-out `CARTHAGE_BENCH_NO_LOCK=1`); `gpu_telemetry()` before/after every timed process | — |
| `analyze_dense_ncu.py --iterations` typed by hand | read from the Nsys `profile_decode` sidecar; a disagreeing explicit value is an error | tests |
| `analyze_nsys_gaps.py` counted a leading fragment as a token | a first segment whose kernel count differs from all others is dropped and reported | tests |
| `make_eval_items.py` windows overlapped (stride = continuation) | default stride = context + continuation (`--stride` to reproduce the retained sets) | — |
| `quality.py` LM windows: first 300,000 characters only, straddled articles, 30 windows (480 scored tokens) per set, set A reused for screening | items v2: document-contained, whole test text, A = even / B = odd articles (document-disjoint), 120 windows per set; v1 files retained as `items_qwen3_{A,B}.v1.*` | `reports/quality/suite/items_qwen3_*.manifest.json` |
| **Task-suite gate never run** (data only in the read-only historical tree) | `tools/fetch_task_data.py` pins upstream commits (ARC-Easy test, HellaSwag validation, LAMBADA-OpenAI en). It applies lm-eval preprocessing and makes 500 + 500 disjoint items per task (seeded). | `reports/quality/task_data_manifest.json` (URLs + SHA-256) |
| Fusion warning wording ("requested" for default-on TRI1) | "enabled but its launcher refused" | — |

### Task-suite result (first run of the gate)

Shipped `qwen3-0.6b-gptq-had-v8.cbin` vs the accepted artifact, native `llscore` with the accepted flags, items v2.
There are 500 ARC-Easy, 500 HellaSwag and 500 LAMBADA items plus 120 LM windows per set. The paired bootstrap uses
4,000 samples. Raw scores: `reports/quality/suite/{shipped_v2,accepted_v2}_{A,B}.*`; deltas:
`delta_shipped_v2_accepted_v2_{A,B}.json`.

| Set | ARC-Easy | HellaSwag | LAMBADA | Task mean | Δ points (95% CI) | Δ LM NLL nats (95% CI) |
|---|---|---|---|---|---|---|
| A | 52.0 → 49.4 | 44.4 → 45.0 | 39.6 → 37.6 | 45.33 → 44.00 | **−1.33** [−2.73, +0.07] | +0.032 [+0.011, +0.052] |
| B | 56.6 → 52.2 | 44.8 → 45.0 | 38.4 → 38.6 | 46.60 → 45.27 | **−1.33** [−2.53, 0.00] | +0.025 [+0.005, +0.045] |

Verdict:

- **Point estimate:** the accepted artifact is inside the −2-point task gate and the 0.05-nat LM gate on both sets.
- **At 95% confidence:** the gate is **not passed**. The task CI lower bounds (−2.73, −2.53) cross −2. On set A the LM
  upper bound (0.052) also crosses 0.05.
- **ARC-Easy** carries the loss (−2.6 and −4.4 points).

This is reported as "passes the point-estimate gate, unconfirmed at 95%", not as a pass. The decode speed result is
unaffected. Resolving it needs more items (the CI half-width is ~1.3 points at 1,500 items per set).

The measuring lock reported foreign GPU processes during this run: these were this session's own concurrent test
processes. Quality scores are deterministic and timing-independent, so they are unaffected; no timing from that
window is used.

### Closed without a code change (with reason)

- **Load-time `cudaMemset` + `cudaDeviceSynchronize`.** These are correct: `st_` is a non-blocking stream, so the
  device-wide sync is what orders them before first use. They run once at load.
- **Python oracle (`runtime/engine.py`) host syncs.** The oracle defines the reference semantics; changing it would
  invalidate every bit-exactness test. It is not a serving path.
- **A draft engine inherits the target's accepted flags.** Every flag is byte-identical by construction; a shape a
  fusion cannot serve now prints the one-time refusal note.
- **`vprof` sizes KV for `CARTHAGE_MAX_LEN` (default 1024) while `decodebench` sizes it for context + tokens + 8.**
  The attention grid is `(heads, rows)`; `max_len` only changes the slot stride, not the work. This is not a
  profiling discrepancy.

## 7. Second-pass verification

| Check | Result | Raw path |
|---|---|---|
| Compute Sanitizer on the accepted fused config (`decodebench <accepted> 600 3 1`: 600-token two-chunk prefill + decode) | memcheck 0 errors, initcheck 0 errors, synccheck 0 errors, racecheck 0 hazards | `reports/debug/claude_audit/{memcheck,initcheck,synccheck,racecheck}_accepted_pass2.log` |
| `make test CUDA_ARCH=sm_75` | PASS | `reports/tests/claude_audit/make_test_pass2.log` |
| Full `pytest` | **307 passed, 2 skipped** (both skips by design: graph capture of the reference-math check only fits small models; one draft model is enough) | `reports/tests/claude_audit/pytest_pass2_final.{log,xml}` |
| Previously silently skipped suites now running | `test_native_dense.py` (11, 1.5B C ABI), `test_engine.py` (10: it needed a `make_engine` fixture and `serve.generation` that are absent here, plus `models/hf/` resolution), `test_native_moe.py` (new, 3) | same |
| Decode A/B for the second-pass host changes vs `99e6e8c` | ctx 128 ×1.0017, ctx 1,024 ×1.0008 (both CIs above 1) | `reports/performance/staging_copy_decode_ab.json` |

## 8. Reproduction

```bash
git checkout claude/full-audit
make -j6 native CUDA_ARCH=sm_75
make test CUDA_ARCH=sm_75
python3 tools/measuring_lock.py run -- python3 -m pytest -q
python3 tools/fetch_task_data.py && python3 tools/quality.py items qwen3 --task-data data/tasks
for s in A B; do
  python3 tools/quality.py run shipped_v2 models/cbin/qwen3-0.6b-gptq-had-v8.cbin $s
  python3 tools/quality.py run accepted_v2 models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin $s
  python3 tools/quality.py delta shipped_v2 accepted_v2 $s --samples 4000
done
CARTHAGE_PAIR_SILUFUSE=1 CARTHAGE_O_RESFUSE=1 CARTHAGE_D_RESFUSE=1 CARTHAGE_HEAD_ARGMAX=1 \
  compute-sanitizer --tool racecheck --racecheck-report all build/carthage-native decodebench \
  models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin 3 3 1
```

## 9. Third round (2026-10-25): the five weaknesses

Each item is detailed in its own report; the historical tree was read only, and anything taken from it was copied with
provenance (PROVENANCE.md).

| Weakness | Outcome | Evidence |
| --- | --- | --- |
| 1. Prompt processing | PA2 tiled prefill attention, default: ×1.14 (128) to ×2.60 (4,096 tokens) paired; 4K TTFT 4.9 s → 1.9 s; quality inside every gate | `CLAUDE_PREFILL_TTFT_PROFILE.md` |
| 2. Long-context decode | AS1 exact split, default: ×1.015 / ×1.029 / ×1.043 at 1K / 2K / 4K; INT8 KV built and tested exact around the quantiser but slower (issue-bound kernel), kept as research; wider splits rejected | `CLAUDE_DECODE_PROFILE.md` |
| 3. Quality bought with speed | Ablation located the loss in all-layer g128 gate/up; `gu128safe13` recommended: passes every gate (the previous artifact fails the task CI gate) at −0.6% speed; task suite, GSM8K (pinned 500-item set) and CI-based gates added | `CLAUDE_QUALITY_AUDIT.md` |
| 4. Portability | Head argmax W8, fused residual for any hidden ≤ 4096 / W8 (byte-identical); per-model paired A/B on 1.5B / 3B (no fusion clears +1%); configs keyed by header SHA-256 + GPU | `CLAUDE_DECODE_PROFILE.md` §5 |
| 5. Complexity | Closed research kernels removed from the production file (1,963 → 1,285 lines before new work), strict 0/1 flags, knob registry + `docs/KNOBS.md` enforced by a test, falsified variants not kept | `docs/KNOBS.md`, `tools/knob_inventory.py` |

Final verification: `make test` PASS (all reference suites incl. PA2 0/6, KV8 0/54, AS1 0/384, ORF1 0/900, HA1 0/30);
pytest 309 passed, 2 skipped; Compute Sanitizer clean on the PA2, AS1 and KV8 paths; an independent review found no
correctness defects (three low findings fixed: PA2=0 under KV8, GPU selection via CUDA_VISIBLE_DEVICES and exact name
match, header-hash docstring).
