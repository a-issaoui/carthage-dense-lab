# Codex branch review of research/n6-dt1 (2026-11-04)

The whole-branch review (115c333..2fcb3fb) timed out at 40 min with no output; the review then ran per commit.

## c3 (2495e23, stage-1 fixes), round 1
```
SCOPE: reviewed the provided spec + diff (+ tests); did NOT see callers, other files, migrations, runtime config, or repo history.

1. [SEVERITY: P1] tools/measuring_lock.py:202 — a nested process can pass `_nested()` but be descheduled before publishing `nested-of`, letting the outer holder observe no marker, release the flock, and then allow the nested GPU job to run unlocked -> add a barrier test that pauses the child immediately before marker publication while asserting the outer lock remains held.

2. [SEVERITY: P1] native/engine_bpts.cu:194 — an unsupported config reaches CUDA context creation and `eos` vector allocation before `check_features`, so device initialization can allocate or fail before the required feature refusal -> move `check_features(c)` immediately after parsing the config and before CUDA setup or field extraction.

3. [SEVERITY: P1] tools/gpu_probe.py:42 — if `nvmlInit` succeeds but `nvmlDeviceGetComputeRunningProcesses` raises `NVMLError_NotSupported`, `GPUIsLost`, or another query error, no `nvidia-smi` fallback occurs and the contamination watcher permanently stops despite a working fallback -> catch NVML query failures and retry through `_smi`.

4. [SEVERITY: P1] native/capi_dense.cpp:225 — if any newly added draft graph warm-up throws, `cdense_set_draft` returns failure after already setting `draft_k`, so a subsequent request can use speculation that the caller was told failed to enable -> assign `d.draft_k` only after all warm-ups succeed.

5. [SEVERITY: P1] native/capi_dense.cpp:272 — if lookup graph capture or instantiation fails, `cdense_set_lookup` returns failure with `lookup_k` and `lookup_ngram` already active, allowing the next request to enter the failed configuration -> move both assignments after `warm_rows_graphs` succeeds.

6. [SEVERITY: P2] native/server_main.cpp:1851 — a BPTS startup refused during plan, cap, or pre-load reporting occurs before the default is installed, so its startup summary reports `"draft_tau": null` instead of the effective default `0.4` -> initialize the default and `su.tau` immediately after selecting BPTS, before any refusal can print.

7. [SEVERITY: P2] native/capi_dense.cpp:272 — `cdense_set_lookup(INT_MIN, ...)` evaluates `-k` and `INT_MAX` overflows again at `+1`, causing signed-overflow UB while still enabling lookup -> reject out-of-range `k` before assignment or perform the capped calculation in `int64_t`.

8. [SEVERITY: P2] tools/gpu_probe.py:42 — on a multi-GPU host the NVML path checks only physical GPU 0 while the fallback and replaced `nvidia-smi --query-compute-apps` command report all GPUs, so a foreign process confined to GPU 1 is missed only on the fast path -> iterate all NVML devices or consistently pass the explicitly selected device to both paths.

9. [SEVERITY: P3] tests/test_qgemm_eq.py:18 — with ambient `CARTHAGE_QGEMM2=0`, every invocation uses the legacy kernel and the test passes without exercising qgemm2 or its T64 tail -> remove both qgemm environment variables from the inherited base environment before applying each case’s overrides.
```

## c2 (4e20e97, A1 / A2), round 1
```
SCOPE: reviewed the provided spec + diff (+ tests); did NOT see callers, other files, migrations, runtime config, or repo history.

1. [SEVERITY: P1] native/engine_forward.cu:217 — `CARTHAGE_DT1F=1` on a GPT-NeoX model takes the earlier `cfg_.neox` `continue`, so DT1F neither launches nor emits the promised refusal notice -> add a NeoX DT1F test and call `refused("CARTHAGE_DT1F", 128u)` before that `continue`.

2. [SEVERITY: P2] native/engine_forward.cu:626 — with DT1F enabled on an unsupported FP16 shape such as `attn_softcap > 0`, the launcher always refuses but the graph key still splits at position 1024, capturing a second identical graph and potentially failing graph instantiation under tight VRAM -> gate the DT1F key bit with the launcher's static acceptance conditions and test capture counts on a refused shape.

3. [SEVERITY: P2] research/n5/dispatch.json:1782 — with `CARTHAGE_DT1F=1`, the runtime graph key includes DT1F but `graph.long_rows_key` still records only `(kv8_ && dt1_)`, so consumers receive a false dispatch description -> replace it with `((kv8_ || dt1f_) && dt1_)` and register `CARTHAGE_DT1F` in that entry’s knob list.

4. [SEVERITY: P2] native/test_dt1_ref.cu:119 — `DT1_BENCH_T=2147483647` passes the positive-value check, then `max + 8` overflows signed `int`, causing sanitizer failure or an undersized cache and a mislabeled benchmark -> reject contexts greater than `INT_MAX - 8` and add that boundary to `test_dt1_bench_args.py`.
```

## Round 2 (the fixes, uncommitted diff)
```
codex-review: high-stakes paths touched: tests/test_token_split.py tools/token_split.py
SCOPE: reviewed the provided spec + diff (+ tests); did NOT see callers, other files, migrations, runtime config, or repo history.

1. [SEVERITY: P1] research/n5/predictions/q14.json:287 — DT1F can regress below the short-context bound or miss every promised long-context speedup, yet validation passes because all 12 stage-2 performance gates were deleted after their measurements failed -> restore the removed gates and require successful measurements before release.

2. [SEVERITY: P2] tools/gpu_probe.py:70 — if only `nvmlDeviceGetMemoryInfo` fails, `memory_used_mib()` silently uses `nvidia-smi` while `_nvml_telemetry()` continues with NVML and reports `"source": "nvml"`, producing a mixed, mislabeled sample -> query memory directly inside `_nvml_telemetry()` so the existing outer exception handler falls back for the entire sample.
```

## Verdicts (Claude; each checked against the code)

| finding | verdict | fix |
|---|---|---|
| c3 #1 P1 lock release-vs-registration race | accepted (a tiny but real window) | nested.lock: nested holders shared, the releasing holder exclusive; a job that blocked re-checks and takes the main lock |
| c3 #2 P1 refusal after CUDA context creation | accepted | check_features before cudaSetDeviceFlags / cudaSetDevice |
| c3 #3 P1 NVML query error does not fall back | accepted | each query falls back to nvidia-smi; test with a broken NVML |
| c3 #4 / #5 P1 a failed warm-up leaves speculation on | accepted | draft_k / lookup_k assigned after the warm-ups |
| c3 #6 P2 early-refused summary shows draft_tau null | accepted | the default is set right after Startup su |
| c3 #7 P2 set_lookup(INT_MIN) overflow | **refuted** | cdense_set_lookup rejects k outside -16..16 before any arithmetic |
| c3 #8 P2 NVML checks GPU 0 only | accepted | every device listed |
| c3 #9 P3 an inherited CARTHAGE_QGEMM2 makes the GEMM test vacuous | accepted | CARTHAGE_QGEMM* cleared from the base environment |
| c2 #1 P1 DT1F on NeoX prints no refusal | accepted (notice only; the NeoX path is exact) | refused("CARTHAGE_DT1F") in the NeoX branch |
| c2 #2 P2 DT1F splits the graph key on shapes its launcher refuses | accepted | dt1f_long (kv1_, !neox, head_dim 128, no softcap), as AS1's A11 rule |
| c2 #3 P2 graph.long_rows_key stale | accepted | the entry, its knobs and anchor updated |
| c2 #4 P2 DT1_BENCH_T=INT_MAX overflows max + 8 | accepted | contexts bounded to 1,048,576; test case |
| round 2 #1 P1 the stage-2 gates deleted | **refuted** | they moved unchanged to research/n5/predictions/q15.json (a new file outside the tracked diff), checked by queue 15's last step; the cells were never measured (E20: refused before any run), so nothing failed |
| round 2 #2 P2 a partial NVML failure mixes sources | accepted | the NVML telemetry queries memory directly: any failure sends the whole sample to the fallback |

Yield (E22): round 1 (c3 + c2) 13 raised / 12 accepted / 1 refuted; round 2 2 raised / 1 accepted / 1 refuted.
