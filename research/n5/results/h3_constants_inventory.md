# H3: tunable constants inventory (read-only sweep, 2026-11-04; agent-reported, unverified except where FIXES says so)

I've inventoried the tunable constants, read-only; nothing was edited, built or run. On/off env flags are already classified in `docs/KNOBS.md` / `tools/knob_registry.json`, so I list only env knobs that carry a value. I checked `dispatch.json`, `production_config.py`, `HWTUNE.md`, `hwtune.h` and the tuning entry before labelling anything IMPOSED.

Numerics column: **BI** = byte-identical, **RA** = reassociation, **PR** = precision, **neutral** = output-neutral (exact speculation or staging only).

## Findings first (candidate new FIXES.md rows)

1. **Served draft tau 0.4 is not set by any launcher in the tree.** The engine default is 0 (`native/engine_bpts.h:206`, `native/engine_bpts.cu:402-403`). Only tests set 0.4 (`tests/test_serve_gpu.py:275`, `tests/test_bpts_native.py:23`). `carthage-server --bpts` runs with tau 0 unless the caller exports it. The registry says "served 0.4" (`tools/knob_registry.json:366`). Speed only.
2. **`docs/HWTUNE.md:268-278` still records PIPELINE = 2 as shipped.** The default has been 0 since X5 (`native/engine_bpts.cu:380-387`, evidence `research/x5/results/lps_pipe_ab2.log`).
3. **`dispatch.json` entry `other.dense.dt1_parts` says byte_identical, marked "unverified".** The part count sets the merge order, which makes it RA, and `native/engine.h:192-196` says tier 2. The count comes from SM count × `cudaOccupancyMaxActiveBlocksPerMultiprocessor` (`kernels/carthage_decode_tiled.cu:355-372`). Those are stable inputs, but they include the compiled binary: a rebuild that changes register use can change P and therefore the tokens.
4. **The literal 16 is declared six separate times and must stay equal:**
   - `GEMV_MAXM` (`kernels/carthage_qlinear.cu:381`);
   - `PREFILL_GEMV_ROWS` (`native/engine_bpts.h:68`);
   - the PA1 refusal `M <= 16` (`kernels/carthage_attention.cu:662`) and the PA2 refusal (`kernels/carthage_prefill_flash.cu:290`);
   - `DT1R_MAX_ROWS` (`kernels/carthage_kv8.cuh:8`);
   - `MAXR` (`native/engine_bpts.cu:94`);
   - `2*GRAPH_MAX_ROWS` (`native/engine_forward.cu:776/795/819`).
   
   Changing one alone silently changes which kernel class a row takes. Only capi_dense reads the kernel's own value (`native/capi_dense.cpp:25`).
5. **Two 7B LO numerics modes:** the server default is 240 (`native/server_main.cpp:1594`), while `serve_plan` defaults and every preset use 120 (`tools/serve_plan.py:39-45`, `:159`). The same prompt gives different tokens with and without `--plan`. This is documented at `tools/serve_plan.py:19-20`, but it is still two certified modes.
6. **Doc drift:**
   - `native/bpts_main.cpp:22` comment says "default 0"; the code returns 240 (`:24`).
   - `kernels/carthage_qlinear.cu:1214` says "16 blocks on 16 SMs"; the GTX 1650 has 14.
7. **AS1 is default-on for 1.5B / 3B (G = 6 / 8) but was A/B'd only on Qwen3-0.6B (G = 2)** (dispatch `attn.fp16.as1` notes). Its 1024 threshold is inherited from O19 and has no crossover measurement.
8. **Transient-state check: no numerics-changing choice reads free VRAM or host load** in `native/` or `runtime/`.
   - `native/engine_bpts.cu:256-277` reads `cudaMemGetInfo` only for a stderr report.
   - The draft-graph limit (`native/engine_bpts.cu:745-770`) and `serve_plan --slots auto` (`tools/serve_plan.py:107-117`) do read live VRAM, but graph vs direct and the slot count are byte-identical per user (`bpts.draft.graph`, `bpts.batch.round`).
   - The live user count picks K (`native/capi_bpts.cpp:300`); speculation is exact, so that is speed only.

## IMPOSED (most performance-relevant first)

| Constant | file:line | Value | Controls | Origin / note | Numerics |
|---|---|---|---|---|---|
| `PREFILL_CHUNK` (7B) | `native/engine_bpts.h:67` | 256 | rows per 7B prefill chunk, cut at absolute multiples (CR1); plane rebuild ~84 ms + H2D ~138 ms paid per chunk | no sweep; registered as G21 (`research/n5/FIXES.md:136`) | RA (`bpts.prefill.chunking`) |
| `FRESH_CHUNK` / `max_rows` / prefill `chunk` | `native/capi_dense.cpp:24`, `native/engine.h:92,112-117` | 512 | dense prefill chunk; activation VRAM sized R = 512 (`native/engine_load.cu:612-626`) | "the certified session's chunk"; no sweep | RA (`chunking.dense.prefill_chunk`, detcheck 2.4M/2.4M logits differ) |
| `O19_MIN_POS` | `native/engine.h:207`; used at `native/engine_forward.cu:601` | 1024 | long_rows_ graph class: AS1 on, DT1 long parts, O19 | O19's threshold, PREREG_O19 not in this tree; AS1 measured active at 1K / 2K / 4K but never below (`reports/CLAUDE_DECODE_PROFILE.md:57-63`) | BI for AS1; RA for DT1 (parts change at the boundary; position-determined) |
| `GEMV_MAXM` | `kernels/carthage_qlinear.cu:381` (+ duplicates, finding 4) | 16 | GEMV vs GEMM crossover for a pass | no crossover A/B found | RA (`chunking.dense.row_class`) |
| `GRAPH_MAX_ROWS` | `native/engine_internal.h:223` | 8 | dense CUDA graphs only for ≤ 8 rows (9-16 run eager); logits buffers 2·8·vocab (`native/engine_load.cu:621,688`) | open as A8; ROADMAP S5(b) (`docs/ROADMAP.md:204`) | BI |
| `GEMV_KS`, `HB_GEMV_KS`, `B3_KS` | `kernels/carthage_qlinear.cu:380`, `kernels/carthage_qlinear_hb.cu:25`, `native/bpts.cu:19` | 8 | split-K slices per GEMV block | none | numerics-defining (split-K order); fixed per build |
| `ATT_WARPS` | `kernels/carthage_attention.cu:25` | 8 | warps per decode / prefill attention block (position stride + merge order); AS1 splits it | none | numerics-defining |
| `DT_BK`, `DT_NT` | `kernels/carthage_decode_tiled.cu:33` | 64, 256 | DT1 tile positions / threads | DT1 measured as a design (A13), tile not swept | RA (per-tile softmax) |
| `PA2_VEC`, `PA2_BK`, `PA2_WARPS` | `kernels/carthage_prefill_flash.cu:36-38` | 64, 64, 8 | PA2 query vectors / key tile / warps | PA2 measured as a whole (×1.14-2.60, `native/engine.h:152-154`), tiles not swept | RA |
| `DT1R_MAX_ROWS` | `kernels/carthage_kv8.cuh:8` | 16 | multi-row DT1 limit; scratch ×16 (`native/engine_load.cu:753-755`) | equals the verify limit by hand | BI (rows vs one-row DT1) |
| dt1 long cap / short factor | `native/engine_load.cu:751` / `:747` | 32 / 2 | caps inside the DERIVED part rule | short rule unmeasured for G = 6 / 8 | RA |
| `DG_CH`, `DATT_WARPS` | `native/bpts.cu:373`, `:306` | 256, 8 | 7B draft attention part size / warps | O18a measured as a design, chunk not swept | RA in drafts only → neutral |
| `CHAIN`, `RING`, `MAXR` | `native/engine_bpts.cu:97`, `:96`, `:94` | 32, 64, 16 | max draft steps; draft KV ring (needs ≥ 2K+2 = 32 at K 15); verify rows / slots; VRAM | bounds with headroom | neutral |
| `GRAPH_COOLDOWN` | `native/engine_bpts.cu:784` | 256 | chains before retrying a dropped draft graph | none | neutral |
| stream piece | `native/engine_bpts.cu:457` | 2 MiB | H2D piece size so small copies interleave | none | neutral |
| copy suffix max | `native/engine_bpts.cu:1060` | 32 | longest suffix match for copy drafts | none | neutral |
| `ARGMAX_P`; 64-row argmax buffers | `native/ops.cu:235`; `native/engine_load.cu:629`, `native/ops.cu:359` | 64 | two-stage argmax partitions | motivated by the old 1-block cost (~180 µs, `native/ops.cu:233-234`); 64 itself not swept | exact |
| norm / elementwise threads, grid cap | `kernels/carthage_norm.cu:36,121,168`; `kernels/carthage_qlinear.cu:331`; `native/ops.cu:342-354` | 256; 4096 blocks | RMSNorm reduction width; elementwise grids | none | norm: numerics-defining; elementwise: none |
| quantiser warps per block | `kernels/carthage_qlinear.cu:1194` | 4 | warp quantiser grid | none | BI |
| `PA_ROWS`; decode unroll U | `kernels/carthage_attention.cu:348`; `:500,677` | 8; 4 / 2 | PA1 row tile; decode prefetch | none | BI / fixed |
| `GER_TILE` | `native/bpts.cu:205` | 8 | GER chunk tile | none | BI |
| VRAM cap | `tools/hardware_profiles/gtx1650_i7-10750H.v2.json:101` (cap3600 file :101) | 3,400 MiB (3,600) | admission cap (`native/server_main.cpp:1810-1825`) | policy from `vram-watchdog.sh`, not derived from 4096 MiB − context | neutral |
| profile margin | same json `:103` | 20 MiB | BPTS check margin (`runtime/native_bpts.py:98`) | "legacy-policy cert_retest" | neutral |
| default `max_len` | `native/server_main.cpp:321`; `runtime/native_dense.py:151`; `native/engine_bpts.h:61` | 4096; 2048; 2048 | KV VRAM, and the KV8V=auto switch | none | PR via auto (stable config) |
| `warm_delay_ms` | `native/server_main.cpp:324` | 200 | H03 idle re-prefill delay | none | BI |
| dense lookup defaults | `native/capi_dense.cpp:68`, `:447`, `:468-474` | ngram 3; catch-up 16; want ≤ 15, match ≤ 16 | S6 lookup / draft catch-up | none | BI |
| Python reference engine | `runtime/engine.py:809`, `:163`, `:1441` | 400 MiB reserve; 8 graph tokens; chunk 512 | reference engine budget / graphs | none | — |
| `O19_CH`/`O19_W`, `VATT_PPW` | `kernels/carthage_attention.cu:933-934`, `:1068` | 64 / 4, 2 | opt-in research kernels | none | RA / BI |
| legacy qgemm tiles | `kernels/carthage_qlinear.cu:933-937` | 64 / 4 | `CARTHAGE_QGEMM2=0` A/B only | none | BI |

## MEASURED

| Constant | file:line | Value | Evidence | Numerics |
|---|---|---|---|---|
| `AS1_PARTS` | `native/engine.h:161` | 2 | P 2 vs 4: equal at 4K, P 2 better at 1K (`reports/CLAUDE_DECODE_PROFILE.md:47-65`); 0.6B only | BI |
| `KV8V_AUTO_MIN_LEN` | `native/engine.h:174` | 2048 | KV8V −1.8% < 1K, wins from 2K (`reports/CLAUDE_DECODE_PROFILE.md:460-480`); 0.6B only, scoped by `runtime/production_config.py:47` | PR, keyed on max_len (stable) |
| LO cache | `native/server_main.cpp:1594`, `native/bpts_main.cpp:24`, `runtime/native_bpts.py:123` | 240 MB | R7b(3) sweep 240 / 350 / 460, certificate pins 240 (`docs/HWTUNE.md:159-170`) | RA (cached layers round on the GPU) |
| plan LO / presets | `tools/serve_plan.py:39-45`, `:159` | 120 MB; slots × len presets | x5 presets, `trace_replay` (`tools/serve_plan.py:19-20`) | RA (finding 5) |
| 7B K | `native/server_main.cpp:1592`, `native/capi_bpts.cpp:33` | 3 | R7b(2) K sweep K3 23.51 tok/s (`docs/HWTUNE.md:254-262`) | neutral |
| draft tau | `native/engine_bpts.h:206` (default 0) | served 0.4 | TAU30 ×1.048 (`docs/HWTUNE.md:263-267`) | neutral (finding 1) |
| PIPELINE | `native/engine_bpts.h:200`, `native/engine_bpts.cu:380-387` | 0 | depth 2 −1.6% (`research/x5/results/lps_pipe_ab2.log`) | neutral |
| `kpol` | `native/capi_bpts.cpp:54` | {3, 1, 1, 0} | "step-0 grid" (`research/x5/PLAN.md:1375`) | neutral |
| COPY_DRAFT / COPY_MIN | `native/engine_bpts.h:211` | 3 / 2 | KC3 L2 table (`research/x5/PLAN.md:1126-1145`) | neutral |
| `GRAPH_MIB` | `native/engine_bpts.cu:737`, `tools/vram_model_bpts.py:43` | 4.0 MiB | `post_load_growth_r2.jsonl` | neutral |
| VRAM reserve | `native/server_main.cpp:1599`, `tools/serve_plan.py:153` | 16 MiB | 12 MiB max growth over 8 configs + 4 MiB granule (`results/vram_admission_calib.jsonl`) | neutral |
| plan margin | `tools/serve_plan.py:152` | 8 MiB | largest model miss 6.1 MiB (`tools/serve_plan.py:12-13`) | neutral |
| `CONTEXT_MIB` / `ENGINE_INIT_MIB` | `tools/vram_model_bpts.py:40-41` | 53.9 / 14.0 | probe on this GPU / driver; not a profile record (portability gap, `docs/HWTUNE.md:216`) | neutral |
| OMP threads / wait | `tools/hardware_profiles/tuning/53bf983e51b40656.json` | 10, ACTIVE | PREREG_OMP1R / OMP2, keyed entry | neutral: each thread owns whole output columns (`native/cpu_residual.cpp:49-50`) |
| gemv3 exact templates | `native/bpts.cu:109-113` | 1..8, else 16 | M = 5 in the 8-row template was 2× slower | fixed |
| qgemm2 128×64 + T64 remainder | `kernels/carthage_qlinear.cu:1050,1243-1256` | 128 / 64 rows | PF2 ~1.9×; X5 PF-T64 | RA vs GEMV; T64 BI |
| NC4 for 4 < M ≤ 8 | `kernels/carthage_qlinear.cu:1210-1212` | NC 4 | 191 → 167 µs (opt-in `CARTHAGE_GEMV=4`) | BI |
| O19 G ≥ 4 refusal | `kernels/carthage_attention.cu:1043-1044` | G ≥ 4 | ×0.98 at G = 2 | — |
| CS2 carveout | `kernels/carthage_carveout.cuh:1-5` | max shared | +0.3-0.5% decode | BI |
| EC1 reuse alignment | `native/capi_dense.cpp:318`, `native/server_main.cpp:1880` | 64 / 512 | validation record (512 fallback) | BI |

## DERIVED

| Constant | file:line | Formula | Numerics |
|---|---|---|---|
| `dt1_parts_long_` | `native/engine_load.cu:749-751` (placeholder 8 at `native/engine.h:197`) | min(32, max(1, bps)·SMs/KVH), bps from cudaOccupancy (`kernels/carthage_decode_tiled.cu:355-372`); A13 confirmed P 7 best | RA (finding 3) |
| `dt1_parts_short_` | `native/engine_load.cu:747` | max(1, SMs/(2·KVH)) | RA |
| NC1 columns-per-thread rule | `kernels/carthage_qlinear.cu:1219,1280,1374,878` | nc = 1 if M ≤ 2 and ⌈N/64⌉ < 2·SMs (`checked_device_sms`, :29-35); factor 2 imposed | BI |
| TRI1 / ORF1 gates | `kernels/carthage_qlinear.cu:1417,1564`; `:875` | width vs 2·SMs | BI |
| OMP L0 | `native/hwtune.h:25-52`, `tools/hwprofile/tuning.py:62-67` | allowed CPUs − one core's siblings | neutral |
| PA2 rows per block | `kernels/carthage_prefill_flash.cu:21-23` | RB = ⌊64/G⌋ | RA (fixed per model) |
| Tmax-sized grids / scratch | `kernels/carthage_attention.cu:1036`; `native/bpts.cu:502`; `native/engine_load.cu:753` | ⌈Tmax/64⌉, ⌈Tmax/256⌉, dt1 scratch | — |
| 7B streamed-layer spacing | `native/engine_bpts.cu:432-436` | evenly spaced over the uncached layers | BI with GER |
| KV / activation VRAM | `native/engine_load.cu:561-626` | slots × max_len × KVH·D × bytes | — |
| serve_plan auto slots | `tools/serve_plan.py:107-117` | VRAM model vs cap − idle − reserve − margin (reads live idle VRAM) | neutral |
| draft-graph limit | `native/server_main.cpp:1870`, `native/engine_bpts.cu:745-770` | live device used + 4 MiB ≤ cap | BI |

## Correctness bounds (not tunable)

- **Head dims and shapes:**
  - D = 128 for DT1 / AS1 / O19 / ATT_QFUSE (`kernels/carthage_decode_tiled.cu:33`, `kernels/carthage_attention.cu:722,856`);
  - the `kHeadDims` set (`native/engine_load.cu:170`) and `ATT_MAX_D` 256 (`kernels/carthage_attention.cu:26`).
- **Instantiated G sets:**
  - DT1 {1,2,4,6,7,8} (`kernels/carthage_decode_tiled.cu:366`);
  - the draft GQA list (`native/bpts.cu:510`);
  - PA2 G ≤ 64 (`kernels/carthage_prefill_flash.cu:290`);
  - AS1 parts ∈ {2, 4} (`kernels/carthage_attention.cu:858-863`).
- **Template instantiations:** GEMV MM {1,2,4,8,16} × NC {1,2,4} (`kernels/carthage_qlinear.cu:1223-1231`); GER MR 8 / 16 (`native/bpts.cu:262`).
- **Formats:**
  - `QCHUNK` 64, declared four times (`kernels/carthage_qlinear.cu:24`, `kernels/carthage_quant_chunk.cuh:18`, `native/bpts.cu:20`, `kernels/carthage_qlinear_hb.cu:24`);
  - `KV8_GROUP` 32 (`kernels/carthage_kv8.cuh:6`, PR format);
  - group % 64 and BPTS group 128 (`native/engine_load.cu:251`, `native/engine_bpts.cu:236`);
  - 256-B alignment (`native/engine_load.cu:34,180`).
- **Kernel-specific:** ORF1 N = 1024 / W4 (`kernels/carthage_qlinear.cu:875`); BPTS H / I % 128 (`native/engine_bpts.cu:200`); warp size 32.

## Frozen scope (MoE / MLA)

| Item | Location | Origin |
|---|---|---|
| `MOE_ROWS` 16 | `native/engine_internal.h:224` | — |
| `moe_batch_min_` 48 | `native/engine.h:311` | unmeasured, RA (`docs/HWTUNE.md:312-316`) |
| `ring_n_` 32 | `native/engine.h:315` | no measured gain, ~148 MiB (`docs/HWTUNE.md:317-321`) |
| `EXPERT_GPU_MB` | `native/capi_dense.cpp:45-49`, `native/carthage_native.cpp:35` | — |
| NE1 placement file | — | measured (`docs/HWTUNE.md` SCP2C) |
| CPU-expert threads = procs/2 | `kernels/cpu_moe.cpp:274` | measured 6 vs 12 (`kernels/cpu_moe.h:40-41`) |
| Expert host block 2 MiB alignment | `native/engine_load.cu:527` | — |
| Python MoE budget 400 MiB | `runtime/engine.py:668` | — |
| O20 MLA long attention; `MLA_NORM_EPS` | `native/engine.h:208-210`; `native/engine_internal.h:225` | — |

The legacy PyTorch extension kernels (`kernels/carthage_dp4a_*`, `kernels/w3c_gemv.cu`, `kernels/carthage_qlinear_ops.cpp`) are reference only (`dispatch.json` entries `other.dp4a_ext`, `other.w3c_gemv`); I did not inventory them.
