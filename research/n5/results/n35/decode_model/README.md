# N35: KAT decode-rate model before the native engine (G490 / G455 follow-up)

`python3 -B research/n5/results/n35/decode_model/q35_decode_model.py` -> `decode_model.json` (CPU only, about 4 minutes,
one core). Inputs: `../route/routes.npz`, `tools/carthage_cost/moe.py` (rates, expert layout), `tools/moe_route_stats.py`
(the engine's adaptive policy), `../route/q35_route_stats.py` (LRU, Belady). No GPU run; nothing here is a measurement of KAT's speed.

## Model (ms per decoded token)
`t = resident bytes / R_res + max(missed expert bytes / R_cpu, resident expert bytes / R_vram) + 66 us x layers with a block`
- This is the 30B engine's real decode path (native/engine_moe.cu: a miss is computed on the CPU from host RAM, a hit on
  the GPU beside it; the adaptive policy uploads a few blocks per token behind the token). A miss is never copied on demand.
- R_cpu 17.37 GB/s, R_pcie 6.32 GB/s [measured, 30B, results/n32/qa via moe.py]; R_vram 159.9 GB/s [calc];
  R_res 125.5 GB/s [calc, fitted below]; 66 us [estimate, moe.py's launch and sync costs].
- KAT [calc]: expert 1,671,168 B (the 30B's stored layout: weights 1,572,864 + fp16 scales and offsets), 534.8 MB routed
  per token; resident 1,021 MiB (W4 head, 1,069 blocks) or 1,263.8 MiB (W8 head, 917 blocks) + 2 x 62.8 MiB state + KV at
  context 4,096 [estimate]. The block counts are the plan's (2026-11-16_q36_kat_engine_family.md:66-67), not recomputed:
  the VRAM tool needs a .cbin header and has no DeltaNet terms yet (G436).

## Calibration on the 30B [measured ms from results/n32/qg and qb queue.log; hits from FIXES G359 / G354]
| point | hit | measured ms | predicted ms | miss |
|---|---|---|---|---|
| all-CPU (fit: fixes R_res) | 0 | 61.7 / 61.5 | 61.7 | 0 / +0.3% |
| static 716 blocks | 11.5% | 56.1 | 55.73 | -0.7% |
| static 793 blocks | 12.9% | 55.9 | 55.02 | -1.6% |
| trace placement 793 blocks | 19.7% | 51.4 | 53.97 | +5.0% |
| adaptive 716 blocks | 45.3% | 39.7 (25.2 tok/s) | 39.78 (25.1 tok/s) | +0.2% |

Within 15%, no recalibration. Limits: one model, one expert shape, bare 128-512-token runs at short context; the same
points tuned moe.py, so this is a consistency check more than an independent test. No served run records its hit rate
(G366 b): served decode (22.5-23.7 tok/s) is carried as a ratio to bare, 0.89-0.94 [measured, 30B].

## KAT predictions [calc], bare tok/s (served estimate = x 0.89-0.94)
Hit rates [measured on routes.npz, session replay, over the 4,447 generated tokens] at 1,069 blocks: LRU 45.9%,
Belady 71.1%, the engine's adaptive policy (margin 3) 43.6% with 3.0 uploads per token.

| option, 1,069 blocks, W4 head, 8 experts | hit | ms | tok/s | vs llama.cpp 18.92 (served) |
|---|---|---|---|---|
| (a) copy every miss over PCIe, LRU | 45.9% | 60.8 | 16.5 | 0.78-0.82x |
| (a) same, Belady (next use) | 71.1% | 39.5 | 25.3 | 1.19-1.26x |
| (b) all experts on the CPU | 0 | 41.0 | 24.4 | 1.15-1.21x |
| (b) CPU misses, adaptive cache (the engine as it is) | 43.6% | 30.3 | **33.1** | **1.56-1.64x** |
| (c) CPU misses + next-use oracle, 32 uploads per token, uploads charged to DRAM | 67.2% | 26.0 | 38.5 | 1.81-1.91x |
| (c) same, uploads free of DRAM contention | 71.3% | 21.8 | 46.0 | 2.16-2.29x |
| (b) adaptive with the converter's default W8 head, 917 blocks | 40.3% | 33.3 | 30.0 | 1.41-1.49x |

Token split of the central row: CPU experts 17.4 ms (57%), resident 10.2 ms (34%), per-layer cache overhead 2.7 ms (9%).

Sensitivity of the central row (b, adaptive), tok/s at hit -5 / 0 / +5 points:
| blocks | 8 experts | 7 experts |
|---|---|---|
| 512 | 27.6 / 28.8 / 30.1 | 30.4 / 31.7 / 33.1 |
| 1,069 | 31.5 / 33.1 / 34.8 | 34.6 / 36.3 / 38.1 |
| 2,048 | 37.5 / 39.8 / 42.4 | 40.9 / 43.2 / 45.9 |

R_cpu 14.09 / 15.2 / 20.0 GB/s: 29.2 / 30.6 / 35.7. R_res x0.7 / x1.3: 28.9 / 35.8. Context 1,024 / 24,576: 33.6 / 29.8.
The other options' sensitivities are in the JSON.

## Verdict
The native engine is predicted at 33 tok/s bare, 29.5-31 served [calc], 1.56-1.64x llama.cpp's 18.92 [measured, n34a]; with
the default W8 head 30 bare, 27-28 served. The plan's 32-34 [estimate] is about one to three tok/s high as a served
figure, not wrong in kind: the flat routing costs little against the 30B because the 30B's cache also hit only 45.3%.
Copying misses on demand (a) loses to llama.cpp under LRU; PCIe at 6.32 GB/s is slower than computing the miss on the CPU.

## Levers [calc, assumptions in the JSON labels]
- Next-use eviction: at most +16% (uploads contend for DRAM) to +39% (they do not); with 16 uploads per token and a
  lookahead of 4 / 16 / 64 tokens: 33.6 / 35.0 / 36.9 tok/s. A draft model supplies tokens, not KAT's routing of them.
- 7 experts: +9.7% (36.3 tok/s; llama.cpp measured +8-10%, G464). Tier precision.
- W4 head: +10% (fewer resident bytes and 152 more blocks).
- Copy-run verify of K rows: distinct blocks over 2 / 4 / 8 / 16 / 32 generated tokens 554 / 949 / 1,579 / 2,459 / 3,602 of
  640 / 1,280 / 2,560 / 5,120 / 10,240 picks [measured]; fully accepted passes x1.75 / 2.18 / 2.75 at K = 4 / 8 / 16 on the
  copied runs, decode x1.25 / 1.33 / 1.42 at 46% of output copied (G460); at 50% acceptance x0.94 / 1.04 / 1.14.
- Largest single term: missed expert bytes on the CPU (57%). Cache size moves it most (512 -> 2,048 blocks: 28.8 -> 39.8).

## Assumptions that threaten the conclusion, and the cheapest check
1. R_cpu 17.37 GB/s holds for a 1.67 MB expert (it is one figure per model, G362; 14.09 gives 29.2 tok/s). Check:
   `cpuexp` on synthetic 2048 x 512 experts, 1 row, 320 experts, a few minutes of CPU.
2. R_res 125.5 GB/s carries to kernels that do not exist (DeltaNet, D = 256 attention on the generic path, G433); +-30% is
   28.9-35.8 tok/s. Check: the per-launch cost of one DeltaNet layer in the cost model (G436), then the first native layer timed.
3. The adaptive hit rate (43.6%) comes from 3 tasks of one run, fp32 routing, and counts prefill rows as one-row calls
   (the engine adapts on decode rows only). Check: 10+ tasks (G490) and a replay that skips batched rows.
4. 1,069 blocks rests on a 300 MiB scratch estimate (G436). Check: the VRAM model with layer types on the converted header.
5. Uploads beside CPU experts cost nothing (true on the 30B at 4 uploads per token; unknown at 30+). Check: a host
   microbench, CPU expert rate with a concurrent pinned copy stream.
6. Served / bare 0.89-0.94 is the 30B's. Check: the hit counter in /metrics (G366 b) on the first served run.
7. The multi-row verify class that keeps cache hits is not built (G356 c), and llama.cpp's batch curve fell 49% short of
   the union model (G460). Check: the 16-row CPU replay on KAT's routing before any speculative work.
