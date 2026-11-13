# G288: qgemm2's shared A tile without bank conflicts (2026-11-13)

Plan: `research/n5/plans/2026-11-13_g288_qgemm2_swizzle.md` (Codex plan review `codex_plan.txt`). Change: in
kernels/carthage_gemv_body.cuh `qgemm2_body`, each group of 4 k-rows of the A tile starts 8 words later
(`qgemm2_sa<PA>(k, r) = k PA + 8 (k >> 2) + r`), so a warp's scalar A stores reach four disjoint 8-bank sets.

## Measured (ncu 2026.1 on layer 0's 7 qgemm2 launches of one 256-row 7B prefill chunk, --clock-control none; `ncu.sh`)
| | before | XOR swizzle (rejected) | additive offset (kept) |
|---|---|---|---|
| store bank conflicts, gate (grid 296 x 2) | 2,251,303 | 0 | 141,647 |
| MIO-throttle stall per issue | 1.52 | 0.13 | 0.86 |
| registers / resident blocks per SM | 128 / 2 | **130 / 1** | 128 / 2 |
| gate launch | 4.798 ms | 5.570 ms (+16%) | 4.707 ms (-1.9%) |
| 7 launches | 16.57 ms | - | 16.29 ms (-1.7%) |

- Exactness: test_qgemm_eq's 108 hashes equal the frozen pre-change qgemm2 hashes (`before_hashes.txt`,
  `after2_hashes.txt`), tests/test_qgemm_eq.py (qgemm2 == the legacy kernel) and tests/test_hb_exact.py (the
  HighBit codec, same body) pass; the 4,096 A/B outputs are byte-identical in all 5 rounds.
- Prefill A/B (`ab.sh`, one 4,096-id window = 4,080 prefilled rows, 5 interleaved rounds): paired after - before
  +0.1, -0.2, -0.1, -0.2, -0.1 s on 17.2 s: **median -0.1 s (-0.6%)** (the timer's resolution is 0.1 s).

## Predicted vs measured
- Count [calc]: shared store instructions per gate launch 592 blocks x 56 steps x (64 A + 8 B) = 2,386,944, measured
  2,386,944 (exact); A-store conflicts 2,121,728 of the 2,251,303 measured, residual 129,575 (the B stores) predicted
  to stay: measured 141,647 after (+9%, within 15%).
- Time: bound <= 15% of qgemm2 held; the point estimate 3-5% of qgemm2 missed (measured 1.7%): the freed MIO stalls
  were mostly hidden behind the dp4a issue (issue active 53.0 -> 53.9%). Recalibrated: the conflict cost ~1.7% of
  qgemm2 at M 256. TTFT: calc -1.7% x 47% (qgemm2's share of fp16 prefill, q63) = -0.8%, measured -0.6%.
- The first attempt (XOR on bits 3-4 of the column) removed every conflict but needed 2 more registers (the XOR
  cannot fold into the load's immediate offset), crossed 128 and lost the second resident block: +16%. Model bug of
  the plan (registers not predicted), found by the ncu row and fixed by the additive layout.
- VRAM, DRAM bytes, launches, dispatch: unchanged (shared memory +96 B per buffer, 25,280 B per block).
