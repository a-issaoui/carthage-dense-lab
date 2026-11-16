# Expert-cache policies on predicted ms per decoded token (N5 G451), 2026-11-15, CPU only

## How NE1 promotes (native/engine_moe.cu, engine.h:482)
- One-row (decode) calls only. `hg1_flush` runs the layer's CPU experts, then `ne1_plan`: each pick's count += 1; the
  call's missed picks, highest count first, each replace the least-counted block over the whole cache if their count
  beats it by `ne1_margin_` (default **3**, not 1; halve all counts every 128 tokens). No per-token budget: at most k = 8
  per call. `ne1_apply` queues each upload (2,506,752 B, pinned host) on the compute stream after the flag release,
  i.e. before the next layer's `hg1_ev_` record, which the CPU waits on: uploads are serial on the critical path.
- The qg run (results/n32/qg, `CARTHAGE_EXPERT_GPU_MB=1712` = 716 blocks, no `CARTHAGE_NE1_MARGIN`) ran margin 3: the
  replay at margin 3 gives its 88,974 hits and 2,078 uploads exactly; margin 1 (G451's comparison) gives 91,132 / 4,110.

## Model (`cost_replay.py`, `cost.json`)
ms_j = `moe.seconds(moe.decode_token(s, hit_j, n1_j), fixed=True)` + uploads_j x raw / pcie_gbs, per decoded token j:
a miss reads its block on the CPU at dram_gbs 17.37 GB/s = 0.144 ms [measured rate, results/n32/qa; G376 ~0.14 ms];
a hit is read on the GPU at 160 GB/s, overlapped; n1_j = calls whose layer holds a block (NE1 launches, sync, D2H); an
upload = 2.51 MB / 6.32 GB/s = 0.397 ms [calc on the measured PCIe rate; G376 ~0.4 ms]. Every policy starts from a full
cache at load (adaptive and global LRU: the engine's last-layers placement; per-layer LRU: experts 0..c-1 of each layer).
LRU promotes every miss (`lru`, `lru_pl`) or at most 8 a token (`_b8`; 2 and 4 in cost.json, no better).

## Results [calc], mean ms per token (decode pick hit %)
| policy           | qg 716       | qg 823       | qg 1,021     | qb/qc rows, 716-1,021 (ms)   |
|------------------|--------------|--------------|--------------|------------------------------|
| adaptive m3 (engine) | **41.32** (45.3) | **39.52** (48.8) | **36.71** (54.4) | 37.2-43.9            |
| adaptive m4      | 41.34 (44.9) | 39.52 (48.3) | 36.70 (53.8) | 37.4-44.0 (+/-0.3% of m3)    |
| adaptive m2      | 41.46 (45.9) | 39.71 (49.4) | 36.92 (55.0) | 37.2-44.1 (-0.1..+0.5%)      |
| adaptive m1      | 42.30 (46.4) | 40.60 (50.0) | 37.96 (55.8) | 37.9-46.0 (+1.4..+5.6%)      |
| global LRU       | 116.95 (48.2)| 107.38 (52.8)| 92.71 (59.9) | 88.8-119.1, 147-203 uploads/token |
| per-layer LRU    | 114.25 (49.5)| 102.44 (55.2)| 89.64 (61.4) | 86.2-117.1, 142-199 uploads/token |
| global LRU b8    | 53.22 (23.4) | 51.77 (26.2) | 49.03 (31.4) | 49.4-53.9                    |
| per-layer LRU b8 | 62.31 (10.3) | 60.89 (12.9) | 58.65 (16.9) | 58.6-61.9                    |

**Winner: the engine's adaptive policy as it is (margin 3; margin 4 ties within 0.3%).** Per-layer LRU, the G451
candidate, is 2.2-2.7x slower (+47 to +74 ms a token [calc]): it uploads every miss (~150-200 a token x 0.397 ms), and a
block pays for its upload only after ~2.75 hits (0.397 / 0.144), which LRU's short residencies do not reach. A budget
removes the uploads but starves later layers of promotions (hit 10-31%). Margin 2 (G359's open question) serves
0.5-1.4 points more but costs 0.1-0.5% more time on 10 of 12 cases: keep 3. Predicted gain of any change: none (<= 0.3%).
The LRU hit rates differ from README.md's by a few tenths: warm start here, and a call's hits are refreshed before its
own promotions (the engine never evicts a block its current call uses).

## Model check (qg, 716 blocks, 511 tokens, per token predicted vs measured)
| run        | pred mean / median | measured mean / median | error        |
|------------|--------------------|------------------------|--------------|
| all-CPU    | 61.67 / 61.67      | 62.17 / 61.71          | -0.8% / -0.1% |
| static     | 55.67 / 55.57      | 56.38 / 56.11          | -1.2% / -1.0% |
| adaptive   | 41.32 / 41.19      | 40.10 / 39.74          | +3.0% / +3.6% |
Within 15%: the model holds. Least-squares fit of the measured adaptive per-token ms [measured, r2 0.96]: 0.399 ms an
upload (model 0.397), 0.131 ms a miss (model 0.144), 11.1 ms fixed: the uploads are fully on the critical path,
contradicting G359's "[estimate] the uploads run while the CPU computes the next layer"; G359's model-vs-median match
came from the median token having few uploads. The model's 9% high per-miss cost is offset by a low fixed term.
