# G326 / G328: the 7B's CPU residual, DRAM-bound or compute-bound? (2026-11-13)

Bench: `build/residual_bench` (tools/hwprofile/residual_bench.cpp) links the engine's own kernel object
(`build/cpu_residual_pic.o`, native/cpu_residual.cpp) and runs it on random planes of the 7B's shapes:
- `pass`: one verify pass, 20 uncached layers x qkv 4608x3584 / o 3584x3584 / gate-up 37888x3584 / down 3584x18944,
  every plane distinct: 583 MB of planes + 73 MB of fp16 scales = 656 MB streamed from DRAM (as in decode);
- `cache`: the qkv plane (2.3 MB) again and again (each thread's share sits in its L2): the kernel's compute ceiling.
- `check`: exactness vs a scalar reference at M 1..16 on two shapes: 0 mismatches; a nibble-swapped mutant of the
  reference gives 21,757 (the check detects layout errors).
Counters: `tools/perf_stat.py` (G328). Run: `run.sh` under the measuring lock, quiet host (load 0.3-1.3, `log`).
OMP_WAIT_POLICY=ACTIVE as served.

## Result [measured; medians; GB/s = plane + scale bytes / time]
| threads | M | pass ms | pass GB/s | cache GB/s | IPC pass / cache |
|---|---|---|---|---|---|
| 10 (served) | 1 | 38.0 | 17.2 | 50.2 | 1.31 / 1.51 |
| 10 (served) | **4** | **42.9** | 15.3 | **17.8** | 1.94 / 1.62 |
| 10 (served) | 8 | 82.1 | 8.0 | 8.3 | 1.90 / 1.66 |
| 6 | 4 | 40.7 | 16.1 | 19.7 | 2.54 / 3.00 |
| 12 | 4 | 45.7 | 14.4 | 19.3 | 1.64 / 1.45 |
| 1 | 4 | 153.3 | 4.3 | 4.8 | 2.99 / 3.24 |

dTLB page walks 0.4% of cycles in the pass (G327's measured order), LLC miss rate 25% at M 4 vs 69% at M 1.

## Predicted vs measured
- Prediction [calc]: the pass at the DRAM floor, 656 MB / 18.7-21.2 GB/s = 31-35 ms. **Measured 42.9 ms at M 4
  (+23-38%): a model bug.** The bench reproduces the engine (G213's traced residual 43.8 ms per pass).
- The bug: the model took the kernel as DRAM-bound at every row count. It is DRAM-bound at M 1 only (cache 50 GB/s
  vs DRAM 17 GB/s). At M 4 (K3's verify) the cache-resident run is barely faster than the DRAM pass (17.8 vs 15.3
  GB/s at 10 threads, 19.7 vs 16.1 at 6): the per-row table lookups (cost linear in M: 0.046 / 0.131 / 0.280 ms per
  qkv call at M 1 / 4 / 8) bound it, and DRAM adds only ~15%.

## Consequences
1. **G326 (a second RAM module): the +27% decode prediction is withdrawn.** With unlimited bandwidth the M 4 pass
   falls at most to its compute floor, 656 MB / 19.7 GB/s = 33 ms at 6 threads (from 42.9 at 10): -10 ms per verify,
   ~-11% of the 88.5 ms mean pass, so **decode +5-12%** [calc from measured, upper bound], not +27%. Recommendation
   to the user changes: not worth buying for decode; still relevant for the MoE step's CPU experts if they run at
   M 1 (DRAM-bound there), to be measured with that plan (G330).
2. **G213's statement that the residual sits at its DDR4 floor is corrected:** it is compute-bound at M 4.
3. **New lever (FIXES G346):** the residual at 6 threads (physical cores) instead of 10: 42.9 -> 40.7 ms on the
   bench (-5%), ~-2 ms per verify pass [measured on the bench; the engine's team size is shared with other work and
   needs its own A/B]. The larger lever is the kernel's per-row work (the cost grows linearly in M).

## Reviews
Codex, 5 rounds on the bench and the wrapper (`codex_r1.txt`..`codex_r5.txt`): r1 unsupported perf events probed and
reported null, the check extended to the real 7B shapes (block edges, the last column, every k: 0 mismatches), hybrid-PMU
rows summed; r2 no usable counter runs the command alone, real-perf tests skip without access; r3 a missing perf
binary, a probe needing a counted value; r4 / r5 the pid mode without perf (time.sleep, a missing process fails). All
fixed with tests (tests/test_perf_stat.py, 8). The timings above ran before r1's fixes; none of them changes what the
bench times (r1 #2 extended the check only).
