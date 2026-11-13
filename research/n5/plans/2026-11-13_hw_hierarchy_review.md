# Review: the user's CPU / GPU / RAM / VRAM / NVMe performance-engineering document (2026-11-13)

The user asked for a deep read of an outside performance-engineering survey and for every useful item to go into the
speed plan. Each technique was checked against the code and the register (`tools/fixes_index.py`) and against this
host's measured limits (docs/MACHINE_CONFIG.md; G205 / G213 traces; the TTFT plan's q63 trace). Result: most of the
survey is already in Carthage or registered. Four items are new, and one of them is the largest decode lever on this
machine. They are registered as FIXES G326-G330 in the first commit after queue 66; this file is the evidence.

## Where the 7B's time goes today (the ranking basis)
- Prefill: GPU-bound, 99.8% busy. qgemm2 47%, attention 40% (PA2 after G274), rebuild_w4 10% [measured, q63 nsys].
  PCIe and CPU are off the critical path.
- Decode: 33.12 tok/s, K3 [measured, G205]. A plane pass = draft 51.1 ms (GPU-bound) + verify 60.8 ms. In the verify,
  the **CPU low-plane residual (43.8 ms) is the critical path** and sits at its DDR4 floor (37-39 of 43.8 ms, G213).
- Host RAM: **one 32 GiB DDR4-2933 DIMM, single channel, 18.7-21.2 GB/s measured** (MACHINE_CONFIG.md:14).

## New items
| id | item | prediction | tier | size |
|---|---|---|---|---|
| G326 | **Dual-channel RAM (a hardware action by the user, not code):** a second matching DDR4-2933 SODIMM in the empty slot (the DIMM sits in "Bottom-Slot 2"; the slot count needs `dmidecode -t 17`, read by the user). Roughly doubles host bandwidth to ~37-40 GB/s [calc: 2 x the measured 18.7-21.2]. | 7B verify: the residual drops from ~44 to ~22-25 ms, so the verify becomes GPU-bound (~34 ms busy) [calc]. Plane pass 112 -> ~87-90 ms, decode **33 -> ~40-42 tok/s (+20-28%)** [calc]. MoE (Qwen3-Coder-30B-A3B): the CPU-resident experts are host-bandwidth-bound, so up to ~2x on that share [calc]. Prefill: none. | byte_identical (same arithmetic) | user purchase; re-measure with build/membw + the G205 trace |
| G327 | **The 7B's host tensors are 33% on huge pages:** `host_` is a `std::vector` (engine_bpts.h:174, resized at engine_bpts.cu:578), neither 2 MB-aligned nor madvised. The live engine maps 1.96 GB anonymous memory with 639 MB AnonHugePages [measured, /proc/PID/smaps, queue 66's session process]. The dense loader already does it right (posix_memalign 2 MB + MADV_HUGEPAGE, carthage_native.cpp:1250-1253). Also `resize` zero-fills 1.96 GB before the memcpy overwrites it (a second write pass at load). | Residual: 0-4% fewer cycles from fewer dTLB walks on an ~850 MB per-pass stream [estimate: unmeasured; the counters decide]. Load: -1 pass over 1.96 GB (~0.1-0.2 s) [calc at ~10-20 GB/s]. | byte_identical (no arithmetic change) | S: one aligned allocator, shared with the dense loader (one implementation) |
| G328 | **No CPU-side counter trace:** hierarchical tracing stops at nsys / ncu on the GPU. The CPU residual, the critical path of decode, has no cycles / IPC / LLC-miss / dTLB-miss record. `perf` is not installed. | Enables G327's measurement and drills down any residual miss. | n/a (tooling) | S. **Installed 2026-11-13** on the user's instruction: perf-6.12.0-211.47.1.el10_2, matching the running kernel. It came alone, with no kernel or driver package; the nvidia dnf plugin was skipped for this one install because it filters out every perf build except the 55.9.1 kernel's. Counters work (cycles, instructions, dTLB / LLC misses; perf_event_paranoid -1). Left: a `perf stat` wrapper around the residual microbench, and a perf row at a decode trace's CPU level. |
| G329 | **Hardware-gated features absent on sm_75, recorded for the portable port:** `cp.async` / `cuda::pipeline` hardware async copies, L2 persistence (`accessPolicyWindow`), `__reduce_add_sync` (all sm_80+), TMA (sm_90+), Tensor Cores (not on TU117). The survey lists cp.async for Turing; that is wrong. | None here. On Ampere+, qgemm2's double buffer and PA2's K / V tiles are the first users: dispatch.json entries keyed by cc, with the sm_75 path as the fallback. | per kernel | idea (portable-for-new-hardware) |
| G330 | **MoE cost-model input:** the MoE plan must take the host bandwidth (18.7-21.2 GB/s single channel) as the ceiling for CPU-resident experts, and G326's dual channel as the scenario. | Ceiling for the CPU share = active CPU expert bytes per token / 20 GB/s [calc template; numbers when the MoE plan is written]. | n/a | XS (a plan input) |

## Already in Carthage or registered (no new row)
| survey item | Carthage status |
|---|---|
| AVX2 / SIMD quantised CPU kernels, fused unpack-and-accumulate | done: cpu_residual.cpp, a pshufb split-nibble LUT kernel on the 1-bit plane, at its DDR4 floor (G213). No headroom without more bandwidth (G326). |
| Software prefetch, non-temporal loads, cache blocking, SoA | no lever: the residual streams a 1-bit plane once per pass at ~90% of measured DRAM bandwidth. Blocking needs reuse, and there is none. |
| Thread pool, affinity, false sharing | OpenMP persistent team, OMP_WAIT_POLICY measured (TTFT plan step 0.3, F5). |
| Pinned memory, async H2D, double buffering | done: cudaHostRegister of the host tensors (engine_bpts.cu:777), PF-OV overlaps the low-plane copies (7.4 s hidden at 13.5k). |
| Memory pools, cudaMallocAsync | no lever: the engines allocate once at load (VRAM model: tools/vram_model_bpts.py); no per-request allocation. |
| Coalescing, shared-memory tiling, bank conflicts, occupancy, register spills | G288 (qgemm2 MIO / bank conflicts), G290 (PA2 occupancy), G161, G27, A17, D18b. |
| Kernel fusion | G18 (7B norm + quantiser), A10, A15, A16, lever 2 of the TTFT plan (rebuild fused into qgemm2, G289). |
| CUDA Graphs | done: the draft runs graph steps (G205); dense graphs (A8 limits). |
| DP4A / integer dot products | done: qgemm2 is dp4a W4 x A8. dp4a Q.K^T is a precision tier (G190), listed but blocked by the exact rule. |
| FlashAttention / online softmax | done: PA2 (G274 makes it the fp16 default if queue 66 passes). |
| KV cache: quantisation, GQA, prefix caching | KV8V measured and rejected (G266); prefix reuse G271 (next step) and P4 / G140 / G141 snapshots. |
| Speculative decoding, n-gram / prompt-lookup, lookahead, self-speculation | done: K3 draft, copy draft (47% of passes), dense suffix proposer; G159 lookahead, G137 self-draft from high planes, G206 / G207 acceptance. |
| Continuous batching | the 7B batch joiner (batch_join_piece); G194 for the dense engine; G124. |
| Roofline, Nsight Systems / Compute | in use (D12 floor, the TTFT plan's step 0, E61 clock state). |
| Huge pages | dense loader done; the 7B is not: G327. |
| NUMA | not applicable (single socket); the portable rule keeps allocation policy out of the hot path. |
| mmap / madvise for loading | done (engine_load.cu:24, engine_bpts.cu:470). |
| io_uring, O_DIRECT, GPUDirect Storage | load-time only (the server loads once). GDS needs a supported data-center platform; GeForce laptops are not one. No row. |
| PGO / LTO / -march | no lever: the host's hot path is hand-written intrinsics; the GPU is the critical path in prefill and the DRAM in verify. |
| Power and thermals | measured: the GPU sits at the 50 W software cap in prefill (1,590-1,620 MHz), the CPU residual slows when the package heats (MACHINE_CONFIG). The only power lever is work per watt; no limit or clock changes (standing rule). |
| Approximate attention, pruning, sparse / linear attention | excluded by exact greedy decoding (and no training). |

## Order
G327 + G328 go into the speed list before GATE #1, after G271 (both S, exact). G326 is the user's decision (a purchase),
recommended for decode and for the MoE step. G329 and G330 are inputs to later plans.

## Second-pass review (2026-11-13 10:50, read-only checks during queue 66's GSM8K C; amends the rows above)
- **G326, slot checked** (`dmidecode -t 16 / -t 17`, run by the agent): HP Pavilion Gaming 15-dk1 (board 8742), 2 SODIMM
  slots. "Bottom-Slot 1 (left)" is **empty**; "Bottom-Slot 2 (right)" holds the TEAMGROUP SD4-3200 32 GiB module at
  2933 MT/s (the i7-10750H's cap). The BIOS reports a 32 GiB maximum for the array: a second 32 GiB module is likely to
  work (the CPU supports 128 GB) but HP does not state it; 2 x 16 GiB is the stated configuration.
- **G326, prediction recalculated** [calc, from G205 / G213]: the first figure covered plane passes only and called the
  verify "GPU-bound" afterwards. Copy passes (47% of passes, 62.1 ms) are a verify too, and per stage the CPU stays the
  longer side (0.55 -> ~0.3 ms vs GPU 0.24 ms, G213). Residual 43.8 -> ~24.8 ms (the 37-39 ms floor halves, the rest
  stays); plane pass 111.9 -> ~92.9 ms, copy pass 62.1 -> ~43.1 ms; mean pass 88.5 -> ~69.5 ms: **33.1 -> ~42 tok/s
  (+27%)**. Unverified input: that the AVX2 kernel reaches 2x per core once DRAM allows. A cache-resident run of the
  residual microbench (working set inside L2) gives that compute ceiling at no cost; run it on a quiet host after queue 66,
  before any purchase.
- **G327, measured** [measured, `perf stat -p` on queue 66's live session process, 10 s, counting mode, GSM8K decode]:
  274.5 G cycles, IPC 0.80; dtlb_load_misses.walk_active 1.48 G cycles = **0.54% of the process's cycles**; 37.5 M
  completed walks (99.1% on 4 KB pages), ~40 cycles each; AnonHugePages 657 MB of 2,053 MB (32%). With the residual at
  ~40-45% of the process's cycles [estimate], page walks are <= ~1.3% of the residual: the 0-4% estimate holds at its low
  end. The expert loader's "~25% in TLB misses" (engine_load.cu:529) does not transfer to the 7B's sequential stream.
  Decision by this measurement: G327 is no speed step; it leaves the pre-GATE #1 list and stays as a merge row (below).
- **G327, mechanism:** the 32% cannot improve after load: `host_` is faulted in by `resize` (engine_bpts.cu:578) and then
  page-locked (:777), and khugepaged does not collapse pinned pages. The order must be allocate -> MADV_HUGEPAGE -> fill
  -> cudaHostRegister, as engine_load.cu:531-536 does.
- **New (FIXES H, duplicate):** the 2 MB-aligned + MADV_HUGEPAGE + cudaHostRegister sequence exists twice
  (engine_load.cu:531-536, carthage_native.cpp:1252-1253) and the 7B has a third, different allocation. One shared
  host-buffer helper for the three; byte_identical; XS; the load saves one zero-fill pass over 1.96 GB.
