# Step 2: dynamic kernel selection without tables - make every launch variant bit-identical

Context: a CUDA LLM decode engine (GTX 1650, sm_75, 14 SMs, 188 GB/s; exact greedy decoding; determinism rule: the same
host + config must give the same tokens). The user wants every kernel choice dynamic (any GPU, family, quant format), no
committed tables. The obstacle: some launch choices change the floating-point summation order, so choosing them by a
load-time timing could change tokens between runs (the panel's earlier review). Choices that change order today:
- GEMV (W4/W8 x INT8 activations, DP4A): per block, KS warps ("k-slices") each accumulate groups g = t, t + KS, ...
  (group = 64 k; per group: int32 DP4A sum -> float term = xs * (scale * isum + offset * asum), fused into a running fp32
  acc), then the block sums the KS warp partials in t order. KS (4 or 8), and split-K across blocks, change the order;
  NC (columns per thread) and PF (prefetch depth) do not.
- Multi-row verify (M = 2..8 rows per pass): the same per row.
- Attention (decode, GQA, online softmax over 64-position tiles): the KV range is split into P parts merged at the end;
  P and the short / long kernel switch change the order of the max / sum / weighted-V accumulation.

Goal: make the result independent of the decomposition, so the engine can time all candidates at load, cache the winner
per (GPU UUID, driver, build, shape, format), fall back to a cost model, and never change a token by doing so.

Options:
A. Canonical fixed order: every block keeps per-group (or per fixed super-group of S groups) partials and sums them in one
   order independent of KS / split (e.g. a fixed pairwise tree over the group index). Shared memory: (K/64/S) x 32 cols x
   M rows floats; one extra store per (super-)group per column; a short tree sum at the end. Attention: per-tile
   (m, l, acc) partials merged in a fixed tree over tile index.
B. Reproducible summation (Demmel & Nguyen 2013/2015, ReproBLAS; binned / indexed sums with a fixed number of bins):
   the result is bit-identical for any order and any parallel split; costs a few flops per term; this GEMV leaves ~60%
   of issue slots idle (latency-bound), so it may be nearly free; also more accurate. For attention, the softmax
   normalisation is not a plain sum (running max rescale) - does B apply?
C. Exact fixed-point accumulation (int64 with a per-row / per-group exponent) - associative by construction.

Questions:
1. Which option (or combination) gives order-independence across KS / split-K / multi-row and attention part counts at
   the lowest cost for a memory-bound decode GEMV on sm_75 (no tensor cores, DP4A, FP32 2x FP16)? Quantify per term.
2. Is B practical inside a per-thread fused loop (registers, branches), and what is its accuracy vs today's fp32 order?
3. For online-softmax attention split into parts, what is the cleanest order-independent merge?
4. Pitfalls that would still leak nondeterminism (FMA contraction choices by the compiler, -ffp-contract, fast-math in
   __expf, atomics, warp shuffles order).
5. Anything better that nobody uses for LLM decode yet?

## Panel review (2026-11-09: ChatGPT, DeepSeek DeepThink + Search, Gemini 4 Argon) and the decision
- Agreed: B (ReproBLAS) rejected for the GEMV on sm_75 (a 6-word accumulator: registers, branches, divergence, ~7n
  FLOPs); attention: canonical 64-position tiles, (m, l, acc) merged by a fixed tree over the absolute tile index, both
  kernels with identical within-tile arithmetic; FMA contraction pinned (__fmaf_rn / -fmad), no fast-math in the
  reproducible paths, no float atomics, the driver + compiler in the cache key; kill test first (bitwise equality across
  KS / split / M on adversarial inputs, then the time). ChatGPT: a fixed final tree cannot repair partials rounded
  differently upstream; scratch traffic for split-K over the LM head is not free.
- Corrected: DeepSeek / Gemini's "integer-first" (sum the DP4A int32 sums across groups, scale once) is invalid here -
  every group has its own scale / offset (and every chunk its own activation scale), so the float terms differ per
  group.
- **Decision (GEMV): exact fixed-point accumulation of the existing per-chunk float terms.** Each term t =
  xs * (s * isum + o * as) stays exactly today's pinned-FMA float; it is converted to int64 at a fixed binary exponent E
  and summed in int64 (exact, associative: any KS / split-K / M / atomics give the same bits). E depends only on the
  data, never on the decomposition: E from max |xs| of the row (every block reads the same K / 64 values) and a
  per-linear weight bound Wmax = max over (column, group) of |s| x 64 x 127 x 7 + |o| x |asum bound| computed at load,
  so bound x n_terms x 2^E < 2^62. Resolution ~2^-62 of the bound: far finer than fp32. Cost per 64-k chunk [calc]:
  FMUL by 2^E, F2I.S64, a 64-bit add (~4 instructions vs ~20 today); one-row GEMVs issue ~40% -> likely hidden; the
  8-row pass is the risk. Output: one int64 -> float conversion per column (x 2^-E). Numerics change once (a new
  reference, gate #1), then every GEMV launch variant is bit-identical -> load-time autotune is safe.
- Kill test (Tier 1, before any engine change): the GEMV body with the fixed-point accumulator under a compile switch;
  bitwise equality across KS 4 / 8, PF 0-3, NC 1 / 2 and M 1-8 on random and adversarial (cancellation) inputs; the
  one-row and 8-row times vs today (kill: > 3% on the one-row shapes after tuning, or any bit mismatch).

## Kill test v1 (2026-11-09) [measured; research/n5/results/g191_fixed/: fixed_v1.diff, fx_probe.py; tier1 fixed-kill]
- Bit-invariance: PASS. tfscore (one-row decode, the 1.5B, 3 x 192-token windows) under 6 GEMV settings (default, KS 4
  forced, PF 0, PF 3 forced, NC1 off, NC 4): the fixed-point build gives one hash for all six; the float build differs
  under KS 4 and NC1 off (the test sees real changes).
- Cost: FAIL as built. Decode at 128 (median of 5, interleaved): 0.6B 1.0396, 1.5B 1.0251, 3B 1.0191; the 1.5B's
  8-row verify (vprof) 9.56 -> 16.27 ms (+70%). Causes: a per-launch prologue (the row's max |xs| over all chunks + two
  block barriers: a fixed cost, worst on the 0.6B) and a per-term F2I.S64 + 64-bit add (slow on sm_75; x8 terms per
  weight read at 8 rows).
- One tuning round allowed (the stop rule: '> 3% on the one-row shapes after tuning, or any bit mismatch'): v2 = the row
  max computed by the activation quantiser that already produces xs (no prologue); int32 accumulation with a TIGHT
  decomposition-independent bound (the row max x a per-column weight max computed once at load), the term converted by
  the 1.5 x 2^23 magic add (full-rate FADD + IADD) instead of F2I.S64; resolution ~2^-22 of the column's real max term
  (comparable to today's fp32 summation: a numerics tier for gate #1, not free accuracy). If v2 still costs > 3% one-row
  or slows the 8-row verify materially: fixed point is dead; the load-time autotune is then restricted to the
  byte-identical choices (NC, PF depth) and KS comes from a deterministic rule.

## Cost split and the verdict (2026-11-09) [measured; tier1 fixed-kill-m2 / -m3, vprof]
Decode at 128 vs today (median of 5): int64 without the prologue 0.6B 1.0155 / 1.5B 1.0097 / 3B 1.0068; int32 by the
magic add (constant exponent) 1.0176 / 1.0179 / 1.0102. The 1.5B's 8-row verify: today 9.555 ms, int64 11.759 (+23%),
int32 10.753 (+12.5%). The prologue was most of v1's one-row cost (the quantiser could supply it), but the per-term
conversion and the int accumulation cost the 8-row verify >= 12.5% even at best - the verify is the speculation track's
multiplier (G195), so by the pre-set rule **fixed point is dead**.

## The replacement: canonical virtual slices (no conversion, no extra traffic)
The only GEMV choice that changes bits is KS (k-slices per block); NC and PF are byte-identical already
(test_gemv_nc_exact). A block with KS < 8 can reproduce the KS = 8 arithmetic exactly: keep V = 8 virtual slices - warp
w owns residues r = w, w + KS, ... (r < 8), one fp32 accumulator per residue, groups g = r, r + 8, r + 16, ... in
increasing order (the KS 8 warp r's order), then the block sums red[0..7] in order (the KS 8 final sum). Cost: 8 / KS
accumulators per (column, row) instead of 1 (KS 4: +1 register per column), no extra memory traffic, no conversions.
Then KS 4 / 8 (and 2 / 1), NC and PF are all bit-identical -> the load-time autotune can choose every GEMV variant with
no table and no token change. Split-K across blocks: the same idea (blocks own residues; an ordered final sum) - later.
Tests: native/test_gemv_ref with KS forced to 4 must match the KS 8 reference order; tfscore hashes across FORCE_KS 4 /
8, PF 0-3, NC must be equal (fx_probe.py); the KS 4 kernels' speed must keep G191's measured gains.

## Virtual slices: measured (2026-11-09) [tier1 vslices]
Bit-identity: native/test_gemv_ref 0 / 928 with KS 4 forced against the one GEMV_KS-order reference (HA1 0 / 30);
tfscore hashes equal across default / KS 4 / KS 8 / KS 4 + PF 0 / table off on the 1.5B and the 0.6B; every non-KS kernel's
SASS unchanged (341 functions). Speed kept: table on vs off 0.6B 0.9921, 1.5B 0.9943 (predicted 0.988-0.996 /
0.990-0.997). Registers unchanged (W4 PF1 72). So every one-row GEMV choice (NC, PF depth, KS) is byte-identical.

## Step 2b: the GEMV choice made at load (no table)
At engine load, after the weights: for each distinct (bits, N, K, group, offsets) linear shape and row class M (1, and the
verify / draft classes 2 / 4 / 8), time every feasible candidate - {NC 1 plain, NC 1 + PF 1-3, NC 2} x {KS 8, KS 4}
(feasibility from the occupancy API) - on the model's real weights: one launch per layer instance of the shape (distinct
matrices, so the L2 never holds them: decode-like DRAM streaming), the candidates interleaved, median of R rounds by CUDA
events, before any graph capture. All candidates give the same bytes, so the timing noise can only cost speed, never a
token. Cache: ~/.cache/carthage/gemv/<GPU UUID>-<driver>-<engine build>.json (atomic tmp + rename), read on later loads;
the current rules are the fallback (no cache dir, a failed timing). native/ktune.json and tools/ktune.py are removed (the
user: no hand-written tables). The choice per linear is exported in the launch plan; tests: the reference over every
candidate (exists), a fake-timer unit test of the chooser, a cache round trip, a corrupt-cache fallback.

## Step 2c design (2026-11-09): attention - canonical position chunking
Today the decode attention's numerics depend on P, the number of parts a head's KV range is split into: long class
P = blocks-per-SM x SMs / KV heads (<= 32: GPU-dependent), short class P / tiles-per-part from kDt1fShort (rows for two
models on one GPU), the switch position from kLongMinPos (same). GB (heads per block) is already byte-identical (A14).
A canonical fixed tree over 64-position tiles (the panel's option) needs a per-block stack of ~log2(ntiles) x G x 128
partials (~36 KB of shared memory at 32k beside the kernel's 48 KB) or every tile's partial in memory (+25% of the KV
bytes at 32k): killed at the design level.
Proposal: P becomes a function of the row's POSITION only - P_canon(ntiles) - never of the GPU. Each canonical chunk's
partial (m, l, acc) is computed exactly as one DT1F part today (the same in-tile arithmetic); the chunk partials are
merged left to right in chunk order by the last block (today's merge). What then changes nothing in the bytes - and so can
be timed at load like the GEMVs: the grid (how many blocks, each taking one or more chunks in order), GB. Removed: both
attention tables and the short / long switch. Gained: the same model gives the same tokens on every GPU (today P uses the
SM count). Cost [calc]: at 32k with 64 chunk partials per KV head ~266 KB of partials vs ~8 MB of KV per KV head per layer
(<= ~3%); short contexts of one chunk keep today's P = 1 arithmetic exactly. Risk: P_canon cannot match today's tuned
short-class P at every position; the kill test is a timed A/B at 128-4,096 and 32k against today (kill: > 1% slower at
any measured cell after the grid / GB tuning), plus tfscore hashes equal across grids / GB (the property) and DT1R rows
equal to one-row (speculation exactness). The canonical P_canon is part of the algorithm's definition (like GEMV_KS = 8),
chosen once from measurements on several GPUs-worth of shapes, not per host.

## Step 2c: the panel and the kill test (2026-11-09) - canonical position chunking KILLED [measured]
Panel (ChatGPT, DeepSeek DeepThink + Search, Gemini 4 Argon): conditional pass on the bit-identity (fixed in-tile order,
one designated merger in chunk order - the last-arriving block is fine, its identity does not touch the arithmetic -
same SASS; cross-architecture identity NOT guaranteed: __expf / MUFU differ across architectures, so the claim
'the same tokens on every GPU' is withdrawn - same architecture + build only); ChatGPT warned removing the short / long
switch could cost at 128-1,024. Kill test: the DT1 kernel with CANON = C0:PMAX (chunks of C0 tiles doubled until at most
PMAX parts; research/n5/results/g191_2c/canon_v1.patch, reverted), test_dt1_ref bench on 5 head shapes (12/2, 14/2, 16/2,
16/8, 28/4) x T 128-32,768 x 7 specs; outputs byte-identical across every GB (the property holds). Cost vs the best
fixed P per cell (bench_*.txt): 1.04-1.35x slower at every cell >= 2,048 on every shape (12/2: 1.11 / 1.32 / 1.35 / 1.20
at 2k / 4k / 8k / 32k), up to 1.7x at 128-1,024 on 16/8 (the PMAX-wide grid's idle blocks). Kill line was 1%.
Predicted +-3% at >= 4k: MODEL BUG - the fastest schedule is exactly one wave of blocks each owning one long contiguous
range (P = 7 for 2 KV heads on 14 SMs); position-only chunks either add waves or cut ranges short so the K / V prefetch
pipeline restarts per chunk. A v2 (a block looping several chunks, one partial per chunk) is bounded by the per-chunk
epilogue (reduce + scratch write ~ a tile's cost at 2.5 us / tile, 12% at 8-tile chunks, 3% at 32 tiles, which in turn
puts T <= 2,048 at P = 1, 2.1x slower at 1,024): killed at [calc].
Decision (the plan's own fallback for 2(b)): the attention part count stays a numerics choice made by a DETERMINISTIC
rule from stable inputs (cudaDeviceProp, the occupancy API, the head shape, the row's position), never by timing (the
G191 panel, unanimous); the tables kDt1fShort / kLongMinPos are replaced by that rule (G196). Offline check of a wave +
DRAM-roofline cost model on the same sweep (scratchpad pmodel2.py): median error 8.8%, choice regret median 0%, mean
3.2%, max 21.5% (28/4 at 4k: P 7 vs P 3) - not yet good enough; G196 refines it before any build.

## G196: the DT1F schedule from a cost model (2026-11-09) - design for review
Data [measured]: research/n5/results/g196_sweep/ (test_dt1_ref bench after G197, 8 head shapes 12/2 14/2 16/2 16/4 16/8
28/4 32/8 32/32 x T 128-32,768 x P 1-32 (whole group) and GB x P {1,2,3,4,7}; host load <= 1.0). Per tile step a block
costs max(the block's latency floor, n concurrent blocks x 32 KB / the DRAM rate), plus a per-wave start, the merge
(m0 + mp P + m1 P GB) and a launch constant; the latency floor is max(L, a + b GB), x (1 + bb (bps - 1)) with 2 blocks per
SM; blocks per SM from the occupancy API per GB (GB 1: 2, else 1 on the GTX 1650). 13 coefficients fitted on choice
regret (differential evolution, DRAM efficiency bounded to [0.8, 1]), tools/dt1_rule.py.
Per-cell choice regret over every (GB, P): mean 0.30%, max 5.8% (3 / 72 cells > 2%); leave one shape out: held-out mean
0-1.5% except 14/2 (9.8%, at T <= 256: 7-11 us cells). The engine's schedule has today's two-class form (short: GB,
Pmax, tiles per part; the switch position; long: whole group, P), chosen at load by minimising, over a log grid of
contexts up to the configured maximum, the model's time summed over positions relative to the per-position best.
Scored on the measurements with the same objective (1 = the per-position best of any kernel): rule vs today
12/2 1.008 vs 1.008 (table), 16/2 1.031 vs 1.039 (table), 14/2 1.062 vs 1.594 (production), 16/4 1.003 vs 1.662,
16/8 1.011 vs 1.153, 28/4 1.063 vs 1.686, 32/8 1.012 vs 1.815; the oracle two-class schedule is within 0.6% of the
rule on every shape. MHA (32/32): the production kernel 1.021 vs the rule 1.044 -> DT1F only for G >= 2.
Engine change: native/engine_load.cu computes (GB_s, Pmax_s, tpp_s, switch, P_long) with a pure function
dt1f_schedule(hw, H, KVH, ctx) (hw = SM count, DRAM peak from cudaDevAttrMemoryClockRate x bus width, blocks per SM per GB
from dt1_blocks_per_sm); dt1f_ auto = eligible (G >= 2, a compiled G, head_dim 128, no NeoX / softcap / window, FP16 cache);
kDt1fShort and kLongMinPos removed; CARTHAGE_LONG_MIN_POS and CARTHAGE_DT1F_GB keep overriding. KV8 / KV8V keep their
parts formula (a later step). Tests first: test_dt1_rule (the C++ function equals tools/dt1_rule.py on the 8 shapes and
on synthetic hardware - 28 / 40 / 80 SMs, 2 blocks per SM - deterministic, every output a legal launch), test_dt1_ref
(every P / GB the rule can pick inside tolerance; DT1R rows), test_dispatch_table / _kernels. Prediction [calc, kernel
alone, from the sweep]: the 14/2 shape at 32k 0.354x of today (no shipped model: the Qwen2.5-0.5B is 14/2 at head_dim 64, never DT1 - corrected at the build), 7B shape (28/4) 0.36x, 0.6B on FP16 (16/8) 0.75x;
1.5B unchanged within 1%; 3B -0.7% context-integrated (worse at 512-1,024, better at 128-256). Tier: reassociation
(the 0.5B / 3B / FP16 0.6B change P) - NLL / long-context rows in gate #1. Timed decode A/B (tier1): 0.5B / 1.5B / 3B at
2k / 8k / 32k. Coefficients are this GPU's calibration (tools/dt1_rule.py fits them from a sweep; another GPU is re-swept
and re-fitted, an H row).

## Step 2(c) / G202: the 5-8-row GEMV band chosen at load (2026-11-09) - design for review
Measured (research/n5/results/g202_mrows, test_gemv_ref bench, interleaved): the partial MM-8 template (5-7 rows) costs up
to 36% more than the full 8-row launch; a clamped form (row slots past M compute on a copy of the last real row, only the
store guarded) is byte_identical (0 / 312 output hashes) and faster on the 1.5B / 0.6B shapes (0.84-0.95) but slower on
N 2048 (1.14-1.34); NC 4 wins only at 5-6 rows on wide N (0.81-0.90). Neither is a rule, all three are byte_identical -> the
G191 2b protocol applies. Change: (1) gemv body template flag CLAMP (default false: every existing instantiation keeps its
SASS) and a distinct qgemv2_clamp_kernel<BITS, 8, 2>; (2) gemv_tune gains a band key: band 8 (4 < M < 8) times
{rule (guarded NC 2), clamp, NC 4} at M = 6 on the engine's own activation buffers (qa_ etc. hold R x Kmax; skipped when
R < 8) with a 6-row output buffer, the same incumbent + 2 x range protocol, cached (cache version 2 with an "m" field;
version 1 files ignored, re-tuned); (3) launch_qlinear looks up the band-8 choice for 4 < M < 8; (4) a force switch
CARTHAGE_GEMV_M8=rule|clamp|nc4 for tests. Tests first: test_gemv_ref (the reference at M 5-7 under each forced form, the
bench hash equal across forms), test_gemv_nc_exact (whole-model hashes equal across the three forms), test_tier1-style
tune unit (version-1 cache ignored). Prediction [calc, from the probe]: 1.5B verify GEMVs at 5-7 rows -8 to -14%, 3B
unchanged, 0.6B -5 to -12%; plain decode unchanged (M = 1). Tier: byte_identical. A/B: a lookup-speculation stream on the
1.5B (verify-heavy) old vs new, plus decodeprof equal.

## Step 3(a) / G203: a cross-block split-K verify GEMV in the canonical slice order (2026-11-09) - design for review
Measured (G203, research/n5/results/g203_verify): the multi-row GEMV is block-starved - 1536 columns -> 24 blocks of 8 warps on
14 SMs, 126-128 registers per thread so 2 blocks per SM, achieved occupancy 40%; at 16 rows and K 1024 16 / 32 / 48 blocks
take 15.4 / 27.3 / 33.3 us (saturation near 28 resident blocks), so grids under ~28 blocks leave SMs idle while others run
two. Today's sum order per output: 8 k-slices (warp ty owns groups g = ty, ty + 8, ...: a sequential fp32 chain), then
v = 0 + slice 0 + ... + slice 7 + bias. Design: qgemv2_split_kernel<BITS, MM, NC, FULL>: grid (column blocks, P = 2), blocks of
KS = 4 warps; block (bx, p) warp ty owns slice s = 4 p + ty with the same group chain (g = s, s + 8, ...); each block writes
its 4 slices' partials for its columns to a global scratch part[s][m][col]; a per-column-block ticket (atomic, threadfence,
self-resetting like DT1's) makes the last block sum the 8 slices in order 0..7 (+ bias) exactly as today: byte_identical by
construction (same chains, same final order), checked by the bench hashes. Scratch (8 x 16 x the widest non-head N floats +
one int per column block) is allocated by gemv_tune at load (before any capture); no scratch (tuning off) -> never taken.
Selection: step 2(c)'s band mechanism generalised to the bands 3-4, 5-7, 8, 9-15, 16 (candidates per band: rule, split2;
plus clamp / nc4 at 5-7), timed at the band's row counts; the lm_head is excluded (151,936 columns: grid-rich).
Prediction [calc]: 1536-column shapes at 9-16 rows 1.3-1.5x (24 -> 48 blocks of half size), 1024-column 1.2-1.4x, 256-column
k / v 2-3x; wide N (>= 3072 columns: >= 48 blocks) unchanged or slower (the partials' round trip ~2-3 us) -> the tuner keeps the
rule there. Engine: 1.5B lookup stream (verify-dominated) -5 to -10% decode time. Tier: byte_identical. Tests first: bench
hashes split vs rule at every M 3-16 W4 / W8; test_gemv_ref forced split; the token test on the stream; memcheck / racecheck.
Review outcome (Codex plan review, 2026-11-09) - KILLED at [calc] before any code: splitting K across blocks keeps every warp's
dependent chain (8 slices, groups g = s, s + 8, ...) at its full length - 24 blocks x 8 warps and 48 x 4 are the same 192
warp-chains, and the busiest SM carries 16 warps either way (24 blocks on 14 SMs: 2 x 8; 48 on 14: 4 x 4), so the gain is
capped by balance at 16 / 13.7 = 1.17x before the partials' round trip and the ticket; shorter chains need more slices, which
changes the canonical sum order (not byte_identical). My block-count argument confused blocks with chains. Next candidate
(byte_identical): hide the load latency inside each chain - the multi-row software pipeline (G164's PF loop, today one row
only: the next group's weights and scales loaded while the current group computes), gated by registers (126-128 today).
