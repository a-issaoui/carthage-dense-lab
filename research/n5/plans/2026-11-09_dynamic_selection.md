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
