# G288: qgemm2's shared A tile without bank conflicts (plan, 2026-11-13)

## Mechanism (from the code, kernels/carthage_gemv_body.cuh qgemm2_body)
- A tile `sA[2][16][PA]`, PA = BM + 4 = 132 words (k-major, padded so the 128-bit reads stay 16-byte aligned).
- Store (sstore): thread idx -> r = idx >> 2 (row), c4 = idx & 3; four scalar stores `sA[c4*4 + q][r]`. One warp covers
  r = 8 consecutive rows x c4 = 0..3. Bank = (c4 * 4 * 132 + r) mod 32 = (16 c4 + r) mod 32: c4 0 and 2 (and 1 and 3)
  land on the same 8 banks: **2-way conflict on every A store**.
- B tile stores are 128-bit, 8 threads per phase spanning 32 contiguous words: conflict-free. The reads are int4,
  broadcast within a ty (2 addresses per warp): conflict-free.
- Count [calc]: per block per 64-k step 256 threads x A_LD 2 x 4 = 2,048 scalar stores = 64 warp stores, each one extra
  wavefront. Gate / up at a 256-row chunk: grid 296 x 2 = 592 blocks x 56 steps x 64 = **2.12 M** per launch vs ncu's
  **2.25 M measured** (queue 64 S3): the A stores are the conflicts.
- Padding cannot fix it: the int4 reads need PA % 4 == 0, which leaves (4 PA) mod 32 in {0, 16} (4-way or 2-way).

## Change
XOR swizzle of the row index by the k-row's group: element (k, r) lives at `sA[buf][k][r ^ ((k >> 2) << 3)]`.
- Stores: k = c4 * 4 + q, so r' = r ^ (c4 << 3): banks (16 c4 + (r ^ 8 c4)) mod 32 = {0-7, 24-31, 16-23, 8-15} for
  c4 = 0..3: four distinct 8-bank sets, conflict-free.
- Reads: `&sA[buf][k][(base) ^ ((k >> 2) << 3)]` with base = g * (BM / GM) + ty * 4 (a multiple of 4): XOR on bits 3-4
  keeps the 4-word block contiguous and 16-byte aligned, and r' < BM (BM is a multiple of 32). Broadcast unchanged.
- Shared size, registers, the arithmetic and its order: unchanged. One shared body: the HighBit codec's qgemm2
  (carthage_qlinear_hb.cu) gets the same layout.

## Prediction [calc / estimate]
- ncu: shared store bank conflicts on qgemm2 -> 0 (from 2.25 M per gate / up launch); MIO-throttle stall share falls.
- Time: bounded by the issue-active headroom: <= 15% of qgemm2 [estimate, G288], qgemm2 = 47% of fp16 prefill
  [measured, q63] -> TTFT <= ~7%; my point estimate 3-5% of qgemm2 (the conflict costs one extra store wavefront per
  4 stores of a step whose dp4a work is 16 x 32 per thread) -> TTFT -1.5-2.5%.
- Bytes DRAM / L2, launches, syncs, VRAM: unchanged. Numerics tier: **byte_identical**.
- dispatch.json: no selection change (same kernel, same conditions): no entry change.

## Tests and gates
1. tests/test_qgemm_eq.py: qgemm2 (+ its 64-row tail) hashes == the legacy qgemm_kernel's on 108 cases (W4 / W8,
   groups 64 / 128, three shapes, nine row counts); the HighBit codec's test (carthage_qlinear_hb) unchanged.
2. ncu on one gate / up launch before / after: the store-conflict counter and the stall breakdown (the prediction).
3. Paired A/B: the 7B fp16 TTFT at 3,952 tokens, interleaved, 3 rounds (pa1 default), tokens equal to the baseline.

## Plan review applied (Codex, results/g288/codex_plan.txt) and the outcome (results/g288/README.md)
#1 / #5 the conflict count reconciled exactly (instructions 2,386,944 = model; A share 2.12 M, B residual 0.13 M) and
gated on the residual; #2 frozen pre-change hashes compared directly; #3 static_assert on the layout; #4 one index
helper for the 4 stores and the read (the only sA uses), HighBit covered by test_hb_exact; #6 the ncu command pinned
(ncu.sh); #7 32 x 4-byte banks: sm_75 and later; #8 a 5-round paired A/B reported with its median. The XOR layout of
the Change section was replaced by the additive one (registers, measured).
