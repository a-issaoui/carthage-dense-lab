# G289: rebuild_w4 unpacks four bytes at a time (plan, 2026-11-13)

## Mechanism (native/bpts.cu rebuild_w4_kernel)
One thread per (column n, 32-k block): 3 plane words (U0, U1, V) + the low plane (a VRAM word lo_w, or 8 bytes of the
PCIe-streamed host LUT, the served path at LO cache 0) -> 4 output words. Today each of the 32 codes is assembled on
its own (2 bits of U, 1 of V, 1 of the low plane: ~4 shift / mask pairs per code, the LUT byte re-indexed per code)
and packed byte by byte: ALU 76% of instructions, math_pipe_throttle the top stall [measured, q64 S3].

## Change (same codes, so byte_identical)
Every output byte b of word w holds codes (j = 2w, b) and (j = 2w + 1, b), and code (j, b)'s bits sit at the same
place in byte b of U, V and the low-plane word. So per j, all four bytes at once:
`nib_j = ((U_j >> 2 (j & 3)) & 0x03030303) << 2 | ((V >> j) & 0x01010101) << 1 | lo_j`, `w4[w] = nib_2w | nib_2w+1 << 4`,
with lo_j = (lo_w >> j) & 0x01010101 (VRAM word) or, from the LUT, lo_j = (nibble_j * 0x00204081) & 0x01010101 where
nibble_j = (lut byte of group g0 + j >> (n % 32 < 16 ? 0 : 4)) & 15 (the multiply spreads bit i to bit 8 i; the cross
terms land outside the mask). One LUT byte load per j (8), as lo_lut_to_words_kernel reads them.

## Prediction [calc / estimate]
- Instructions per thread [calc, the SASS decides]: ~32 codes x ~10 ops + packing ~100 = ~400 today -> 8 j x ~9 ops +
  4 combines = ~80 (LUT path), ~60 (VRAM word path): ~5x fewer ALU instructions.
- Time: the kernel turns memory-bound. Bytes per thread: 12 B of planes + 4 or 8 B low plane + 16 B written = ~36 B; at
  ~85% of 188 GB/s the gate matrix (N 18,944 x K 3,584: 2.1 M threads, 76 MB) takes ~0.48 ms vs ~1.4 ms today
  [estimate from q64: rebuild 1.69 s per 4,096 prefill over 3 x 20 layers x 16 chunks]: **rebuild -55-65%** [estimate].
  Rebuild is 10% of fp16 prefill [measured, q63] -> **TTFT -5.5-6.5%** at 4,096 [calc].
- VRAM, launches, syncs, dispatch: unchanged (same kernel name and grid). Numerics tier: **byte_identical**.

## Tests first
- native/test_rebuild_w4.cu (build/test_rebuild_w4, tests/test_rebuild_w4.py, GPU under the lock): random planes, a
  random low plane in both layouts (the LUT and its lo_lut_to_words conversion), N in {32, 96, 4608} and K in {64, 3584}
  -> launch_rebuild_w4's output equals a host reference that is today's per-code loop verbatim, bit for bit, on both
  paths; a mutant (one flipped mask) must fail.
- End to end: 7B ppllong outputs byte-identical before / after (8 task + 8 ppl512 windows, g334/check.sh's set).
- ncu instruction count and time on the gate rebuild (before / after), and the 4,096 prefill paired A/B (5 rounds).

## Plan review applied (Codex, results/g289/codex_plan.txt) and the outcome (results/g289/README.md)
#1 the formulas fully parenthesised in the kernel's comment and code; #2 the launcher refuses N % 32 / K % 64 (the
layouts' contract) and the test covers every 7B shape (N 512 / 3584 / 4608 / 18944, K 3584 / 18944) plus small edges;
#3 the VRAM words are packed by the host oracle itself (not by lo_lut_to_words); the LUT is a device staging buffer
(engine_bpts.cu w4_linear: cudaMemcpyAsync into lo_stage_), not mapped host memory; #4 fixed patterns (zeros, ones,
0x55 / 0xAA, single bits) on every small shape, and a mutant; #5 registers 64 -> 35, no local memory (cuobjdump);
#6 both layouts are device memory, one model; #7 ncu on the served layout and a 5-round paired A/B. All predictions held.
