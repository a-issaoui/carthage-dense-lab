# Prefill / TTFT: PA2 tiled prefill attention (2026-10-25)

Hardware: GTX 1650 (TU117, sm_75, 14 SMs), driver 610.57.04, CUDA 13.2. Model: accepted Qwen3-0.6B artifact
`qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin` (16 query heads, 8 KV heads, head_dim 128, 28 layers), accepted
launch flags, 512-row prefill chunks.

## Decision

**PA2 is promoted to the default prefill attention** (`CARTHAGE_PA2=0` restores PA1). It cuts prompt processing time
by ×1.14 at 128 tokens and ×2.60 at 4,096 tokens in a paired, interleaved A/B, with every quality delta inside the
project's gates. It is a tier-2 change: numerically different from PA1, but deterministic and position-determined.
Decode is unaffected; it never uses this kernel.

## 1. Where prefill time went (measured)

Nsys kernel sums for one 4,096-token prefill with PA1 (`profiles/claude/prefill4096.*`):

| Kernel | ms per prefill | Share |
| --- | ---: | ---: |
| `prefill_attention_kv1_kernel` (PA1) | 4,007 | 85.4% |
| `qgemm2_kernel` (quantized GEMMs) | 533 | 11.4% |
| `rope_kv_norm_kv1_kernel` | 80 | 1.7% |
| everything else | < 75 | < 2% |

PA1 loads each K/V row once per 8-query-row tile, but it pays a 32-lane shuffle reduction and an online-softmax update
for every (row, position) pair, and serves one query head per block. That makes it instruction-bound, not
bandwidth-bound.

The historical tree (`/home/anarchy/Dev/gpu`, read-only) contained no tiled prefill attention. It had falsified two-pass
softmax (TA1), wider PA1 row tiles (register cliff), larger chunks (PF-C), and INT8 Q·Kᵀ (KV quality). PA2 avoids all
four.

## 2. Design (`kernels/carthage_prefill_flash.cu`)

- **Block**: one KV head × a tile of 64/G prompt rows. All G query heads of the KV head share every K/V tile, so a block
  owns 64 query vectors.
- **Tile**: 64 key positions starting at an absolute multiple of 64. Q.Kᵀ and P.V are register-blocked FP32 FMA loops
  (each lane scores 2 key columns for 8 vectors; P.V gives each lane 4 output dims for 8 vectors). The online
  softmax runs once per tile per vector.
- **Shared memory**: Qᵀ fp16 (an exact copy of q), K fp32 with an XOR swizzle, V fp16, Pᵀ fp32 (reusing the K space,
  rows padded to 68 floats). That is 64 KB dynamic shared memory at D = 128: one block of 8 warps per SM.
- **Supported launches**: one slot with consecutive positions (prefill chunks; the engine checks this in `stage_rows`),
  no sliding window, D ∈ {64, 128}, 64 % G == 0. Everything else keeps PA1 or the per-row kernel.

Development steps, single-session timings at 4,096 tokens:

| Version | 4K prefill | Limiter (NCU) |
| --- | ---: | --- |
| PA1 | 4,800 ms | shuffle / issue bound |
| PA2 v1: 32-key tiles, P by shuffle | 2,885 ms | shared-memory pipe 69%, 21% bank-conflict wavefronts |
| v1.1: conflict-free K/V stores, P through shared memory | 2,210 ms | shared pipe 78% |
| v2: 64-key tiles, fp16 Q/V in shared memory, half2 V | 1,818 ms | issue 50%, occupancy capped at 25% by the 64 KB tile |

Final kernel at 2,048 tokens: 0.94 ms per launch (was 1.65), IPC 2.18, 119 registers, no spills.
`profiles/claude/pa2*_ncu.txt` hold the raw NCU output.

## 3. Correctness

- `native/test_prefill_flash.cu` (in `make test`) runs six shapes: G = 1/2/4, D = 64/128, plain and KV1 layouts,
  softcap, prompt offsets that cross tile boundaries, and ragged rows.
  - Max absolute error against an FP64 attention: **9.74e-4 for PA2 and 9.74e-4 for PA1**.
  - Repeat launches are byte-identical.
  - Splitting the rows into two passes reproduces the one-pass bytes, so the output is chunk-independent and prompt
    reuse stays exact.
  - Unsupported launches (window, non-contiguous rows, ≤ 16 rows) are refused.
- Compute Sanitizer on the accepted config with PA2 (600-token, two-chunk prefill + decode): see
  `reports/debug/claude_audit/*_pa2.log`.
- The greedy first token is identical between PA1 and PA2 at every tested prompt length.

## 4. Quality gate (PA2 vs PA1, same artifact, items v2)

Data: `reports/quality/suite/delta_accepted_v2_accepted_pa2_{A,B}.json`; 4,000 bootstrap samples.

| Set | Δ LM NLL (95% CI) | Δ task accuracy, points (95% CI) |
| --- | --- | --- |
| A | +0.0006 [−0.0026, +0.0038] | −0.20 [−0.73, +0.40] |
| B | +0.0029 [+0.0001, +0.0058] | −0.33 [−0.80, +0.07] |

Both sets pass the project gates, judged on the CI bounds: ≤ +0.05 nats and ≥ −2 points.

One caveat: set B's point estimate (+0.0029 nats) is above the stricter "tier-2 numerical change" band of 0.002 used
by the historical tree. The likely mechanism is that the artifact's GPTQ calibration captured activations produced by
PA1's exact arithmetic, so any reassociation costs a little. The effect is about 0.3% perplexity on that set.
`CARTHAGE_PA2=0` is the escape hatch.

## 5. Performance (paired, interleaved)

`python3 tools/bench_prefill.py <accepted> --variant pa1:CARTHAGE_PA2=0 --variant pa2:CARTHAGE_PA2=1 --runs 5`. Raw
data: `reports/performance/pa2_prefill_ab.json`. The method is one discarded warm-up process, then 5 rounds of
shuffled arms. Each process reports the median of 3 reps; each round yields one paired ratio.

| Prompt tokens | PA1 | PA2 | Time ratio (95% CI) | Speedup | PA2 prompt tok/s |
| ---: | ---: | ---: | --- | ---: | ---: |
| 128 | 35.8 ms | 31.4 ms | 0.876 [0.876, 0.878] | ×1.14 | 4,076 |
| 512 | 167.1 ms | 114.0 ms | 0.684 [0.681, 0.692] | ×1.46 | 4,491 |
| 1,024 | 462.8 ms | 262.6 ms | 0.570 [0.568, 0.573] | ×1.75 | 3,899 |
| 2,048 | 1,441.4 ms | 667.7 ms | 0.464 [0.463, 0.466] | ×2.15 | 3,067 |
| 4,096 | 4,946.0 ms | 1,900.5 ms | 0.385 [0.384, 0.385] | ×2.60 | 2,155 |

After PA2, attention is 1,140 ms of a 4,096-token prefill (Nsys, `profiles/claude/prefill4096_pa2.*`, was 4,007 ms).
The quantized GEMMs now account for 29% of prefill.

## 6. PA2b: register prefetch of the next tile (adopted, byte-identical)

PA2 runs one 64 KB block per SM, so nothing hid the load phase of each tile: every block stalled on DRAM between its
two barriers. Rather than a 2-blocks-per-SM rewrite (which needs a smaller tile and changes the arithmetic), PA2b
fetches the next tile's K / V words into registers right after the current tile is staged, so their latency overlaps
the current tile's two matrix products. The words, their conversion and the shared-memory stores are unchanged.

- Byte-identical to PA2: a harness compiling the previous and the new kernel into one binary compared 180 cases
  (D 64 / 128, G 1 / 2 / 4 / 6, plain / KV1 / KV8 caches, M 17 / 100 / 600, offsets, softcap): 0 differ.
  `make test` (`test_prefill_flash`, `test_kv8_ref`) passes.
- Registers: up to 251 per thread (KV8, D = 128), no spills; still one block per SM.
- Paired prefill A/B against a build of the previous commit (`tools/bench_prefill.py`, variant `BINARY=`; raw data
  `reports/performance/pa2b_prefill_ab.json`, 5 rounds):

  | Prompt tokens | PA2 | PA2b | Time ratio (95% CI) |
  | ---: | ---: | ---: | --- |
  | 512 | 114.9 ms | 113.8 ms | 0.9905 [0.9900, 0.9969] |
  | 1,024 | 265.5 ms | 261.0 ms | 0.9826 [0.9812, 0.9842] |
  | 2,048 | 671.8 ms | 653.6 ms | 0.9729 [0.9718, 0.9734] |
  | 4,096 | 1,909.1 ms | 1,835.4 ms | 0.9614 [0.9612, 0.9614] |

  Tier 1 (no numerical change), so no quality gate applies; it is the only PA2 code path, with no flag.

## 7. What remains (estimated, not done)

- PA2 still runs one block per SM (64 KB of shared memory). A 2-blocks-per-SM variant needs a 32 KB tile (fp16 K,
  32-key tiles or Q in registers); with PA2b the load latency it would hide is already mostly overlapped, so the
  remaining gain is the second block's issue slots, estimated at a few percent of attention time.
- The prefill GEMMs (`qgemm2`) were measured by the historical tree at 66–70% of the empirical DP4A peak, so little
  headroom remains there.
- TTFT at 4K is now ~1.84 s (PA2b): before PA2b it was about 0.55 s GEMM, 1.14 s attention and 0.2 s other kernels.
