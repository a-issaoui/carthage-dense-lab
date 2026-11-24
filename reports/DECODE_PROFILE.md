# Decode and long-context profile (2026-10-25)

Hardware: GTX 1650 (TU117, sm_75), CUDA 13.2. Model: the accepted Qwen3-0.6B artifact with its accepted launch flags
unless stated otherwise. Each item is labeled measured, calculated, or not done.

## 1. Short-context decode

Measured; from the earlier audit, re-checked here.

- 2.78 ms per token: 359.6 tok/s in the accepted 11-pair measurement (legacy `bench` mode), and 365 tok/s with
  `decodebench` at context 128.
- Memory-bound. The vocabulary head runs at about 95–97% of DRAM bandwidth; the fused W4 residual O/down projections at
  about 62–69% are the main limiter ([weighted NCU/Nsys audit](DENSE_WEIGHTED_NCU_400.md)).
- Graph gaps are 4.5% of the timeline.

Nothing in this round changed the context-128 decode path's kernels, apart from removing dead research code from the
same source file. The production instantiations stayed byte-identical in every reference test, and AS1 is inactive
below position 1,024. The paired check at context 128 after AS1 measured ×1.0003 [0.9998, 1.0007].

## 2. Long-context decode: what limits it (measured)

NCU on the production one-row decode attention (`decode_attention_kv1_quant_kernel`) at a 4,096-token context:

| Metric | Value |
| --- | --- |
| DRAM read per layer | 16.86 MB, exactly one pass over K + V (16.8 MB) |
| L2 hit rate | 50%: the second query head of each KV group re-reads from L2, not DRAM |
| Time per layer (NCU replay) | 132 µs |
| DRAM throughput | 68% of peak |
| Issue active | 49% |
| Grid | 16 blocks × 8 warps on 14 SMs |

The cache bytes are read once. The kernel is bound by its per-position instruction chain (32-lane dot product + shuffle
tree + online softmax update per position per warp) and by the low block count, not by bytes.

## 3. Candidates

### AS1: exact split decode attention, promoted to default

Adapted from the historical tree's U06H probe, which was copied to `bench/u06h_probe.cu` with provenance. Each head's
8 warps keep their exact position sequence but are spread over 2 blocks. The last block of the head merges the per-warp
states in the original warp order and runs the fused o-proj quantizer. It is used at positions ≥ 1024, the existing
long-context graph class; decode graphs at shorter positions are unchanged.

- Byte-identical: `native/test_as1_ref.cu`, 0/384, covering contexts 1K–4K, GQA 2/4/6/8, Hadamard on/off, repeated
  launches (ticket reset) and graph replay.
- Compute Sanitizer memcheck / initcheck / synccheck / racecheck: 0 / 0 / 0 / 0 hazards
  (`reports/debug/claude_audit/*_as1.log`).
- Isolated kernel (probe):

  | Context | Ratio |
  | ---: | --- |
  | 1,024 | ×0.897 |
  | 2,048 | ×0.886 |
  | 4,096 | ×0.883 (×0.863 with 4 blocks) |

- Paired, interleaved decode, 5 rounds (`reports/performance/as1_decode_ab_ctx*.json`):

  | Context | Ratio (95% CI) |
  | ---: | --- |
  | 128 | ×1.0003 [0.9998, 1.0007] (inactive) |
  | 1,024 | ×1.0145 [1.0133, 1.0161] |
  | 2,048 | ×1.0291 [1.0286, 1.0297] |
  | 4,096 | ×1.0426 [1.0404, 1.0435] |

- Blocks per head: 2 and 4 measured equal at 4K; 2 was better at 1K, so it is kept.

### Wider tier-2 split (16 or 32 virtual warps per head): rejected

The same kernel with positions strided over 16 or 32 warps (a different summation order). Single-session results:

| Virtual warps | 1,024 | 2,048 | 4,096 |
| ---: | ---: | ---: | ---: |
| 8 (AS1) | 299.8 tok/s | 250.1 tok/s | 181.8 tok/s |
| 16 | 297.2 tok/s | 250.1 tok/s | 182.7 tok/s |
| 32 | 274.1 tok/s | 225.1 tok/s | 158.6 tok/s |

More parallelism does not help, and the code was removed. The historical tree's O19 (64-position GQA parts) was also
slower on this model, where a KV head serves G = 2 query heads.

### KV8 v1 (INT8 KV cache, per-position kernel, one scale per row): superseded by section 4

- Motivation (calculated): at 4K the decode step reads about 470 MB of K+V per token, more than the 330 MB of weights.
- Precondition (measured, `transformers` on the real checkpoint): Qwen3-0.6B K rows have absmax/RMS of median 7.6 and
  max 11.3. Simulated per-token INT8 gives 1.6% (K) and 0.8% (V) relative RMSE. Nothing resembles the Qwen2.5-7B bias
  outliers (up to 414) that sank the historical AG1-KVQ attempt.
- Implementation:
  - one fp16 scale per (slot, KV head, position) for K and V;
  - writer `kernels/carthage_kv8.cu`;
  - readers: decode (one-row fused, multi-row) and PA2.
  - Load-time refusal of windows, MLA, other head sizes and O19.
- Exactness of everything around the quantization (`native/test_kv8_ref.cu`, 0/54):
  - q is byte-identical to the fp16 writer;
  - codes and scales equal a CPU quantizer applied to the fp16 path;
  - every reader is byte-identical to its fp16 twin on the dequantized cache.
- Result:

  | Context | FP16 cache | INT8 cache |
  | ---: | ---: | ---: |
  | 128 | 365.1 tok/s | 335.6 tok/s |
  | 1,024 | 295.4 tok/s | 228.1 tok/s |
  | 4,096 | 178.2 tok/s | 108.7 tok/s |

- NCU at 4K: DRAM bytes 16.86 → 8.61 MB, but instructions 4.47M → 8.05M and time 132 → 279 µs. Dequantization adds
  80% more instructions to an issue-bound kernel.
- **Rejected as a speed path.** It stays opt-in (`CARTHAGE_KV8=1`, class `research`) because it is correct and saves VRAM
  (1,138 → 918 MiB at a 4K context), which may matter for capacity. The quality gate was not run because the candidate
  failed the latency gate first.

## 4. DT1 tiled decode attention and group-scale KV8: fast at long context, fails the GSM8K gate

### 4.1 DT1 (`kernels/carthage_decode_tiled.cu`)

One block per (KV head, part of the context). It serves all G query heads of the KV head from one read of each row:

- K tiles of 64 positions in swizzled shared memory, scored lane-per-position (thread = position x dim quarter, the
  four quarter sums added in a fixed order), so there is no per-position shuffle tree;
- softmax once per tile, one accumulator rescale per tile;
- V read from global into registers, the next tile's K / V prefetched;
- the last part's block merges the parts (AS1's ticket protocol) and runs the fused o-proj quantiser;
- KV8 codes are expanded with PRMT + FADD (exact) instead of I2F.

Tier 2 (summation order). `native/test_dt1_ref.cu`: 1,792 cases (fp16 and KV8 caches, G 1 / 2 / 4 / 6 / 7 / 8,
T 64 - 4,096, P 1 / 4 / 8 / 16, peaky softmax) are within max(2 x production error, 2^-10 |ref|) of an fp64 reference;
the worst DT1 / production error ratio is 1.00. The fused quantiser output is byte-identical to the standalone
quantiser applied to DT1's output.

Isolated kernel, Qwen3-0.6B shape (us per layer, `build/test_dt1_ref bench 16 8`):

| Context | fp16 production | fp16 AS1 | fp16 DT1 (best P) | KV8 old kernel | KV8 DT1 (best P) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 10.2 | 10.4 | 13.3 | 15.9 | 8.3 (P 1) |
| 512 | 18.5 | 18.4 | 22.4 | 34.7 | 16.4 (P 1) |
| 1,024 | 40.3 | 38.7 | 42.9 | 80.6 | 26.8 (P 4) |
| 4,096 | 110.1 | 105.1 | 106.8 | 234.3 | 65.1 (P 8) |

On the fp16 cache DT1 only ties AS1. In isolation AS1 already moves about 160 GB/s at 4K, close to this card's
bandwidth (the 132 us of section 2 was an NCU-replay figure), so fp16 keeps AS1. On the INT8 cache DT1 is 3.6x
the old KV8 kernel and 1.6x fp16 AS1 at 4K: KV8 is no longer instruction-bound.

The part count is set at load from the SM count: short = max(1, SMs / (2 KVH)) below position 1,024 (one part,
so no merge; a short context is latency-bound) and long = max(1, 4 SMs / KVH) <= 32 from it. On the GTX 1650 with
Qwen3-0.6B these are 1 and 7. (Section 4.7 replaced the long rule with one full wave of resident blocks: P = 3.)

### 4.2 KV8 scale groups: one scale per 32 stored values

The first KV8 (one scale per row) failed the quality gate once it was fast enough to matter. Against safe13 on the
fp16 cache:

| KV8 scales | Set | dNLL (95% CI) | d task points (95% CI) | WikiText-2 ppl | Source ppl |
| --- | --- | --- | --- | ---: | ---: |
| per row | A | +0.0279 [+0.0072, +0.0495] | -1.13 [-2.33, +0.13] | 25.098 (+1.83%) | 11.682 (+3.26%) |
| per row | B | +0.0128 [-0.0045, +0.0308] | -1.93 [-3.27, -0.60] | | |
| **per 32 values** | A | +0.0021 [-0.0077, +0.0129] | +0.07 [-0.73, +0.87] | 24.821 (+0.71%) | 11.373 (+0.52%) |
| **per 32 values** | B | -0.0038 [-0.0143, +0.0062] | -0.27 [-1.13, +0.60] | | |

(fp16 cache: WikiText-2 24.647, source 11.314.) Qwen3-0.6B's K rows have outlier dims (absmax / RMS median 7.6), so
one row-wide step was too coarse. A group is 32 consecutive stored (KV1-permuted) values, which is exactly one
32-byte slice of every reader's access, so each DT1 score quarter, DT1 V group, decode lane and PA2 tile word uses
one scale. The cost is 8 more bytes per 128-byte row. The writer computes the group max over 8 lanes with shuffles.
Its codes equal a CPU reference quantiser byte for byte (`native/test_kv8_ref.cu`, 0/54), and every reader is
byte-identical to its fp16 twin on the dequantised cache.

Long-context decode gate (`tools/longctx_gate.py`, new): 64 windows of 4,096 tokens per corpus; 3,584 prefilled, then
512 one-row teacher-forced decode steps; paired per-window mean NLL vs the fp16 cache; gate: CI upper bound <= +0.05.

| Corpus | dNLL (95% CI) | Greedy agreement | Gate |
| --- | --- | ---: | --- |
| WikiText-2 test | +0.0022 [-0.0006, +0.0051] | 95.4% | pass |
| repository source | +0.0052 [+0.0033, +0.0073] | 97.3% | pass |

The writer was also reworked: warp 0 ropes and quantises the K row in registers (a lane holds both RoPE partners at
D = 128) while warp 1 quantises V, with no shared-memory round trip. The codes are unchanged (same test).

### 4.3 End-to-end decode, safe13, paired, 5 rounds (`reports/performance/kv8g_decode_ctx*.json`)

| Context | fp16 cache | KV8 + DT1 | Ratio (95% CI) | VRAM fp16 / KV8 |
| ---: | ---: | ---: | --- | --- |
| 128 | 363.4 tok/s | 356.1 tok/s | x0.980 [0.979, 0.981] | 620 / 598 MiB |
| 1,024 | 297.8 tok/s | 299.0 tok/s | x1.004 [1.004, 1.005] | 808 / 696 MiB |
| 2,048 | 245.4 tok/s | 264.5 tok/s | x1.077 [1.075, 1.081] | 920 / 816 MiB |
| 4,096 | 177.6 tok/s | 219.5 tok/s | x1.235 [1.230, 1.235] | 1,144 / 936 MiB |

All four rows are the final configuration (group-32 scales, register writer, SM-derived part count).

### 4.4 Generative gate: GSM8K fails

GSM8K set C (500 pinned problems, 4-shot greedy generation, `tools/gsm8k_eval.py`), one-row decode through DT1:

| Cache | Accuracy | vs safe13 fp16 (paired 95% CI) | Gate (>= -3 pts) |
| --- | ---: | --- | --- |
| fp16 (safe13) | 33.4% | - | - |
| KV8 group-32 + DT1 | 30.0% | -3.4 [-6.4, -0.4] | **fail** |

The NLL-type gates move by 0.002 - 0.005 nats, but 3 - 5% of greedy tokens change at long context (section 4.2), and
in a multi-step generated answer those flips compound into wrong answers.

**Decision: KV8 is not recommended and stays opt-in (`CARTHAGE_KV8=1`, knob class `candidate`).** DT1 remains as its
reader, since DT1 is what made it fast. Next steps to recover the GSM8K points (not done):

- keep K in fp16 and quantise only V (K errors move the softmax; about half the byte saving);
- keep the first positions (the attention sink) in fp16;
- or groups of 16.

Before the register writer and the SM-derived part count, nsys at 128 tokens showed +2.1 us per layer for the writer
and +2.1 us for attention (`profiles/dt1/`). Those two changes halved the end-to-end short-context loss (x0.959 ->
x0.980).

### 4.5 Which half costs the GSM8K points: K or V

`CARTHAGE_KV8_SIM=k|v|kv` (research knob) keeps the FP16 cache and readers but rounds each new K and / or V row through
KV8's quantiser in place: same groups, fp16 scales and codes as the KV8 writer, checked bit for bit in
`native/test_kv8_ref.cu`. Its WikiText-2 perplexity with K and V rounded is 24.8213, against 24.821 for the real KV8
cache. GSM8K set C, paired against safe13 fp16 (33.4%):

| Rounded | Accuracy | vs fp16 (paired 95% CI) | Answers lost / gained |
| --- | ---: | --- | ---: |
| V only | 34.0% | +0.6 [-1.6, +2.8] | 14 / 17 |
| K only | 34.6% | +1.2 [-2.0, +4.4] | 29 / 35 |
| K and V (simulated) | 31.2% | -2.2 [-5.2, +0.8] | 37 / 26 |
| K and V (real KV8 + DT1, section 4.4) | 30.0% | -3.4 [-6.4, -0.4] | 39 / 22 |

- Neither half alone costs accuracy. K rounding flips twice as many answers as V rounding, but in both directions.
- Together the flips turn net negative. K+V simulated is below K only by -3.4 [-6.2, -0.6].
- The real cache is not significantly worse than its simulation: -1.2 [-3.2, +0.8]. DT1's arithmetic is not implicated;
  the loss is the quantisation of both tensors.
- The true K+V effect is about -2 to -3 points, right at the -3.0 threshold. The single-run point estimate of -3.4 is
  what fails.

Consequence: the safe INT8 format is **fp16 K + INT8 V** (fewest flips, +0.6). It saves a quarter of the cache bytes
instead of half. Estimated from the isolated kernels at 4K (DT1-KV8 65 us vs AS1 fp16 105 us per layer, both
bandwidth-bound), this is about x1.1 decode at 4K and little below 2K. That is an estimate, not a measurement; the
format is not built.

### 4.6 KV8V: INT8 V, fp16 K (built, candidate)

`CARTHAGE_KV8V=1` (exclusive with `CARTHAGE_KV8`) keeps K rows fp16 in the KV1 layout, written exactly as the fp16
writer writes them, and stores V as KV8 codes with group-32 scales. Every KV8 reader takes a `k8` flag: the writer, the
per-row and fused decode kernels, PA2 and DT1 (template `<G, K8, V8>`). Tests:
- `test_kv8_ref`: 0/144. The KV8V writer's K rows match the fp16 writer bit for bit; its V codes and scales match KV8.
  The readers match the fp16 kernels on the dequantised values.
- `test_dt1_ref`: 0/2,688 in fp16, KV8 and KV8V modes against an fp64 reference.
- memcheck clean on both. An independent review approved the change with no correctness findings.

Quality (safe13, against fp16):

| Gate | Result | Pass |
| --- | --- | --- |
| Perplexity WikiText-2 / source | 24.661 (+0.06%) / 11.3144 (+0.005%), byte-identical to `KV8_SIM=v` | yes |
| Set A: LM NLL / tasks | -0.0008 [-0.0034, +0.0018] / +0.00 [-0.60, +0.53] pts | yes |
| Set B: LM NLL / tasks | +0.0023 [-0.0006, +0.0052] / +0.27 [-0.33, +0.87] pts | yes |
| Long context WikiText-2 / source | dNLL +0.0007 [-0.0001, +0.0015] / +0.0001 [-0.0005, +0.0008]; greedy agreement 97.9% / 99.0% | yes |
| GSM8K set C | 34.4% vs 33.4%: +1.0 [-1.2, +3.2] | yes |

Decode speed, paired (`reports/performance/kv8v_decode_ctx*.json`, same runs as KV8 for comparison):

| Context | KV8V / fp16 | KV8 / fp16 | VRAM fp16 / KV8V / KV8 |
| ---: | --- | --- | --- |
| 128 | x0.976 [0.976, 0.977] | x0.982 | 620 / 606 / 598 MiB |
| 1,024 | x0.964 [0.964, 0.964] | x1.009 | 808 / 752 / 696 MiB |
| 2,048 | x0.991 [0.989, 0.992] | x1.085 | 920 / 868 / 816 MiB |
| 4,096 | x1.086 [1.081, 1.087] | x1.251 | 1,144 / 1,040 / 936 MiB |

Why it lost below about 2.5K: nsys at 1.1K context showed AS1 on the fp16 cache at 31.6 us per layer, against
33.8 us for DT1 with fp16 K and INT8 V; the KV8 writer adds about 1 us. The cache format is fixed at allocation, so
the engine cannot switch formats by context. Section 4.7 fixes most of the gap.

**Decision: KV8V is the quality-safe INT8 option, class `candidate`, not a default.** KV8 remains faster but fails
GSM8K.

### 4.7 DT1 part count: one full wave

Nsight Compute on DT1 (KV8V, P = 7 at 1.1K): long-scoreboard 25% and barrier 18% of stalls, 128 registers per thread
-> 2 resident blocks of 256 threads per SM, 2.29 waves. The long part count `4 SMs / KVH` assumed 4 blocks per SM; the
last wave ran mostly idle. Isolated kernel, H 16 / KVH 8 (`test_dt1_ref bench`, `DT1_BENCH_P` filter):

| Context | KV8V P = 3 | KV8V P = 7 (old) | KV8 P = 3 | KV8 P = 7 (old) | AS1 fp16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.1K | 31.1 us | 34.4 us | 29.3 us | 28.9 us | 41.7 us |
| 2.1K | 49.4 us | 56.2 us | 38.4 us | 42.8 us | 55.9 us |
| 4.1K | 88.0 us | 94.6 us | 67.3 us | 69.7 us | 105.1 us |

H 14 / KVH 2 and H 16 / KVH 2 (G = 7 / 8, one resident block per SM) peak at P = 7 = 14 SMs / 2, and P = 8 (a 15th
block) costs 25 - 40%. Rule now: `long = blocks per SM * SMs / KVH`, blocks per SM from
`cudaOccupancyMaxActiveBlocksPerMultiprocessor` on the exact instantiation (`dt1_blocks_per_sm`). GTX 1650,
Qwen3-0.6B: P = 3. The KV8 writer also stages the normalised K row in shared memory instead of re-reading it from
global (bit-identical, 3.91 -> 3.80 us per layer).

Tried and dropped:
- an AS1 variant with INT8 V (byte-identical to the per-row KV8V kernel, 0/768): 48 us at 1.1K. One warp per
  position moves too few bytes per load with INT8 rows.
- `__launch_bounds__(256, 3)`: 80 registers with 120 - 224 bytes of spills, 2 - 3x slower.
- quantising V before the norm in an idle warp: the writer got slower (3.91 -> 4.48 us); the norm's barrier then
  waits for the whole V chain.

Fewer parts change DT1's summation order, so the decode-path gates were rerun for KV8V at P = 3: long context
WikiText-2 dNLL +0.00005 [-0.00069, +0.00082], source -0.00020 [-0.00087, +0.00044], greedy agreement 97.95% /
99.05% (pass); GSM8K C 34.4%, +1.0 [-1.2, +3.2] (pass). DT1's fp64 test: 0/2,688.

Decode speed, paired, final code (`reports/performance/kv8v_wave_decode_ctx*.json`):

| Context | KV8V / fp16 | KV8 / fp16 | VRAM fp16 / KV8V / KV8 |
| ---: | --- | --- | --- |
| 128 | x0.977 [0.976, 0.978] | x0.983 [0.982, 0.984] | 620 / 606 / 598 MiB |
| 1,024 | x0.995 [0.993, 0.995] | x1.044 [1.043, 1.046] | 808 / 752 / 696 MiB |
| 2,048 | x1.047 [1.046, 1.047] | x1.128 [1.128, 1.129] | 920 / 868 / 816 MiB |
| 4,096 | x1.132 [1.131, 1.133] | x1.269 [1.268, 1.271] | 1,144 / 1,040 / 936 MiB |

KV8V now breaks even at 1K and wins from there. The remaining 2.3% at 128 is the KV8 writer (+1.0 us per layer
against the fp16 writer's 2.8 us; the exact division and group-max shuffle) and single-part DT1 (+0.7 us).

### 4.8 Short-context decode: where the time goes (measured, nothing changed)

Context 128, safe13, fp16 cache, nsys: 2,712 us of GPU time per token, and the graph adds about 40 us of gaps. Per
kernel, Nsight Compute (isolated, cold L2) against a plain streaming read of the same bytes on this GPU (24 rotating
buffers, back to back: 1.2 MB 8.2 us, 1.8 MB 11.3 us, 2.4 MB 14.6 us; about 1.7 us fixed plus about 190 GB/s):

| Kernel (calls per token) | Bytes | Time (ncu) | Throughput | In graph (nsys) | Stream floor |
| --- | ---: | ---: | ---: | ---: | ---: |
| head + argmax (1) | 80.3 MB | 448 us | 179 GB/s, 94% of peak | 444 us | at the floor |
| q/k/v fused, `tri<8>` / `tri<4>` (15 / 13) | 2.87 / 2.38 MB | 22.1 / 19.0 us | 130 / 125 GB/s | 19.1 / 16.0 us | about 17 / 14.6 us |
| gate/up + SiLU (28) | 3.4 - 3.6 MB | 28.4 us | 122 GB/s | 25.0 us | about 20.5 us |
| o-proj + residual + norm (28) | 1.20 MB | 14.1 us | 85 GB/s | 13.2 us avg (both) | about 8.3 us |
| down-proj + residual + norm (28) | 1.79 MB | 18.1 us | 99 GB/s | | about 11.3 us |

The marginal bandwidth between shapes is 145 - 160 GB/s, so the inner loop streams well. The loss is per launch. The
o/down kernel (32 blocks of 32 columns for N = 1,024) runs 55% of warps active with 59% of stalls on long scoreboard,
so it is latency-bound for lack of warps. Gate/up runs 85% active, 52% long scoreboard and 11% LSU throttle.

Tried, reverted:
- GP1, a register prefetch of the next chunk's weight words and the next group's scales and offsets in the one-row
  GEMV body. It was byte-identical (all GEMV references 0 mismatches), but slower: gate/up 25.0 -> 29.1 us,
  q/k/v 19.1 -> 20.4 / 16.0 -> 17.8 us, o/down 13.2 -> 13.1 us. More loads per warp feed an LSU queue that is
  already throttling.
- KV8 writer with named barriers, so the V warp skips the norm's barriers and runs alongside it. It was bit-identical
  (0/144, racecheck and synccheck clean), but no faster: KV8V 3.80 -> 3.90 us, KV8 4.43 -> 4.92 us. ncu: the same
  instruction count as the fp16 writer (30.6K vs 30.2K); the gap is latency (long scoreboard 29% vs 22%).

The open lever is the o/down GEMV's parallelism, about 3.5 us above the stream floor on each of 56 launches, roughly
6% of a token. More warps per output column means a finer split over K, which changes the fp32 summation order of
every o-proj and down-proj: tier 2, the full gate suite.

### 4.9 The o/down GEMV split: measured, not a win; the fused tail was the real excess

Section 4.8 attributed the o/down kernel's 3.5 us above the stream floor to its warp count. A byte-identical split was
built to test that (SK1, not kept): extra warps computed each chunk's term u = fma(sc, isum, of * as) into shared
memory, then the original 8 per-column chains folded them in their original order, so y stayed byte for byte the same
(0/6,300 against the reference, 6 configurations). Isolated, in a CUDA graph, 24 rotating weight sets (K 2,048 / 3,072
are o / down):

| Kernel | o | down |
| --- | ---: | ---: |
| ORF1 (production) | 12.6 us | 14.7 us |
| SK1, 1 part x 16 warps | 16.7 us | 21.5 us |
| SK1, 2 parts x 8 warps | 16.1 us | 20.8 us |
| SK1, 4 parts x 8 warps | 16.5 us | 21.7 us |
| plain qgemv2, no tail | 10.4 us | 12.8 us |

Every split was slower. With 32 column blocks on 14 SMs, any extra warps or parts need more blocks than fit in one
wave (ncu: SM active 51% of elapsed cycles), and the straggler wave costs more than the extra parallelism saves. The
plain GEMV is only about 1.2 us above the stream floor and already bandwidth-bound at the margin. The excess was the
tail: 2.2 / 1.8 us for the last block's residual, RMSNorm and quantisation.

Kept (ORF1-ILV, byte-identical, default): the tail's quantisation loop issued each warp's two chunks together, as NQ_ILV
does (`resnorm_tail_quant`), instead of one after the other. Paired, 4 alternations: o 11.27 -> 11.01 us, down 14.68 ->
14.40 us (0/900 against qlinear + NQ_ILV; memcheck, racecheck, synccheck clean).

### 4.10 TRW1: the cache writer fused into the q/k/v GEMV (accepted)

`CARTHAGE_TRW1=1` runs TRI1's q/k/v GEMV and then, per head, a self-resetting last-block ticket elects one block to run
the writer's code for that head: the per-head q / k RMSNorm (rope_kv_norm_body's 256-thread order), RoPE, and the cache
row (FP16 KV1, KV8 or KV8V). The FP16 V copy needs no ticket: each V block writes its own columns. With an INT8 V the V
blocks are scheduled first so their quantising tails overlap the q / k GEMV (KV8V x1.010 at context 128; for the FP16
cache, V first measured x0.996, so it keeps q, k, v order). It removes one launch per layer.

Byte identity: `native/test_trw1_ref.cu`, 0/1,080 against tri + the separate writer (three cache modes, norm on / off,
W4 / W8 V, three shapes including D = 64, positions in a row, graph replay; counters back at 0); memcheck, racecheck and
synccheck clean. End to end, 700 greedy tokens and their hidden-state features are byte-identical with and without TRW1
for the FP16, KV8 and KV8V caches.

Paired decode, safe13, 5 rounds (`reports/performance/trw1_final_decode_ctx*.json`; the KV ratios are per round against
the new FP16 configuration):

| Context | TRW1 vs before | KV8V vs FP16 + TRW1 | KV8 vs FP16 + TRW1 |
| ---: | --- | --- | --- |
| 128 | x1.011 [1.011, 1.012] | x0.982 | x0.978 |
| 1,024 | x1.011 [1.010, 1.011] | x0.997 | x1.037 |
| 2,048 | x1.005 [1.002, 1.006] | x1.049 | x1.124 |
| 4,096 | x1.004 [1.002, 1.004] | x1.137 | x1.269 |

TRW1 also measured x1.010 on the gu128all speed artifact and x1.011 on the down6 quality artifact at context 128
(`trw1_artifacts_ctx128.json`). It joins the Qwen3-0.6B artifacts' configuration (`runtime/production_config.py`).

KV8V stays opt-in. The fusion took the separate writer's cost away from both caches, so KV8V's short-context gap only
shrank from 2.3% to 1.8%. What remains is attention: at context 128 the FP16 per-row kernel fused with the O quantiser
takes 8.8 us per layer, DT1 on KV8V 11.2 us; the per-row INT8-V kernel is slower still (14.2 us).

### 4.11 KD1: the per-row INT8 reader keeps its prefetch (byte-identical)

The per-row decode kernel loads the next positions' rows one iteration ahead. On an INT8 cache, `kv8_load` converted
the codes right after loading them, so the warp waited on that load at once and the prefetch was lost. At context 128
the KV8V per-row kernel took 14.2 us against 8.8 us for its FP16 twin. ncu: 38% more instructions (267K vs 194K) at
the same issue rate.

- The row is now loaded raw (codes in one register, plus the scale) and converted when it is used.
- The conversion is packed: `fp16(float(c) * s)` equals `__hmul2(c, s)`, because the product of an int8 code and an
  fp16 scale has at most 18 significant bits and is exact in fp32. The codes become halves with the
  `0x6400 | (byte ^ 0x80)` - 1152 trick.
- Equality was checked exhaustively: all 256 codes x all 65,536 fp16 scales, 0 bit differences, NaN and inf included.
  `native/test_kv8_ref.cu` passes (0/144; memcheck and racecheck clean), and 700 greedy tokens and their features are
  identical through the per-row path for KV8 and KV8V.

Single-user decode reads INT8 caches with DT1, so the per-row kernel (now 11.5 us at context 128, still above DT1's
9.7 us) does not change it. It is the reader for multi-row passes. Batched serving, 4 users, `batchprof`, ms per
pass (`reports/performance/kd1_batchprof_b4.txt`):

| Cache | Context | Before | After |
| --- | ---: | ---: | ---: |
| FP16 | 1,000 | 7.04 | 7.04 (not affected) |
| KV8V | 512 | 5.79 | 5.45 (x1.062) |
| KV8V | 1,000 | 7.71 | 7.11 (x1.085) |
| KV8 | 1,000 | 8.59 | 7.01 (x1.225) |

The INT8 caches were slower than FP16 in batched serving; now they are level with it.

What did not help, single-user KV8V at context 128 (paired, against FP16 + TRW1 at x0.982):

- More DT1 parts at short context: 2 / 3 / 4 parts measured x0.958 / x0.964 / x0.959 (1 part: x0.982). The merge costs more
  than the extra blocks give.
- 32-bit scale addressing in the per-row kernel: no gain, reverted.

The remaining single-user gap is about 43 us of GPU time per token: DT1 vs the FP16 per-row kernel (+0.9 us per layer)
and the INT8 V tails (about 0.5 us per layer). KV8V stays opt-in.

### 4.12 Moving the o/down tail's quantisation into the next kernel: bounded, not built

The fused o/down tail's quantisation stage measures 0.68 us (down) and 0.7 - 1.0 us (o) per launch: the kernel with the
stage cut, against the full kernel, in a graph. Hidden completely behind the consumer's first weight loads, that is at
most about 0.7 us x 56 launches = 39 us per token (1.4%). Hiding it needs every consumer block (about 100 - 180 per
launch) to repeat the 16-chunk quantisation itself while its weight loads are in flight, which means prefetching the
first group's weights in the shared GEMV body that every production GEMV uses. The realistic gain is below the +1% gate,
so it was not built.

### 4.13 Draft-model speculation: exact, half speed

The existing exact draft-model mode (`carthage-native draftspec`) with the Qwen2.5-0.5B draft (343 MB against the
target's 497 MB) on `data/spec_code_test.json` (6 coding prompts, 256 tokens each;
`reports/performance/speculation/draftspec_qwen25_05b_code_20261026.txt`):

| K max | Prompt lookup | Plain | Speculative | Ratio |
| ---: | --- | ---: | ---: | ---: |
| 2 | off / on | 372 tok/s | 195 / 205 tok/s | x0.52 / x0.55 |
| 4 | off / on | 372 tok/s | 188 / 198 tok/s | x0.50 / x0.53 |
| 8 | off / on | 372 tok/s | 187 / 197 tok/s | x0.50 / x0.53 |

Output is identical (6/6). The draft accepts 1.6 - 1.9 tokens per round, and each draft step costs about 70% of a
target step, so speculation cannot pay with this draft. Training-free n-gram lookup had already measured 1.01 tokens
per pass (`reports/INFERENCE_ONLY_ROADMAP.md`), and trained proposers are outside the inference-only scope.

### 4.14 Cache selection: CARTHAGE_KV8V=auto (accepted)

KV8V passes every quality gate but loses up to 1.8% below about 1K tokens and wins from 2K (sections 4.6, 4.10). The
format is fixed when the engine is created, so the configuration of the recommended Qwen3-0.6B artifact (safe13, whose
gates include KV8V; the speed and quality artifacts were not gated with it) now sets
`CARTHAGE_KV8V=auto`. The engine then uses KV8V when it is created with `max_len >= 2048` and the model supports the
INT8 cache, and FP16 otherwise. An explicit `0` or `1`, or `CARTHAGE_KV8=1`, wins. The engine logs the resolved cache at
load, and `decodebench` reports it (`kv_cache`).

Alternatives considered, with an outside panel of eight models (seven chose this option, one chose KV8V everywhere):
KV8V everywhere costs short-context-only deployments 1.8% for nothing; a hybrid cache (FP16 rows below a position, INT8
above) touches every reader and needs new gates for a smaller long-context gain than KV8V.

- The rule is scoped to the artifacts whose gates it passed (`runtime/production_config.py`, keyed by header hash and
  GPU). Other models keep the FP16 default.
- Measurement tools (`tools/bench_stats.launch_env`: benchmarks, quality, GSM8K, long-context gate) resolve an inherited
  `auto` to `0`, so their baselines stay comparable with the recorded evidence. A cache is measured only when named.
- Known cost: a deployment created with a large `max_len` that only serves short conversations pays up to 1.8%. The
  Python API's default `max_len` is 2,048, so it gets KV8V. `CARTHAGE_KV8V=0` restores FP16.

Paired, safe13, 5 rounds (`reports/performance/kv8v_auto_ctx*.json`; decodebench creates the engine with
`max_len = context + 136`):

| Context | max_len | Resolved cache | auto vs FP16 |
| ---: | ---: | --- | --- |
| 1,024 | 1,160 | FP16 | x1.000 [0.999, 1.001] |
| 4,096 | 4,232 | KV8V | x1.131 [1.125, 1.132] |

Tests: `tests/test_kv8v_auto.py` (both sides of the threshold, both override directions, an invalid value, the tools'
pinning).

### 4.15 S2: KV8V's short-context loss, located; CS2 carveout preference (2026-10-28)

ROADMAP S2 asked for KV8V >= fp16 at every context, byte-identical to today's KV8V. Measured now (P06, accepted flags,
`bench_models.py` decodebench, 5 paired rounds): KV8V / fp16 x0.980 at 128, x0.981 at 512, x0.994 at 1,024, x1.044 at
2,048, x1.132 at 4,096. nsys at 512 (64 tokens; `profiles/s2_kv8v{0,1}`): KV8V adds 36 us of kernel time and 13 us of
launch gaps per token, in three places:

| Where (per layer) | fp16 | KV8V | Per token |
| --- | ---: | ---: | ---: |
| attention (AS1 vs DT1 at P = 3) | 19.50 us | 19.98 us | +13.5 us |
| gap before attention (graph) | 0.35 us | 0.83 us | +13.4 us |
| o-proj right after attention | 11.11 us | 11.59 us | +13.5 us |
| q/k/v + KV write, W4-V layers (13) | 18.13 us | 18.95 us | +10.8 us |

The down projection, gate/up and the head are unchanged to 0.1%. Tested and ruled out for the gap and the o-proj
slowdown: a shared-memory carveout switch (a device-wide prefer-shared preference leaves both unchanged) and graph
memset nodes (none in the trace). A device-wide prefer-L1 preference removes the loss at 512 (x1.001) but lowers DT1's
resident blocks, so its part count changes (a numerical change) and KV8V loses its long-context lead (x1.027 at 4K
instead of x1.132): rejected. **Outcome: no byte-identical fix found; `CARTHAGE_KV8V=auto` stays the cache policy**
(the ROADMAP's acceptable end). The remaining levers change DT1's summation order (fewer parts at short context) and
belong with S3's numerics-changing KV work.

By-product kept, **CS2**: the one-row decode kernels (q/k/v + RoPE + KV write, attention, o / down + norm, gate/up +
SiLU, head + argmax) prefer the larger shared-memory carveout (`kernels/carthage_carveout.cuh`, set per kernel at
its launch site; `CARTHAGE_CACHECFG=0` restores the driver default for A/B). Device-wide, the preference also slowed
prefill 0.2-0.5%, so it is per kernel on the decode kernels only. Paired (`reports/performance/cs2k_*`): decode x1.0050
[1.0045, 1.0055] at 128, x1.0048 at 512, x1.0015 at 1,024, x1.0006 / x1.0004 at 2,048 / 4,096 (CI includes 1);
KV8V +0.04-0.09%; prefill x1.000 / 0.999 / 1.002 / 1.000 / 1.000 at 128-4,096 (every CI includes 1). Release gate vs
r1: kernels match, every output byte-identical; on Qwen2.5-1.5B (outside the gate's models) the greedy tokens are the
same with and without it (`tests/test_native_dense.py`).

## 5. Next lever (not done)

- KV8V at short context: DT1 is 0.9 us per layer slower than the FP16 per-row kernel at context 128, and the INT8 V
  tails add about 0.5 us. Neither has a known fix; a hybrid cache (FP16 rows below a position, INT8 above) would make
  short contexts identical to FP16, but it needs a reader that spans both formats.
- On the fp16 cache, AS1 already runs at about 85% of DRAM bandwidth in isolation; the remaining long-context lever
  there is fewer bytes per position, which is what KV8 provides.

## 6. Larger models (portability)

The fusions were generalized:

- head + argmax now accepts W8 heads;
- the fused O/down residual handles any hidden size up to 4,096 and W8 (`qgemv2_resnorm_quant_gen_kernel`);
- both are byte-identical (`make test`: 0/30 and 0/900).

Paired per-fusion A/B at context 128, 5 rounds (`reports/performance/fusion_ab_*.json`):

| Fusion | Qwen2.5-1.5B | Qwen2.5-3B |
| --- | --- | --- |
| head + argmax | ×1.0016 | ×1.0010 |
| fused O residual | ×1.0001 | ×0.9996 |
| pair + SiLU | ×0.9917 | ×0.9906 |
| pair + SiLU + fused down | ×0.9921 | ×0.9956 |
| all four | ×0.9940 | ×0.9977 |

None clears the +1% gate, so these artifacts run the engine defaults by measured decision. TRW1 (section 4.10),
measured the same way (`reports/performance/trw1_larger_ctx*.json`): x1.002 / x1.003 on Qwen2.5-1.5B and x1.002 /
x1.004 on 3B at context 128 / 1K; with the other four fusions x1.000 - x1.005. Below the gate: unchanged. Launch configurations are
now keyed by CBIN header SHA-256 and GPU, not by file name (`runtime/production_config.py`).
