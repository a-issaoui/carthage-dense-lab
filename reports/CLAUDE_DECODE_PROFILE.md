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

### KV8 (INT8 KV cache): kept as research, not a speed path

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

## 4. Next lever (not done)

Long-context decode needs fewer instructions per position. Two candidates:

- lane-per-position scoring: each lane computes whole dot products against q held in registers or shared memory,
  without a shuffle tree per position, as the historical O18a draft kernel did;
- a tiled decode in PA2's style, with softmax once per tile.

Either is tier 2 and would need a long-context quality gate (items with 2K–4K contexts). An INT8 cache could pay off once
the per-position instruction cost is lower.

## 5. Larger models (portability)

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

None clears the +1% gate, so these artifacts run the engine defaults by measured decision. Launch configurations are
now keyed by CBIN header SHA-256 and GPU, not by file name (`runtime/production_config.py`).
