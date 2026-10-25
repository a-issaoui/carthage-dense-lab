# Exact intermediate-prefill head elimination

Date: 2026-10-24  
Hardware: NVIDIA GeForce GTX 1650, TU117, SM 7.5, 4,096 MiB  
Artifact: `models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin`  
Artifact SHA-256: `cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34`

## Decision

**KEEP as an exact dead-work elimination, but classify the production-chunk
performance effect as neutral.** This is a prefill/TTFT change only. It does not
change, remeasure, or make a claim about the accepted 359.6 tok/s decode result.

`Engine::prefill` returns logits only for the final prompt chunk. Historically,
every earlier chunk still executed a full 151,936-row vocabulary projection and
discarded its result. `Engine::forward(..., produce_logits=false)` now returns
after the transformer layers and mandatory host-expert join. The default
512-token chunk therefore skips 0, 1, 3, or 7 heads at prompt lengths 512,
1,024, 2,048, or 4,096 respectively.

The accepted fused-down epilogue is unchanged: residual add, final RMSNorm and
A8 quantization still run for every chunk. Debug, stage-debug, and quant-dump
modes force the historical full path so their record contracts do not change.
`CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD=0` is the A/B escape hatch.

## Correctness and diagnostics

- A 1,025-token deterministic prompt (three chunks) produced an identical
  full-logits FNV64 digest and identical 64-token greedy continuation with the
  historical and optimized paths under the accepted fusion flags.
- A 513-token stage-debug run emitted two logits records, proving diagnostic
  mode forces the historical path for both chunks.
- Quant-dump artifacts were byte-identical: 66,193,792 bytes and SHA-256
  `1ae774a18612c497a2d4dbc3b647da1fc96d8ebaf5178ae531f4ea67eb55e702`.
- `memcheck`, `initcheck`, and `synccheck`: **0 errors**. Retained logs are in
  `reports/debug/prefill_head_skip/`.
- `racecheck` on a two-row/two-chunk accepted-config test completed and reported
  200 errors plus 24 warnings at `carthage_qlinear.cu:1104/1111`. These are the
  already-documented coherent-load/ticket-protocol reports in
  `qgemv2_resnorm_quant_kernel`, not a new access introduced by the early return.
  The result is retained verbatim as `racecheck_chunk1.log`; it is not called clean.
- The complete CUDA/reference test target passed. The final Python suite is
  **259 passed, 23 skipped**; JUnit output is retained at
  `reports/tests/prefill_head_skip_final_pytest.xml`.

## Production-chunk paired timing

Seven complete thermally interleaved A/B rounds used the exact accepted runtime
flags, one warm-up and one timed sample per length per process. `prefill_ms`
includes the final device-to-host logits transfer; `ttft_ms` additionally includes
CPU greedy argmax. Raw records, binary/model hashes, environment and GPU metadata
are in `reports/benchmarks/prefill_head_skip_chunk512.json`.

| Prompt | Discarded heads | Historical prefill | Optimized prefill | Change | Optimized TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0 | 35.883 ms | 35.910 ms | -0.07% | 36.098 ms |
| 512 | 0 | 166.902 ms | 166.789 ms | +0.07% | 166.978 ms |
| 1,024 | 1 | 464.240 ms | 464.370 ms | -0.03% | 464.557 ms |
| 2,048 | 3 | 1,442.553 ms | 1,439.280 ms | +0.23% | 1,439.467 ms |
| 4,096 | 7 | 4,945.597 ms | 4,937.414 ms | +0.17% | 4,937.600 ms |

The 1,024-token delta is smaller than run-to-run thermal drift. The larger
prompts trend in the expected direction, but remain far below a materiality gate.

## Chunk-size sweep

Three interleaved A/B rounds per cell tested the optimization at other chunk
sizes. These chunk sizes use different GEMM partitions and are not asserted to
be numerically identical to chunk 512. Each comparison is old versus new at the
same chunk size.

| Chunk | Prompt | Historical | Optimized | Skip speedup |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 512 | 279.851 ms | 276.653 ms | 1.0116x |
| 64 | 1,024 | 691.530 ms | 684.385 ms | 1.0104x |
| 64 | 2,048 | 1,932.758 ms | 1,913.193 ms | 1.0102x |
| 64 | 4,096 | 6,075.821 ms | 6,036.913 ms | 1.0064x |
| 128 | 512 | 192.826 ms | 191.175 ms | 1.0086x |
| 128 | 1,024 | 520.656 ms | 516.994 ms | 1.0071x |
| 128 | 2,048 | 1,574.009 ms | 1,564.637 ms | 1.0060x |
| 128 | 4,096 | 5,289.553 ms | 5,272.051 ms | 1.0033x |
| 256 | 512 | 175.255 ms | 174.684 ms | 1.0033x |
| 256 | 1,024 | 483.488 ms | 481.324 ms | 1.0045x |
| 256 | 2,048 | 1,482.060 ms | 1,478.007 ms | 1.0027x |
| 256 | 4,096 | 5,040.878 ms | 5,032.831 ms | 1.0016x |

Chunk 512 remains fastest in absolute terms: its 4K optimized time is 4.937 s,
versus 5.033, 5.272, and 6.037 s for chunks 256, 128, and 64. More discarded
heads do not compensate for less efficient transformer prefill shapes.

## Reproduction

```bash
make -j4 native CUDA_ARCH=sm_75
pytest -q tests/test_prefill_skip.py tests/test_production_config.py

python3 tools/measuring_lock.py run -- \
  python3 tools/bench_prefill_head_skip.py \
    --runs 7 --inner-reps 1 --chunk 512 \
    --out reports/benchmarks/prefill_head_skip_chunk512.json
```

The benchmark driver records the accepted launch environment explicitly. A raw
`carthage-native` invocation does not infer fusion flags from the CBIN.
