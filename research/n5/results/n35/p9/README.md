# N35 P9: launches and syncs of a one-row MoE layer call (qwen3_5_moe)

`moeblock_nsys_counts.json`: counts only, from `nsys profile -t cuda` of `build/carthage-native moeblock` under
`CARTHAGE_Q35_LAYOUT=1` on the tiny model of `tests/test_q35_moe.py` (3 layers, 8 experts, top 3, a gated shared
expert in every layer), 50 tokens x 3 layers = 150 one-row calls, GTX 1650, 2026-11-17. Reports:
`nsys stats --report cuda_gpu_kern_sum` and `cuda_api_sum`. The traces themselves are not kept (the counts are exact).

The prediction was written before the first run (the docstring of `tests/test_q35_moe.py`).

| per one-row call | predicted [calc] | measured |
|---|---|---|
| launches, no cache | 12 | 12 (1,800 / 150) |
| event syncs, no cache | 1 | 1 (150 / 150) |
| launches, every block resident | 12 + 6 = 18 | 18 (2,700 / 150) |
| event syncs, every block resident | 1 + 1 = 2 | 2 (300 / 150) |

- The 12: logits, route; the shared expert's 8 (quantiser, gate, up, SiLU * up, quantiser, down, the gate's sigmoid,
  the gated add); wait_flag, f32_to_f16. `tools/carthage_cost/moe.py` `shared_launches` = 7 per layer with a shared
  expert + 1 per gated one; the ungated 7 is [calc] only (no such model traced).
- The 6 more: `launch_ne1_experts` (2 quantisers, 3 routed GEMVs, SiLU * up).
- forward's residual add is not in these counts: the test entry runs the block alone, so a layer of the full forward
  is one launch more (the cost model's 5 per layer + 6 with a block + the shared expert's).
- `cudaStreamSynchronize` 2 per call and the `cudaMemcpy` calls belong to the test entry (its input copy, its join
  and its read-backs), not to the block.
- The plan's "5 + 6 launches, 2 syncs" is the 30B's count, which has no shared expert.
