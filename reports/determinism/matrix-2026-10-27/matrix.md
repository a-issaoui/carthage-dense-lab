# Determinism matrix (ROADMAP V2), measured

Model `qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin`, recommended launch flags, `build/carthage-native`. Classes: A bit-identical; B different but reproduces itself bit-exactly; D runtime nondeterminism. Across processes: detcheck fp32 logits (4 prompts x 4 rows, synthetic ids), detgen 4 users x 256 greedy tokens + logits digest, detjoin tokens; every process's in-process axes.

## fp16

| axis | class |
| --- | --- |
| process restart (identical configuration) | A |
| max_len 2304 -> 4096 | A |
| OMP threads default -> 1 | A |
| threads bound -> unbound | A |
| in-process: 1_same_process_repeat | A |
| in-process: 3_batch_size_K_rows_vs_1_row | A |
| in-process: 4_batched_4_prompts | A |
| in-process: 4_batched_4_prompts_reversed_order | A |
| in-process: 5a_prefill_chunk16_vs_chunk512 | B |
| in-process: 5b_eager_vs_graph | A |
| in-process: 6_slot_mirrored_other_slots_busy | A |
| in-process: 7_other_rows_longer_contexts | A |
| in-process: 8_staggered_joins_greedy_tokens | A |
| in-process: 8_staggered_joins_logits | A |

## kv8v

| axis | class |
| --- | --- |
| process restart (identical configuration) | A |
| max_len 2304 -> 4096 | A |
| OMP threads default -> 1 | A |
| threads bound -> unbound | A |
| in-process: 1_same_process_repeat | A |
| in-process: 3_batch_size_K_rows_vs_1_row | A |
| in-process: 4_batched_4_prompts | A |
| in-process: 4_batched_4_prompts_reversed_order | A |
| in-process: 5a_prefill_chunk16_vs_chunk512 | B |
| in-process: 5b_eager_vs_graph | A |
| in-process: 6_slot_mirrored_other_slots_busy | A |
| in-process: 7_other_rows_longer_contexts | A |
| in-process: 8_staggered_joins_greedy_tokens | A |
| in-process: 8_staggered_joins_logits | A |

## kv8

| axis | class |
| --- | --- |
| process restart (identical configuration) | A |
| max_len 2304 -> 4096 | A |
| OMP threads default -> 1 | A |
| threads bound -> unbound | A |
| in-process: 1_same_process_repeat | A |
| in-process: 3_batch_size_K_rows_vs_1_row | A |
| in-process: 4_batched_4_prompts | A |
| in-process: 4_batched_4_prompts_reversed_order | A |
| in-process: 5a_prefill_chunk16_vs_chunk512 | B |
| in-process: 5b_eager_vs_graph | A |
| in-process: 6_slot_mirrored_other_slots_busy | A |
| in-process: 7_other_rows_longer_contexts | A |
| in-process: 8_staggered_joins_greedy_tokens | A |
| in-process: 8_staggered_joins_logits | A |

