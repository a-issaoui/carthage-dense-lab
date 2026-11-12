# N5 G208 stage 1: engine-change predictions (2026-11-11, written before the engine edit)

CLAUDE.md rule 1 (predict before changing code). The model: qwen2.5-7b-bpts (L 28, NH 28, KVH 4, D 128, G 7, H 3584,
V 152064), GTX 1650 (14 SMs, ~192 GB/s peak). Design: research/n5/plans/2026-11-11_g208_stage1_design.md (B.2, G.1-G.3).
Every number here is [calc] (arithmetic from the code / tools/vram_model_bpts.py) unless labelled otherwise. The
measurements that close the loop (Q5 capacity, Q6 family A/B timing, nsys / ncu) are the stage-1 queue's, not this step's.

## 1. Bytes moved per step (attention + cache only; the weight / CPU-residual traffic is unchanged by stage 1)

One cached position, all 28 layers:
- fp16: K 1,024 B + V 1,024 B per layer = 56 KiB / token.
- KV8V: K fp16 1,024 B + V int8 512 B + V scales 4 x 4 x 2 = 32 B per layer = 42.875 KiB / token (-23.4%).

DRAM bytes read per pass at context T (all layers; one read of the prefix unless stated):

| path | T = 4,096 | 8,192 | 10,240 | 13,696 |
|---|---:|---:|---:|---:|
| fp16 today: O18b (verify, 1 read for M <= 4) / one-row decode | 224.0 MiB | 448.0 | 560.0 | 749.0 (does not fit) |
| KV8V family B: kv8-rows (M <= 4, one slot) / decode_attention_kv8 M = 1 | 171.5 | 343.0 | 428.8 | 573.5 |
| KV8V family A: DT1 one row (K0) | 171.5 | 343.0 | 428.8 | 573.5 |
| KV8V family A: DT1R, K3 4-row verify, no cross-row L2 reuse | 686.0 | 1,372.0 | 1,715.0 | 2,293.8 |
| KV8V family B: decode_attention_kv8 M > 4 (re-read per row, e.g. copy drafts of 5-16 rows) | M x 171.5 | M x 343.0 | M x 428.8 | M x 573.5 |

At ~165-173 GB/s (85-90% of peak) a K3 verify pass's attention at 10,240 takes ~2.6 ms (family B) vs ~3.4 ms (fp16
O18b) vs up to ~10.4 ms (family A, DT1R, worst case). Writes per verify row: K 1,024 B + V 512 B + scales 32 B per layer
(was 2,048 B): -23%. Draft step (gqa_kv8v): reads the main rows t < split once per KV head (42.875 KiB / token instead
of 56) plus the fp16 ring (<= 64 rows, unchanged).

Roofline: attention is DRAM-bound in every path above (arithmetic intensity < 2 FLOP / B at T >= 4,096: ~2 x H x D
FLOPs per position per row against 1,568 B per position per layer). The decode step as a whole stays CPU-residual-bound
(the 7B's verify waits ~24 ms per pass on the CPU residual), so the attention saving is expected to show as
>= 1.00x K3 tok/s at 8,192 / 10,240, not as a proportional speed-up (design I.6 speed gates).

## 2. Launches and synchronisation

Unchanged in every path, per layer: verify rope + attention = 2; prefill rope + attention = 2; draft ring + part +
merge = 3 (rows variant: ring + rows = 2). No new synchronisation: the family-A part count of the one-row DT1 is chosen on
the host from the staged positions (BPTS verify is never graph-captured). The draft graphs capture the KV8V kernels
with the slot's scale pointer (rebuilt per slot as today).

## 3. VRAM (tools/vram_model_bpts.py after this change; after-load = model + the measured 3.9 MiB offset; 1 slot, LO 0)

| max_len | fp16 (unchanged) | KV8V family B | KV8V family A (P 3) | KV group fp16 -> KV8V |
|---:|---:|---:|---:|---:|
| 4,096 | 3,221.8 MiB | 3,169.8 | 3,171.8 | 224 -> 172 MiB |
| 8,192 | 3,449.8 | 3,345.8 | 3,347.8 | 448 -> 344 |
| 10,240 | 3,567.8 ([measured] X5) | 3,437.8 | 3,437.8 | 560 -> 430 |
| 12,288 | 3,679.8 (> 3,600 cap) | 3,523.8 | 3,523.8 | 672 -> 516 |
| 13,696 (the expected cap) | 3,791.8 | 3,583.8 | 3,583.8 | 784 -> 576 |

- Rule: after-load + 16 <= 3,600 MiB. Candidate caps: 13,696 (family B, or A at P <= 3), 13,632 (P 7), 13,504 (P 32)
  (tests/test_bpts_kv8v_vram.py::test_kv8v_capacity_candidates). The margin at 13,696 is 0.2 MiB: Q5 decides.
- Family A's DT1 scratch + tickets at P 3: 698,880 + 256 B; at <= 8,192 it opens a 2 MiB chunk, from 10,240 on it fits a
  gap of the earlier chunks (0.0 MiB).
- fp16 mode keeps its per-layer allocations: VRAM byte-identical to the Q0a baseline (rollback gate I.6).
- G233: PF-OV's lo_stage2_ (8.09 MiB -> a 10 MiB region) is now modelled; ENGINE_INIT_MIB drops 14.0 -> 4.0, every total
  unchanged at a fixed configuration; a CARTHAGE_PF_OVERLAP=0 load is predicted 10.0 MiB lower.

## 4. Numerics tier of each path

| path | tier | vs |
|---|---|---|
| CARTHAGE_BPTS_KV unset / fp16 | byte_identical | the Q0a pristine binary (digests, tokens, after-load VRAM) |
| KV8V V quantisation (rope_kv8 writer, k8 = false) | precision | the fp16 cache (the mode) |
| PA2_kv8 prefill (> 16 rows) | reassociation | decode_attention_kv8 (the per-position kernels) |
| family B decode / verify: decode_attention_kv8 (M = 1 U 4, M > 1 U 1) | precision (via the cache) | fp16 decode_attention |
| family B kv8-rows (M <= 4, one slot) | byte_identical | decode_attention_kv8 M > 1 [measured: 0 / 864, native/test_kv8_rows_ref] |
| family A DT1 one row / DT1R rows | reassociation | decode_attention_kv8; DT1R == one-row DT1 byte-identical [measured: 0 / 810, test_dt1_g208 rows] |
| PERM ring writers | byte_identical | the natural ring, permuted [measured: 0 / 262, test_bpts_kv8v_ref ring] |
| KV8V draft attention (gqa + merge, rows) | precision (drafts only; verified tokens unchanged) | the fp16 draft kernels |

K3 == K0 holds within each family (one family per engine; every verify row runs the same per-row arithmetic), so the
KV8V output is exact greedy decoding of the KV8V model.

## 5. What closes the loop (the queue, not this step)

- Q5: after-load / peak at the candidates (prediction above, +-2 MiB).
- Q6: family A vs B K3 tok/s at 4,096 / 8,192 / 10,240; nsys: the attention kernel time per verify pass vs section 1
  (a miss > 15% is a model bug); ncu L2 hit rate on DT1R at 10,240 (the "no cross-row reuse" assumption).

## 6. Measured in this step (2026-11-11 / 12, this tree, GTX 1650, under tools/measuring_lock.py; correctness only)

No timed row was run here (the speed and capacity rows are the queue's: Q5 / Q6). What was measured:

| prediction | measured | status |
|---|---|---|
| fp16 mode byte_identical to Q0a (digests, tokens, after-load VRAM) | test_fp16_rollback_{unset,explicit}: K3 / K0 tokens sha256 + logits fnv64 at 600 / 5,000 / 9,900 and process_after_load_mib equal to research/n5/results/g208/q0a/expected.json [measured] | holds |
| kv8-rows byte_identical to decode_attention_kv8 M > 1 and to one-row U 4 | native/test_kv8_rows_ref: 0 / 864 [measured] | holds |
| PERM ring writers byte_identical (a permutation) | test_bpts_kv8v_ref ring: 0 failures / 262 writes [measured] | holds |
| rope_kv8 writer = host RoPE + quantiser, nothing else written | test_bpts_kv8v_ref write: 0 failed checks, 0 stray bytes [measured] | holds |
| KV8V draft variants within fp64 tolerance, natural output order | test_bpts_kv8v_ref draft: 0 / 540 [measured]; memcheck 0 errors | holds |
| DT1R == one-row DT1 at G 7 / KVH 4; attention-only == fused | test_dt1_g208 rows 0 / 810, attn_only 0 / 54, mixed_null 6 / 6 refused [measured] | holds |
| K3 == K0 within each family (exactness) | tokens + per-position logits digests equal at 600 / 4,000 / 9,900 / 12,000 / 13,496 + 128 and to the end of a 13,696 context, both families; ring wraps 62-66 / 126-130; prefill tails 1 / 16 / 17 / 128 rows at the cap [measured, test_bpts_kv8v_engine.py 60 / 60] | holds |
| the KV8V engine fits at max_len 13,696 (1 slot, LO 0) | every engine row above ran at max_len 13,696 on the 4 GiB GPU [measured; the peak itself is Q5's] | consistent |
| the VRAM model's allocation list = the engine's dmallocs | the fault-injection sweep ends at exactly model count + 1 in both families (tiny model) [measured] | holds |
| family probe: P 3 at bps 1 on 14 SMs (correction c) | startup line `BPTS KV8V: family A, SMs 14, bps 1, PS 1, PL 3, MINPOS 1024` [measured] | holds |
| draft acceptance not lost (I.3) | test_draft_acceptance_is_not_lost passes in both families (>= fp16 - 5 points at 4,000 tokens) [measured] | holds |

Open (the queue): Q5 after-load / peaks vs section 3; Q6 family A / B tok/s and the nsys attention time per pass vs
section 1 (the 15% rule); the ENGINE_INIT_MIB 4.0 re-measure (G233).
