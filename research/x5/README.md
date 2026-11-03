# X5: the search for 5x (research branch `research/x5`, opened 2026-10-31)

Goal set by the user: at least 5x llama.cpp on every axis at the same quality. This file states what the hardware
allows, which levers can reach 5x on which axis, and every screen with its result (failures included). Nothing here is
a claim until it passes the main repository's gates (`docs/GATES.md`) and is merged.

## 1. The arithmetic (calculated)

Single-user decode reads every weight once per forward pass. With B bytes read per pass, measured read bandwidth BW
(188.1 GB/s), achieved fraction eta, tau tokens produced per pass and c(R) the cost of a pass that verifies R rows
relative to a one-row pass:

    tokens/s = tau * eta * BW / (B * c(R))

Against llama.cpp (eta_l, B_l, one token per pass):

    ratio = (tau / c(R)) * (eta / eta_l) * (B_l / B)

Measured today (`reports/performance/ROOFLINE.md`, `reports/baselines/RESULTS.md`): (eta / eta_l) * (B_l / B) =
1.5-1.7 (Qwen2.5-1.5B 1.69x, 3B 1.50x). So **5x needs tau / c(R) >= 3.0-3.3**, unless bytes or efficiency move:

- **efficiency:** eta is 65-83%; even 100% leaves at most 1.2-1.5x more;
- **bytes at the same quality:** every sub-4-bit route tried here failed its quality screen (RESEARCH_LOG Phase E,
  vector PTQ, ADMM W3, W3-LUT); the realistic margin is ~10-20% (Q4, autoquant);
- **tokens per pass:** exact speculation from non-learned sources. The output is the plain greedy output, token for
  token, so quality is identical by construction. This is the only lever with a 3x+ ceiling, and only where the
  text being written already exists somewhere (prompt, earlier turns, earlier requests).

Consequence, stated up front: on free-form text with no repetition (open chat, fresh math reasoning) no known
non-learned exact method reaches 3x tokens per pass; learned drafters (EAGLE, Medusa) are excluded by
`docs/INFERENCE_ONLY_SCOPE.md`. 5x there is not reachable at equal quality on this card; the honest target there is the
existing 1.5-1.7x plus whatever B1 recovers.

## 2. Axes and levers

| Axis | Today vs llama.cpp (measured) | Lever toward 5x | Ceiling (calculated) |
| --- | --- | --- | --- |
| Decode, repetitive work (code edits, agents, RAG, JSON) | 1.5-1.7x plain; lookup opt-in | B1: better exact proposers (suffix match, trees, cross-request history) | B1 replay below |
| Decode, free text (chat, math) | 1.5-1.7x | B1 small gains; nothing else in scope | ~1.7-2x |
| TTFT, repeated prefix (agent turns, chat history, system prompts) | 4.1-4.8x cold | P4 prefix cache: only the new tail is prefilled | >10x on multi-turn agents (tail / full prompt) |
| TTFT, cold prompt | 4.1-4.8x | S4 prefill (compute bound) | ~5-6x |
| Multi-user throughput | not yet measured vs llama-server | P3 continuous batching + S5 kernels | 8-user ceiling ~2.9x today's own 8-user rate |
| Models larger than VRAM (7B on 4 GB) | 2.3-2.7x historical | L1 port, plus B1 proposers on top | to measure |
| Quality at a speed | same tier gates | spend the speed lead on a larger model (e.g. 3B at llama.cpp's 1.5B speed) | per model |

## 3. Screens

### B1: exact proposal sources (2026-10-31)

Traces: Qwen2.5-1.5B M0 artifact, plain greedy, 512 new tokens max, six workload classes (`b1_traces.py`; code
inputs are this repository's files, passages WikiText-2 validation, math GSM8K set A, zero-shot chat template).
Replay (`b1_replay.py`) is exact for tokens per pass; the speedup column is calculated from a verify-cost model
(1-3 rows = 1.0, 4 = 1.05, 8 = 1.68, 16 = 2.82 one-row passes, from S5's GEMV efficiency) until step 3 measures it.

| Proposer | code_edit | rag | json | math | chat | agent |
| --- | --- | --- | --- | --- | --- | --- |
| P0 lookup k8 (shipped) | 6.39 / x4.05 | 1.44 / x1.38 | 1.81 / x1.72 | 1.31 / x1.28 | 1.10 / x1.09 | 2.96 / x2.45 |
| P1 suffix k8 | 8.38 / x4.77 | 1.66 / x1.56 | 2.16 / x2.00 | 1.45 / x1.40 | 1.15 / x1.14 | 3.48 / x2.78 |
| P1 suffix k16 | 15.22 / x5.53 | 1.66 / x1.55 | 2.18 / x2.00 | 1.45 / x1.40 | 1.15 / x1.14 | 3.97 / x2.91 |
| P2 tree w4 R16 | 14.42 / x5.51 | 1.72 / x1.54 | 2.36 / x1.93 | 1.49 / x1.38 | 1.16 / x1.13 | 3.97 / x2.91 |
| P3 history w4 R16 | 14.64 / x5.51 | 1.71 / x1.49 | 2.63 / x1.95 | 1.56 / x1.33 | 1.17 / x1.12 | 4.21 / x2.93 |

Cells: tokens per pass (exact) / speedup over Carthage's own plain decode (calculated). Multiply by 1.5-1.7 for the
calculated ratio to llama.cpp. Step 3 (`b1_measure.py`) measures P0 on the GPU to check the cost model.

### B1 step 3: measured (2026-10-31)

Shipped lookup (P0) on the same traces, GPU, outputs identical to the recorded greedy traces (`b1_measure.py`,
`results/b1_measure_q15.json`): code_edit x2.95, agent x1.95, json x1.45, rag x1.24, math x1.19, chat x1.06. Replay
with the measured cost curve (below) predicts 3.36 / 2.19 / 1.50 / 1.26 / 1.18 / 1.06: within 2% on short contexts,
~12% optimistic on code_edit / agent (their contexts are 1.1-2.1K tokens; the curve used is the 512 one).

Measured verify cost (`verify_cost.cpp`, `results/verify_cost.txt`), one pass of R rows / one plain decode step:

| Model, context | R=2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- |
| Qwen2.5-1.5B, 512 | 1.23 | 1.40 | 1.79 | 3.04 |
| Qwen2.5-1.5B, 2048 | 1.35 | 1.60 | 2.30 | 4.30 |
| Qwen2.5-3B, 512 | 1.14 | 1.37 | 1.95 | 3.25 |
| Qwen3-0.6B, 2048 | 1.51 | 2.36 | 3.80 | 6.94 |

Profile (nsys, 1.5B, R = 16, context 2048): per pass, attention ~13.4 ms, weight GEMVs ~13 ms, against a 6.7 ms plain
decode step. Calculated floors: weights read once (5.9 ms) plus DP4A work ~0.13 ms per row; attention FMA floor
~2.3 ms at R = 16, context 2048.

### B2a: KV-sharing verify attention, exact (2026-10-31) - negative

`verify_attention_kv1_part_kernel` + merge (opt-in `CARTHAGE_X5_VATT=1`): one warp per (row, head) runs exactly the
reference warp stream, grid over (KV head, stream, pair chunk) so rows of one sequence share K / V lines in L1 / L2.
Bit-identical to the current verify kernel on 98 / 98 random cases (`test_vatt.cu`: rows 2-16, mixed slots, D 64 /
128 / 256, softcap). Not faster: 1.5B context 2048 R = 16 4.23 -> 4.04, R = 2-4 slower; 0.6B R = 16 6.86 -> 5.87, R = 2
1.49 -> 2.48. Reason: attention at these shapes is instruction bound (one warp per pair, the scalar softmax repeated
in 32 lanes per position), not DRAM bound, so sharing reads does not help. Kept opt-in, off. The route that remains
changes the arithmetic order (lanes over positions, flash style) and must then be shared by one-row decode and
prefill to keep speculation identical to plain greedy: a row-count-invariant kernel family, numerics-changing tier.

### B1 step 4: the P1 suffix proposer in the engine, measured (2026-10-31)

`cdense_set_lookup(k, 0)` (ngram 0): draft = what followed the longest earlier repeat (2-16 tokens) of the context's
suffix, adaptive length up to 15 (16-row verify). Exact: `tests/test_dense_lookup.py` (every S6 prompt, k -16 / 16 /
-4, equals plain greedy) and every recorded trace reproduced token for token. Qwen2.5-1.5B M0, GPU, decode tok/s
(`results/b1_measure_q15_p1.json`):

| Class | plain | shipped lookup (P0) | P1 suffix, k <= 15 |
| --- | --- | --- | --- |
| code_edit | 157.3 | 465.6 (x2.96) | **663.0 (x4.21)** |
| agent | 149.3 | 290.4 (x1.94) | **344.5 (x2.31)** |
| json | 162.9 | 235.8 (x1.45) | 263.5 (x1.62) |
| rag | 165.9 | 205.9 (x1.24) | 223.3 (x1.35) |
| math | 172.3 | 204.5 (x1.19) | 215.4 (x1.25) |
| chat | 173.5 | 184.4 (x1.06) | 188.6 (x1.09) |

Replay with the measured 512 curve predicted 5.08 / 2.68 / 1.70 / 1.37 / 1.24 / 1.08 (P1 k16): close on short contexts,
optimistic on the long code / agent prompts (verify cost grows with context; the 2048 curve applies there).
Not yet a claim against llama.cpp: llama.cpp has its own lookup decoding, so the comparison must run it too (P8 rule:
both sides tuned); the same-machine plain llama.cpp Q4_K_M rate for this model is 98.6 tok/s.
