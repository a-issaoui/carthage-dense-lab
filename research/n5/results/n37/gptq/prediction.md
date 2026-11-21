# GPTQ on KAT's dense classes at 4 bits (G742), written 2026-11-21 before the run

Offline, CPU only: calibration Grams on general text (wikitext-2 train + Carthage source, 16 x 2,048 tokens, never the
task sets), then four formats scored against the bf16 model's fp32 oracle on S2's five fit tasks (evalfit, 4,759
output tokens). Experts, head, v and embedding stay as in the shipped file.

Reference points, same tasks and scorer [measured, results/n37/format/evalfit.json]: shipped file KL 0.0217;
search on every W4 class 0.0162; dense classes at W8 0.0078. The GGUF on the five held-out tasks: 0.0076.

Predicted [estimate; GPTQ has no measurement on this model]:
| row | dense format | KL | dense bytes read per token |
|---|---|---|---|
| g128m | GPTQ W4 g128, MSE range | 0.013 to 0.016 | unchanged |
| g64m | GPTQ W4 g64, MSE range | 0.011 to 0.014 | +6% (4.25 -> 4.5 bits) |
| g64am | the same with act-order | 0.010 to 0.013 | +6% |
| g64am_qkv8 | the same, dn_qkv at W8 | 0.009 to 0.012 | +6% and +232 MiB |
CPU time [calc from the earlier runs: calib 825 s for 8 sequences, evalfit 415 s per row]: calib 28 min, evalfit
28 min + GPTQ (timed in the dry run), about 1 h 30 in all.

Decision rule, fixed now (KL on the fit tasks, point estimate with the paired interval against the shipped file):
- A row at or under 0.0080 with unchanged or +6% dense bytes: convert it, then Level B on held-out tasks, a decode
  row and one E2E-2 row.
- Best 4-bit row between 0.0080 and 0.0162: it beats the free search; a second round adds W6 / W8 only on the classes
  with the largest remaining error per byte (from this run's per-class Gram error), then the same gates.
- Best row above 0.0162: GPTQ is cancelled for this model; the search on every W4 class is the candidate instead.
Tier: precision. No kernel or dispatch change for g128; g64 on a dense class is an existing kernel path (to be
confirmed in dispatch.json before any file ships, with the VRAM line: +66 MiB [calc]).

## Amendment 2026-11-21 09:50, before any run (audit of the project record, the literature and one DeepSeek answer)
- Calibration is 16 x 4,096 tokens (65k), not 16 x 2,048: twice the tokens (the published standard is 128 x 2,048 and
  small Hessians overfit more as K grows), and sequences as long as the decode context the format is judged at, so
  the attention and linear-attention inputs include long-range positions. CPU time [calc]: about 55 to 65 min.
- A fifth row, g64am_d10 (damping 0.1 instead of 0.01), measures the overfit directly; predicted within 0.001 of g64am.
- Long context is part of the rule. Bytes are judged at the largest served context, where the KV and state take VRAM
  from the expert cache (10 attention layers x 8.4 MB at 4,096 [calc] grow linearly with context): a row that adds
  dense bytes must give its predicted cache blocks and tok/s at 4,096 and at the native context, not only at 4,096.
  Fidelity is confirmed after conversion on agent transcripts with prefixes of 8k tokens and more (Level B, KL), not
  only on the 40-token fit windows.
- Round 2, if the best row lands between 0.0080 and 0.0162: W5 / W6 on the worst classes by KL per byte before any
  W8, then the quantised-input correction (GPTAQ) and a least-squares scale re-fit, one row each.
- Before any GPU row of a converted file: bit-exact round trip against the GPTQ codes, head width audit, header check.

## Read 2026-11-21 11:15: fidelity by token type (span_breakdown.py, span_breakdown.json) [measured]
Level B rows already on disk (5 tasks, 7,766 positions, 55 calls, teacher-forced on recorded transcripts), KL to bf16:

| class | n | shipped W4: KL mean | share of KL | top-1 agreement | GGUF: KL mean | top-1 agreement |
|---|---|---|---|---|---|---|
| call tags | 1,663 | 0.0045 | 3% | 0.996 | 0.0036 | 0.997 |
| tool name | 94 | 0.0266 | 1% | 0.979 | 0.0070 | 1.000 |
| parameter key | 138 | 0.0166 | 1% | 0.986 | 0.0075 | 0.986 |
| Edit old / new string | 1,757 | 0.0264 | 21% | 0.977 | 0.0110 | 0.985 |
| other parameter values | 3,783 | 0.0350 | 61% | 0.970 | 0.0072 | 0.986 |
| prose | 331 | 0.0784 | 12% | 0.906 | 0.0156 | 0.973 |

Reading: the call structure is already at the GGUF's level; the loss is in content (command text, Edit strings, prose),
spread over the positions and not confined to near-tie tokens. This is the pattern of a loss in the dense classes, not in
the head: the 6-bit head (C3) is not indicated and is not run unless a round-1 row leaves the content classes behind.
Each round-1 candidate that reaches Level B is read by this table. Limits: 14 Edit values, 94 tool names, no thinking
spans in the data.

## Round 1 read 2026-11-21 13:18 [measured, /var/tmp/kat_gptq/evalfit/evalfit.json; fit tasks, 8,905 positions]
| row | predicted KL [estimate] | measured KL | delta NLL | top-1 changed |
|---|---|---|---|---|
| shipped (plain W4 g128) | | 0.0217 | | |
| s_all (search, every W4 class incl. experts and head) | | 0.0162 | 0.0203 | 1,133 |
| g128m | 0.013 to 0.016 | 0.0214 | 0.0102 | 1,206 |
| g64m | 0.011 to 0.014 | 0.0136 | 0.0120 | 1,170 |
| g64am | 0.010 to 0.013 | 0.0157 | 0.0129 | 1,149 |
| g64am_d10 | within 0.001 of g64am | 0.0163 | 0.0136 | 1,137 |
| g64am_qkv8 | 0.009 to 0.012 | 0.0151 | 0.0152 | 1,130 |
| d8 (the eight classes at W8) | | 0.0078 | 0.0044 | 965 |

Reading by the fixed rule: the best row (g64m, 0.0136) is between 0.0080 and 0.0162: round 2. No row reaches 0.0080.
Prediction misses (more than 15%), to be explained before any claim:
- g128m: GPTQ at group 128 gives no KL gain over the shipped file (0.0214 against 0.0217), though its delta NLL is the
  lowest. The gain of g64m may come from the group, not from GPTQ: not separated by round 1.
- the activation-aware range (`a`) is worse than the MSE range alone (0.0157 against 0.0136), and more damping is no better.
- dn_qkv at W8 on top of g64am gains 0.0006 only.
- Round 1's rows leave the experts and the head at plain rounding, while s_all searched them too: the rows are not
  like for like with 0.0162. The five KL values differ by less than their task-level intervals; top-1 changes move by 6%.

## Round 2 (rows_gptq2.json; same Grams, CPU only, about 50 min), written before the run
Every row adds the search on experts and head (zero speed cost), so rows compare with s_all:
| row | what it separates | predicted KL [estimate] |
|---|---|---|
| r64s_xs | group 64 with the search and no GPTQ: is GPTQ needed at all | 0.014 to 0.016 |
| g64_xs | GPTQ on the min/max grid | 0.013 to 0.016 |
| g64m_xs | round 1's best, like for like | 0.011 to 0.013 |
| g64m_qkv8_xs | dn_qkv at W8 on the best row | 0.010 to 0.012 |
| g64m_attn8_xs | q, q_gate, k, o at W8 (10 layers) on the best row | 0.010 to 0.012 |

Rule, fixed now: the lowest-cost row within 0.001 of the best is the candidate (no GPTQ beats GPTQ; W4 beats W8). If
the candidate is at or under 0.0125 (a 40% cut of the shipped file's 0.0217) it is converted and goes to Level B, the
launch-count test (G749), the decode row and one E2E-2 row. If no row is under 0.0150, the dense group-64 work is
cancelled and search on every W4 class ships (0.0162, no kernel or launch change). 0.0080 is not reachable at W4 on
this evidence; the GGUF's 0.0076 is bought with 2.6 GB more bytes (G741).
