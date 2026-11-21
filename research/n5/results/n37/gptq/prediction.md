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

## Round 2 read (2026-11-21 15:30, 8,905 positions, experts and head searched in every row) [measured]
| Row | KL | delta NLL | top-1 changed | Predicted KL [estimate] | Verdict |
|---|---|---|---|---|---|
| r64s_xs (search, group 64, no GPTQ) | 0.0131 | 0.0082 | 1,064 | 0.014 to 0.016 | better than predicted |
| g64_xs (GPTQ) | 0.0145 | 0.0094 | 1,143 | 0.013 to 0.016 | inside |
| g64m_xs (GPTQ, MSE range) | 0.0159 | 0.0105 | 1,132 | 0.011 to 0.013 | miss (22% above the range) |
| g64m_qkv8_xs | 0.0122 | 0.0119 | 1,050 | 0.010 to 0.012 | 2% above |
| g64m_attn8_xs | 0.0138 | 0.0130 | 1,054 | 0.010 to 0.012 | miss (15% above) |

The misses have one cause: the prediction took round 1's GPTQ-with-MSE row as the best dense method. Like for like, the
importance-weighted search beats GPTQ at group 64 (0.0131 against 0.0145), and the MSE range makes GPTQ worse, not
better (0.0159). Group 64 is the gain (0.0162 at group 128 with search on every class -> 0.0131); GPTQ adds nothing
over search on this model with general-text Grams. **GPTQ for the W4 dense classes is cancelled** (the tool stays for
widths search cannot write). By the rule the candidate is `r64s_xs`: it is within 0.001 of the best row and costs no
W8 class. It sits between the rule's two bounds (0.0125 convert, 0.0150 cancel), so round 3 decides with the widths.

## Round 3: 5 and 6 bits, plain group 64, the shipped format in the same run (written before the run)
Same calibration, Grams, positions, reference and scorer as rounds 1 and 2. Rows (experts and head searched, except
`ship`): `ship` (the shipped format, the control), `p64_xs` (plain min/max at group 64), `r64s_xs` (round 2's final,
reused), `w5_xs` / `w6_xs` (the eight dense classes at 5 / 6 bits, GPTQ plain, group 64: search cannot write these
widths), and 5 bits on one class group at a time over the `r64s_xs` base: `w5_qkv`, `w5_z`, `w5_out`, `w5_attn`
(q, q_gate, k, o), `w5_shared`.
Cost [calc]: +1 bit on all eight classes (1,395 M weights) = 166 MiB = 104 cache blocks; +2 bits = 333 MiB = 209;
dn_qkv alone 60 MiB (38 blocks), dn_z or dn_out 30 (19), the attention four 31 (20), shared 15 (9). Group 64 instead
of 128 on the eight classes: 42 MiB (26 blocks).
Predicted KL [estimate]: ship 0.0217 +- 0.0005 (it must reproduce); p64_xs 0.015 to 0.017; w5_xs 0.0100 to 0.0115;
w6_xs 0.0088 to 0.0100; w5_qkv 0.0115 to 0.0125; each other single group within 0.0006 below 0.0131.
Wall [estimate]: 9 new rows x 9.5 s + 40 s of quantisation per layer = about 125 s per layer, 85 min.
Rule, fixed now: a wider row is taken forward only if its KL is at most 0.0111 (0.002 under the best W4 row) and its
gain per added MiB is the best among the wider rows; every row reports KL gained per added resident MiB against
`r64s_xs` and its absolute difference from `ship`. If no wider row qualifies, `r64s_xs` is converted as it is.
The decision between candidates is then one decode row and one task row, not the KL alone.

## The 32,768 window on the candidate file (G626 a), written 2026-11-21 19:26 before the run
One more step in the GPU check: the new file loaded at max_len 32,768 with the same device target, rows 12, 4,031 (twice),
24,447 and 30,813 (the prompt's length), 129 greedy tokens each. One visit; the 24,576-window rows of the same file
come from the ABBA step.
Predicted: K/V 640 MiB against 480 [calc: 20,480 B per position]; 160 MiB = about 100 fewer expert blocks [calc: 1.59 MiB
per block]; decode at 4,031 rows 1 to 4% lower and at 24,447 rows 1 to 4% lower than at the 24,576 window [estimate: the
block count's share of the hit rate]; decode at 30,813 rows 18 to 20 tok/s [estimate, G626]; cold prompt pass at 30,813
rows 3 to 5.5 min [estimate: quadratic attention part from 99 s at 24k]. Tokens at equal rows identical between windows.
Rule, fixed now: 32,768 becomes the served window if it loads within the cap, the tokens are identical, and decode at
4,031 and 24,447 rows drops by no more than the ABBA step's own spread between visits or 3%, whichever is larger.
Otherwise 24,576 stays and the cost is recorded. 64k (int8 K/V) is not built before 2026-11-24.
Revised 20:03, after the dry run's load lines and before the timed run: the K/V cache is elastic in steps of 1,024
positions ("1322 expert blocks at 1024 positions, 1034 at 24576" at the 24,576 window; "1322 at 1024 ... 933 at 32768" at
the 32,768 window), so the window takes expert blocks only as the context grows. Revised prediction: the block count,
the tokens and decode at 4,031 and 24,447 rows are the same at both windows within the visits' spread; only the row at
30,813 pays (about 955 blocks [calc: 1322 - 30 steps * 12.6]). The first prediction above stays as written: it was wrong
about the mechanism. Also from the dry run [measured]: the new file loads with 1,322 blocks against 1,348 (26 fewer,
as predicted), and the file is 41.7 MiB larger (predicted about 42).

## Read-out of the GPU check, 2026-11-21 20:00 to 21:06 (gpu_check/, rc 0) [measured unless marked]
Old = kat-dev.cbin, new = kat-dev-g64s.cbin, the same binaries, each row visited twice.
| | old | new | predicted |
|---|---|---|---|
| KL to bf16 on the engine (Level B, five tasks) | 0.0280 | 0.0149 | lower (offline 0.0217 to 0.0131) |
| top-1 agreement | 97.48% | 98.09% | none written |
| extra NLL | 0.0173 | 0.0091 | none written |
| expert blocks at load | 1,348 | 1,322 | 26 fewer |
| launches per token | 966 | 966 | unchanged |
| GPU part of a token, ms (rows 12 / 4,031 / 4,031 / 24,447) | 8.81 / 9.04 / 8.53 / 16.78 | 9.34 / 8.84 / 8.86 / 17.22 | +0.26 ms [calc]; measured +0.28 mean |
| decode tok/s, same rows | 29.6 / 30.8 / 36.8 / 22.0 | 36.0 / 27.25 / 31.46 / 22.68 | within 1%: not checkable, below |

- Tokens: each file repeats itself exactly; the two files differ from token 3, 7, 7 and 106 of 129. Different text
  routes different experts, and the whole tok/s difference (+22%, -11%, -14%, +3%) is in the CPU-expert time
  (old 18.99 / 18.54 / 14.21 / 24.11 ms, new 13.18 / 22.89 / 18.50 / 22.47 ms). The "within 1%" prediction was
  written for a quantity a free-running decode cannot measure across two files (G757). Judged by the GPU part
  (+0.9%) and the launch count: the format costs about 1%. No speed claim in either direction.
- Window 32,768 on the new file (G626 a): tokens identical to the 24,576 window on the four shared rows; decode
  36.13 / 27.07 / 31.24 / 22.53 tok/s, 0.4 to 0.7% under the 24,576 window; at 30,813 rows 22.3 tok/s (predicted 18 to
  20 [estimate]: 12 to 24% over, the estimate had no model of the elastic K/V and is not a calibrated prediction) and
  a cold TTFT of 170.7 s (predicted 180 to 330). The rule (loads, identical tokens, drop of 3% or less) passes.
  Not recorded: the peak VRAM at 30,813 rows (the check logged blocks, not the peak; G758). The task row at this
  window peaked at 3,586 MiB under the 3,600 MiB kill line, at task-sized contexts only.
- `load_before` in decode.json and window.json is read after each run and shows the run's own load (G759).
Decision: with the task row (prediction_taskrow.md, 25 of 32) the final configuration is kat-dev-g64s.cbin at 32,768.
