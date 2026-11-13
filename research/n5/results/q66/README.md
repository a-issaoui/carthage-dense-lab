# Queue 66: the gates of G274's pa2 flip (FIXES G274, G284 route 2), 2026-11-13

Script: `research/n5/gpu_queue66.sh`; design and its rule: `research/n5/plans/2026-11-13_g274_fp16_prefill_pa2.md`;
verdicts: `ab/verdict.json`, `q7/ppl_gate.json`, `q7/long_gate.json`, `q7/gsm8k_look1.json`, `q7/gsm8k_look2.json`
(`bench/baselines/gsm8k.py pooled`). Stamps: `research/n5/results/gpu_queue.log` (05:35:23 - 11:20:19, git 9049b19).

## Question
Does the 7B's fp16 prefill attention move from PA1 to PA2 by default (`CARTHAGE_BPTS_PREFILL_ATTN=pa2`, tier
reassociation)? Predeclared: PASS on every gate flips the default; any FAIL keeps pa1.

## Result (rc 1) [measured]
| gate | result |
|---|---|
| unit tests | PASS |
| fp16 guard (3,952 / 8,048 / 9,900 under pa1 == q63 Q6 fp16 tokens) | PASS: q63 / q65's fp16 baselines are valid on this binary |
| NLL guard (8 ppl windows + one 12,288 window under pa1 == q63's fp16 NLL) | PASS |
| K3 == K0 at the 10,240 cap under pa2, 3 rounds, and round-to-round equality | PASS |
| TTFT A/B, 5 interleaved rounds, 3 lengths, per-second foreign-CPU sampling | PASS, no disturbed row (table below) |
| long NLL W 12,288 vs fp16 / PA1, +0.05 nats | PASS: wt2 +0.00041 [-0.00034, +0.00109], src -0.00006 [-0.00052, +0.00045] |
| ppl512, 583 windows vs fp16 / PA1 | PASS: d_nll -0.00002 [-0.00024, +0.00020]; greedy agreement 98.54% |
| GSM8K look 1, D (619): -0.48 [-2.10, +0.97] | CONTINUE |
| GSM8K look 2 (final), C + D (1,119): **-0.98 [-2.23, +0.18]** | **FAIL** (non-inferiority at -2.0 not shown) |

TTFT (medians of 5; ratio = median of the paired ratios, 95% CI):
| prompt tokens | pa1 | pa2 | ratio | predicted pa2 [calc] | miss |
|---|---|---|---|---|---|
| 3,952 | 16.13 s | 11.76 s | 0.727 [0.714, 0.730] | 11.7 s | +0.5% |
| 8,048 | 46.68 s | 28.13 s | 0.602 [0.595, 0.603] | 28.0 s | +0.5% |
| 9,900 | 65.87 s | 37.29 s | 0.566 [0.562, 0.567] | 37.5 s | -0.6% |

Peak VRAM 3,058 MiB in both pa2 GSM8K runs, equal to the fp16 / PA1 runs (no allocation, as predicted).

## Decision (as written before the queue)
**pa1 stays the 7B's served default. pa2 stays an opt-in capability.** The -2.0 margin is not loosened. Nothing served
changes, so no dispatch selection or VRAM model changes; the documents that said "until queue 66" now carry the outcome.

## What the GSM8K failure shows (`overlap.py` -> `overlap.txt`)
Per set, correct of n:
| set | fp16 / PA1 (baseline) | pa2 (this queue) | KV8V-A (queue 65) |
|---|---|---|---|
| D (619) | 525 (84.81%) | 522 (84.33%) | 520 (84.01%) |
| C (500) | 428 (85.60%) | 420 (84.00%) | 421 (84.20%) |

Paired on the 1,119 items:
| pair | wins | losses | delta | sign p |
|---|---|---|---|---|
| pa2 vs fp16 / PA1 | 14 | 25 | -0.98 | 0.108 |
| KV8V-A vs fp16 / PA1 | 16 | 28 | -1.07 | 0.096 |
| pa2 vs KV8V-A | 20 | 19 | +0.09 | 1.000 |

1. **KV8V's gap was PA2's (G332).** pa2 and KV8V-A share 16 losses and 6 wins against the baseline (0.63 and 0.20
   expected if they were independent) and are even against each other. KV8V prefills on PA2 kv8, so both arms carry the
   same PA1 -> PA2 change; the int8 V on top of it adds nothing measurable here. Queue 65 and queue 66 are one finding
   on correlated arms, not two independent failures.
2. **Real cost or the baseline's draw: not decided (G333).** NLL is neutral to +-0.0002 nats over 583 windows and at
   12,288 tokens, so PA2 loses no logit quality on average. Greedy agreement is still only 98.5% per token (the A8
   activation quantiser amplifies reassociation-level differences), and that flips ~3.5% of GSM8K items in either
   direction (39 discordant of 1,119). Every candidate so far is paired against the same single fp16 / PA1 run on the
   same items. 14 / 25 is what a real ~1-point cost looks like, and also what a neutral change gives in this
   direction about once in twenty (one-sided sign p 0.054).
3. **The gate's operating points** (`gate_power.py` -> `gate_power.txt`, at the measured discordance) [calc]:
   a true effect of 0 fails 7.3% of the time, -0.5 fails 27%, -1.0 fails 59%, -2.0 fails 96%. The gate does what it was
   set to do; a baseline that sits ~1 point high would make every later reassociation-tier lever fail more often than not.
4. **Process (G335).** At 259 of C's 500 items the partial pooled read was -0.46 [-1.71, +0.80] and was reported as
   "likely passes"; C's last 241 items went 3 wins / 10 losses. Partial looks are reported as numbers and the remaining
   swing only.

## Next
- G333: the replication first planned here is withdrawn as underpowered (~2,740 paired items, ~16.6 h, to separate 0
  from -1.0 [calc]). The redesigned gate (`research/n5/plans/2026-11-13_g333_reassociation_gate.md`) was reviewed by
  Codex and **not adopted**: a gate written after this failure cannot promote pa2. This verdict stays binding: pa1 is
  the default, pa2 opt-in. Its diagnostics (equal fp64 error, flips split 431 / 457 on general text) are neutral but
  do not bound GSM8K. The open question moves to FIXES G343, a preregistered replication on unseen items after MoE.
- The speed list continues with G271 (prefix reuse), then the levers that keep PA1's numerics (G288 and G289 are
  byte_identical), per the Order in FIXES.md.
