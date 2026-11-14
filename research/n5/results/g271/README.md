# G271: prompt-prefix reuse on by default, the measurement (queues 67 / 67b, 2026-11-13)

Design and decision rule (written before the run): `research/n5/plans/2026-11-13_g271_prefix_reuse_default.md`.
Script S1 (`s1.json`, built by `make_s1.py`): Claude Code's captured bare request (system prompt + Bash / Edit / Read),
3 tasks of up to 4 turns, canned tool results of ~40, ~250 and ~3,000 tokens, gaps of 50 ms and 2 s. Driver
`q67_arms.py` (Codex rounds 1-3), loop `tools/messages_loop.py`. One server start per arm and pass, 3 interleaved passes
(A B C D / D C B A / A B C D). Records: `q67/<engine>/p<pass>/<arm>.json` + server stderr + nvidia-smi at 1 s.

## Result [measured, medians of 3 passes; totals over the script's turns]
| engine | arm | client TTFT | server TTFT | wall | max wait (client - server) | rows prefilled | GPU busy | peak MiB |
|---|---|---|---|---|---|---|---|---|
| 7B (BPTS, CR1) | OFF | 60.48 s | 60.44 | 82.89 | 0.007 | 16,605 | 71.6 s | 3,572 |
| | R | 18.70 | 18.66 | 41.28 | 0.007 | 4,082 | 30.1 | 3,572 |
| | **W200** | **18.25** | 18.21 | **40.83** | 0.008 | 3,980 | 31.1 | 3,572 |
| | W0 | 19.29 | 17.93 | 41.98 | **1.044** | 3,852 | 32.3 | 3,572 |
| 1.5B (dense, align 512) | OFF | 8.53 | 8.50 | 17.05 | 0.006 | 14,668 | 13.0 | 1,528 |
| | R | 3.66 | 3.63 | 12.18 | 0.008 | 5,452 | 8.2 | 1,528 |
| | **W200** | **3.17** | 3.14 | **11.69** | 0.005 | 4,940 | 8.5 | 1,528 |
| | W0 | 3.30 | 2.88 | 11.82 | 0.296 | 4,428 | 8.8 | 1,528 |
| 3B (dense, align 512) | OFF | 29.01 | 28.97 | 41.45 | 0.006 | 24,155 | 35.4 | 2,546 |
| | R | 10.28 | 10.24 | 22.72 | 0.006 | 7,771 | 16.8 | 2,546 |
| | **W200** | **9.43** | 9.39 | **21.87** | 0.006 | 7,259 | 17.8 | 2,546 |
| | W0 | 9.88 | 9.44 | 22.32 | 0.142 | 7,259 | 18.5 | 2,546 |

- **Exactness:** every arm's answers (text, tool calls, stop reason, output token count) equal OFF's on every turn of
  every pass, on all three engines (`compare.json`).
- The dense engines ran at 512-row alignment: their 64-row validation record does not match this build (G337).
- VRAM: peak equal across arms on every engine (no allocation, as predicted). The warm costs ~1 s of GPU time per
  script (W200 vs R) and pays it back in TTFT.

## Decision, by the predeclared rule
1. Exactness: holds everywhere.
2. Reuse on: R / OFF TTFT = 0.31 (7B), 0.43 (1.5B), 0.35 (3B), all <= 0.85.
3. Warm on: W200's TTFT and wall are below R's on every engine.
4. Delay: W0's wall is above W200's on every engine, and its requests wait behind the immediate warm (client TTFT up
   to 1.04 s above the server's on the 7B; the rule allows 0.1 s). **W200.**

**Default since this commit: `--reuse 64` and warm after 200 ms, on every engine** (the 7B's CR1, the dense engines'
64 / 512 alignment). Off switches: `--reuse 0` (both off), `--no-warm`. On S1 the 7B's total TTFT drops 60.5 -> 18.3 s
(-70%) and the task wall time 82.9 -> 40.8 s (-51%).

## Cost model check (7B, `ttft_predicted_s` per turn)
Turns with more than 100 prefilled rows (57): measured / predicted - 1 between -1.8% and +5.3%: within 15%. Turns
of a few reused-prompt rows run 0.29-0.34 s against 0.38-0.50 predicted: the constant 0.32 s plus the quadratic term
over-counts a near-zero prefill. Those turns are excluded by the rule (< 100 rows); the model's constant for a reuse
turn is ~0.27 s [measured], recorded for the next calibration (FIXES G271).

## What stays open
- G316: W0 would gain 0.3-0.4 s of TTFT per script if the next request did not wait for a warm in progress (a
  cancellable or resumable warm). G315's fast-tool turns (50 ms gaps) still re-prefill the answer's rows under W200.
- G337: the dense engines' 64-row reuse needs tools/ec1v1_validate.py on the served binary (GATE #1).
- G340: one callback-stop rule for both engines.
