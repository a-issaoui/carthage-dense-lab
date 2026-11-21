# Peak VRAM of the served path at a full 32,768 window (G758): prediction, written 2026-11-22 before the run
Run: peak.py, the committed server (ae6678cd) as the harness starts it (kat-dev-g64s.cbin, --max-len 32768,
--reuse 512, VRAM_KILL_MB 3600), one /v1/messages request whose prompt fills the window to within 1,024 tokens
(general text: the project's own README files, sized with /v1/messages/count_tokens), 128 greedy tokens;
nvidia-smi sampled at 1 Hz from before the load to after the answer.

Prediction [calc]:
- the K/V grows in steps of 1,024 positions, 20,480 B per position: 31 growths, 620 MiB at 31,744 positions,
  taken from the expert cache (the server's load line: 1,318 blocks at 1,024 positions, 929 at 32,768), so the
  device total stays at the load-time target;
- peak: 3,586 MiB, plus or minus 8 (the task rows' peak, measured at task-sized contexts): under the 3,600 kill line
  with 14 MiB to spare; shutdown line: kv_cap 32,768 or 31,744, at least 30 growths, about 390 evicted blocks;
- time to first token: about 171 s (the session check's 170.7 s at 30,813 rows), decode about 22 tok/s.
Gate (the row's): peak under 3,600 MiB and the request answered; otherwise the served window returns to 24,576.
A peak above 3,594 passes the gate but is recorded as a margin finding.

## Read-out 2026-11-22 01:25 [measured] (peak.json)
| | measured | predicted |
|---|---|---|
| prompt tokens | 32,466 (118 generated, end_turn) | within 1,024 of the window |
| peak device MiB (234 samples at 1 Hz) | 3,592 | 3,586 plus or minus 8 |
| expert blocks evicted / left | 389 / 929 | about 390 / 929 |
| K/V growths | 1 | at least 30 |
| wall s (prefill and 118 tokens) | 186.4 | about 176 (171 + 5) |

Gate: passed (3,592 under 3,600, the request answered). The 32,768 window stays. Margin 8 MiB: inside the gate,
and thin; any new device allocation must come out of the expert cache, as the K/V does.
Miss: the growths. One request that needs 32,466 positions grows the K/V once to the size it needs, not step by
step; the 31 steps of the prediction describe a conversation that grows turn by turn. Not a memory model error
(the evicted blocks match to 1), a wrong reading of when growths happen.
