# T2-L0: the server's list in the first message, full row (G803)

Written 2026-11-23 03:47 before the run. Arm: server 2ce016b4 (binary ec5525b4), `--stagnation-note on
--repeat-turn-results same --ledger server` (gate off), no rig list; kat-dev-g64s.cbin, window 32,768; variant
run,short,terse,validator,selfcheck,lessons,free; 32 e2e2 tasks; task limit 375 s; thinking off.
References (g64s, G798): g64s_w32 25 (no list); t2_ledger_server 25 (the server's list as a note); rig lists t2_units
29, t2_units2 28.

Prediction [estimate]: 27 to 30 of 32; wall within +25% of g64s_w32 (2,012 s); peak VRAM <= 3,590 MiB.

Rule (fixed, the same as T2-B):
- run 1 >= 28: candidate; the repeat runs; both runs >= 28: the server's list reproduces the rig-list gain and is the
  product form of G790 (default still off until the languages and held-out);
- run 1 = 27: no claim; the repeat runs once and the pair is read by the same line;
- run 1 <= 26: not shown; the cause is read first;
- an infra failure voids the run (registered, rerun once); timeouts are reported with the files' own score (G794 a).

## Read-out, run 1, 2026-11-23 04:31 (rc 0, no infra failure) [measured]
| | run 1 | g64s_w32 (no list) | t2_ledger_server (note) | t2_units, t2_units2 (rig list) | predicted |
|---|---|---|---|---|---|
| passed of 32 | **30** | 25 | 25 | 29, 28 | 27 to 30 |
| timeouts | 0 | | | | |
| wall s | 2,509 | 2,012 | 3,102 | | within +25% (2,515) |
| peak MiB | 3,586 | | | | <= 3,590 |

- Fail: grep, getpath (each 1 of 3 hidden tests), the two "list right, code wrong" cases of G790.
- Wall +24.7% against g64s_w32, inside the prediction.
- Rule: run 1 >= 28: candidate; the repeat runs now.

## Read-out, repeat, 2026-11-23 05:16 (rc 0, no infra failure) [measured]
| | run 1 | run 2 |
|---|---|---|
| passed of 32 | 30 | **28** |
| timeouts | 0 | 0 |
| wall s | 2,509 | 2,569 |
| peak MiB | 3,586 | 3,586 |
| fail | grep, getpath | grep, movefn, winner, getpath |

**Rule: both runs >= 28: confirmed.** The server's own requirement list, placed in the turn's first user message,
reproduces the rig-list gain (30, 28 against the rig's 29, 28 and 25 without a list) and is the product form of
G790. The flag stays default off until the languages and the held-out set have run. movefn and winner fail in the
repeat only: as in the rig-list rows (G740: one-session differences, not a regression claim).
