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
