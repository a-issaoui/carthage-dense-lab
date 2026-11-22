# T1 part 2 of `--repeat-turn-results same` (G771): prediction and rule, written 2026-11-22 02:58 before the run
Arm: the final configuration (kat-dev-g64s.cbin, window 32,768, reference variant, `--stagnation-note on`) plus
`--repeat-turn-results same`, server e4ad99a4; two runs (rs_a, rs_b) of the 9 tasks of t1_cycle: undo, weekdays,
ringbuffer, movefn, template, extract, flatten, slugify, defaults.
Baseline, not re-measured: t1_cycle's cy_a and cy_b (9 and 8 of 9; their flag fired no note, so they are the
default configuration on these tasks; binary 4410e1c7, and the flag off is the earlier behaviour by the tests).
One turn was ended by the breaker in the baseline (cy_b), none in cy_a.

Prediction [calc from the T0 replay and the baseline]:
- tasks: 8 or 9 of 9 in each run;
- turns ended by the breaker: 0 or 1 per run, as the baseline (the replay: all 31 recorded ends had identical
  results, so the flag moves none); answers spared for a changed result: 0;
- wall: 11 to 13 minutes per run (baseline 11.5 and 12.1); VRAM, speed, numerics unchanged (server text only).

Rule (fixed):
- a task that passes in both baseline runs and fails in both runs here: the flag does not enter the KAT launcher;
- otherwise it enters the launcher (`--model kat`), where the 100-cycle session needs it; the server default
  stays ignore: a default needs a full row and the limits recorded in G771 (outputs that differ without progress);
- an answer spared here is read (what the next calls did) and reported.
Not pinned: the time of `..` (G764) and the result order between runs; outcomes and counters are compared, not bytes.
