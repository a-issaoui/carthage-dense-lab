# T1: the server end gate and the server's requirement list, targeted (G790 stage 1, G791, G800)

Written before the run, 2026-11-23 00:53, at commit 5620d7e0. Arm C: server built from the stage-1 commit, `--stagnation-note on --repeat-turn-results same
--end-gate on --ledger server`, no rig list; kat-dev-g64s.cbin, window 32,768; variant
run,short,terse,validator,selfcheck,lessons,free; task limit 375 s; thinking off.
Tasks (fixed by T0, FINAL_SPEC 3.4): targets getpath, grep, movefn, winner; guards defaults, ringbuffer, wrap, config,
validate, unique (pass in every reference row). 10 tasks x 2 runs, about 70 to 80 min [estimate].

Counting: a target-run is a gate pass only when it passes AND the gate fired (end-gate counter > 0) AND a successful
edit follows the first marker in the final request.

Predictions [estimate]: gate passes 3 to 5 of 8 (movefn 2 of 2, winner 1 of 2, getpath 1 of 2, grep 0 of 2); guard
tasks broken 0; a tool call after at least 15 of 16 gate feeds; gated-task wall +30 to 60% (list writer included);
u_criterion met on at least half of the eligible U fires.

Rule (fixed, FINAL_SPEC 3.4):
- continue to T2 when: >= 3 of 8 gate passes; no guard fails in both runs; no guard times out after a fire; gated
  wall <= +60%; u_criterion met on >= half of eligible U fires (or none eligible);
- exactly 2 of 8: the gate's continuations off, the counters, N1 and the list writer kept; the list writer alone at T2-B;
- <= 1 of 8: the gate is cancelled ("fails alone" until an all-on arm, G787);
- cancel C1 only if a guard break or timeout traces to a C1 fire; cancel U only if u_criterion is below half;
- a guard failure with no fire goes to the list writer or noise (T2-B).
Comparison rows for the wall: g64s rows only (G798).
