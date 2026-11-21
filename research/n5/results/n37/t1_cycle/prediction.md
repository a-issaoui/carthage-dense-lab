# T1 of the cycle note (G765, `--stagnation-cycle on`): prediction and rule, written 2026-11-22 before the run
Arm: the final configuration (kat-dev-g64s.cbin, window 32,768, reference variant, `--stagnation-note on`, client
order) plus `--stagnation-cycle on`; two runs (cy_a, cy_b) of 9 tasks: undo, weekdays, ringbuffer, movefn, template
(the tasks the replay fires on), extract (asked for), flatten, slugify, defaults (guards).
Baseline, not re-measured (the flag off is byte-identical, tests/test_server_stagnation_cycle.py): row gptq/g64s_w32,
where all 9 pass (one row).

Prediction [calc from the replay and the baseline]:
- cycle notes: 0 to 2 over the 18 task-runs (the 23 recorded firings are on the earlier model file; at this
  configuration the 9 tasks passed without a cycle in the one row); the counter is read from server_counters_end.
- tasks: 8 or 9 of 9 in each run; no effect on wall beyond noise where no note fires.
- VRAM, speed, numerics: unchanged (prompt text only; byte_identical with the flag off).

Rule (fixed):
- a guard or target that passes in the baseline and fails in both runs: the flag stays off, cancelled as designed;
- otherwise the flag stays a candidate and stays off by default: with at most 2 firings this T1 cannot show a gain,
  and a default needs a full row with it on (only worth its 35 minutes together with another candidate);
- if a note fires, the trajectory after it is read and reported (next call, edit or not, outcome).
Not pinned: the time of `..` between runs (G764); the comparison here is outcomes and counters, not request bytes.
