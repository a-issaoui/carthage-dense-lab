# T1: the combined arm without the `selfcheck` prompt text: CANCELLED (2026-11-20)

One targeted run of 13 tasks, 24.1 min, greedy, thinking off, server binary fbe6db2c, variant
`run,short,terse,validator,lessons`. Prediction and decision rule: prediction.md, written before the run.
All numbers [measured] unless labelled.

| Group | Task | Frozen rows (control of 2, combined of 3) | This run | Turns | Wall s |
|---|---|---|---|---|---|
| Target | roman | 2/2 -> 0/3 | pass | 14 | 175.8 |
| Target | flatten | 2/2 -> 0/3 | fail (3 of 3 hidden tests) | 7 | 66.3 |
| Target | getpath | 2/2 -> 0/3 | fail (1 of 3 hidden tests) | 28 | 362.9 |
| Target | duration | 2/2 -> 2/3 | pass | 9 | 138.1 |
| Fixed | table | 0/2 -> 3/3 | fail (2 of 4) | 9 | 95.5 |
| Fixed | config | 1/2 -> 3/3 | pass | 11 | 113.4 |
| Fixed | movefn | 1/2 -> 3/3 | pass | 5 | 67.0 |
| Fixed | template | 0/2 -> 2/3 | fail (4 of 4) | 8 | 63.1 |
| Fixed | ringbuffer | 0/2 -> 3/3 | pass | 11 | 118.7 |
| Fixed | weekdays | 0/2 -> 3/3 | pass | 10 | 115.9 |
| Guard | slugify, median, csvreport | pass in all five rows | pass, pass, pass | 8, 6, 5 | 57.2, 36.3, 36.4 |

9 of 13 passed, no timeout, 131 turns, 27,639 output tokens.

## Verdict by the rule fixed before the run

- Regressions recovered: 1 of 3 (roman); the rule asked for at least 2. **Cancelled.**
- Fixed tasks failing: 2 of 6 (table, template); the rule allowed 1. Cancelled on this count too.
- Guards: 3 of 3.
- Prediction [estimate] against measured: targets "at least 3 of 4" -> 2 of 4, missed; fixed "at least 5 of 6" -> 4 of
  6, missed; guards 3 of 3, met.

Reading: removing the prompt text is not the route to the regressions. flatten and getpath fail without it, so the
text was not their only cause; table failing without it suggests the text carries part of that fix (one run, not
repeated: the rule's two reruns are not spent on a cancelled arm). The arm is recorded as it ran and is not revised
inside this experiment. The regressions go to the mechanisms of plans/2026-11-20_harness_design_from_literature.md
(R1 rejected calls, R2 no-progress cycles), each with its own T0 and T1.
