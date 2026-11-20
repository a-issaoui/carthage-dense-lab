# Combined arm: prediction, written before the rows (2026-11-20 01:54)

Configuration, frozen at commit fbe6db2c: native KAT, `kat-dev.cbin` (the current format; the d8s file failed its
fidelity gate and is not in this experiment), greedy, thinking off, 375 s per task, the server's default
`--repeat-turn end`, the read-only git fix, variant `run,short,terse,validator,selfcheck,lessons`.

| Row | Prediction | Basis |
|---|---|---|
| E2E-2, 3 rows of 32 | mean 22 to 25, point 23 [estimate] | stage 7 scored 20 and 20 [measured]; on the 16 tasks of the stack study the same variant scored 9 against 7 [measured, one row each]; the breaker in `end` mode adds at most the looping tasks (ringbuffer, movefn, weekdays) |
| Wall time per E2E-2 row | 65 to 80 min [estimate] | stage 7: 3,766 s and 3,868 s [measured]; the extra variants add turns (arm B 2,765 s against 2,266 s on 16 tasks) |
| Held-out, combined, 1 row of 34 | no prior; above the baseline row by 2 or more [estimate] | the mechanisms are general by construction; this row is the test |
| Held-out, baseline (stage 7 configuration, breaker `count`), 1 row of 34 | no prior | the control for the row above |
| Decode speed | unchanged from stage 7 (32.5 tok/s) [calc] | no engine change; the breaker reads the history once per request |

Reading rules (agreed before the rows): each row's score, mean and sd, per-task consistency over the three rows,
paired comparison per task against stage 7, failure categories. A difference of one task is not a gain (row spread
about 3). The earlier figure of 25 to 29 given to the user was an estimate made before the stack rows were read; this
table replaces it. The goal stays 32 of 32; every task still failing is diagnosed from its transcript.

The held-out rows run once, after the three E2E-2 rows, with nothing changed between them, and are never used for
tuning. Queue budget: about 6 h [estimate] (3 x 75 min + 2 x 80 min); longer than 3 h because the statistic needs
three rows and the held-out result needs its control.
