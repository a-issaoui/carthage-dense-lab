# Combined arm: three E2E-2 rows and the two held-out rows (2026-11-20)

Configuration frozen at fbe6db2c: native KAT, kat-dev.cbin (W4), greedy, thinking off, 375 s per task, server
`--repeat-turn end`, read-only git fix, variant `run,short,terse,validator,selfcheck,lessons`. Control: the stage 7
configuration (`--repeat-turn count`, variant `run,short,terse`). Prediction written before the rows: prediction.md.
Scripts: tools/row.sh, tools/queue.sh; each row has its provenance file. All numbers below are [measured].

## Rows

| Row | Passed | Wall min | Timeouts |
|---|---|---|---|
| E2E-2 stage 7 r1 (control, n35/stage7) | 20 of 32 | 63 | 5 |
| E2E-2 stage 7 r2 (control, n35/stage7) | 20 of 32 | 64 | 6 |
| E2E-2 combined r1 | 22 of 32 | 50 | 1 |
| E2E-2 combined r2 | 21 of 32 | 55 | 3 |
| E2E-2 combined r3 | 22 of 32 | 53 | 2 |
| Held-out combined | 8 of 34 | 92 | 5 |
| Held-out baseline | 5 of 34 | 128 | 12 |

E2E-2 combined: mean 21.7, sd 0.58; control mean 20.0. Predicted 22 to 25, point 23 [estimate]: met at the
bottom edge; the point estimate was 1.3 tasks high. A gain of about 2 tasks is inside one row's spread, so the claim
rests on the per-task pattern below, not on the totals.

## E2E-2 per task (passes: control of 2, combined of 3)

| Task | Control | Combined | Reading |
|---|---|---|---|
| config | 1/2 | 3/3 | improved |
| duration | 2/2 | 2/3 | worse |
| flatten | 2/2 | 0/3 | regressed |
| getpath | 2/2 | 0/3 | regressed |
| inventory | 0/2 | 0/3 | stable fail |
| logstats | 0/2 | 0/3 | stable fail |
| movefn | 1/2 | 3/3 | improved |
| paginate | 0/2 | 0/3 | stable fail |
| ringbuffer | 0/2 | 3/3 | fixed |
| roman | 2/2 | 0/3 | regressed |
| table | 0/2 | 3/3 | fixed |
| template | 0/2 | 2/3 | fixed |
| undo | 0/2 | 1/3 | improved |
| version | 0/2 | 0/3 | stable fail |
| weekdays | 0/2 | 3/3 | fixed |
| winner | 0/2 | 0/3 | stable fail |
| wordfreq | 0/2 | 0/3 | stable fail |

Tasks not listed passed in all five rows (15).

## Held-out, paired (34 tasks, one row each, run once, never used for tuning)


- Both pass: affine-cipher, list-ops, pig-latin, simple-linked-list, zebra-puzzle.
- Only combined: beer-song, dominoes, proverb.
- Only baseline: none.
- Predicted: above the baseline by 2 or more [estimate]; measured +3 with no paired loss. One row per arm: the
  direction is supported, the size is not established.

## What it shows

- Fixed in every combined row: the looping tasks the breaker and the git fix target.
- Regressed in every combined row: roman, flatten, getpath (register G667): the turn is ended before any edit.
- Six tasks fail in all five rows (G681). Timed-out trees are not scored (G669).
- Findings and the plan that follows: FIXES G666 to G681,
  research/n5/plans/2026-11-20_audit_plan_and_fast_validation.md.
