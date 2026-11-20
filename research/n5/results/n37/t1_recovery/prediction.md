# T1: truncated-call recovery (G706), stagnation note (G707), no end before an edit (G719). Written 2026-11-21 before the run

Register: FIXES G706, G707, G719 (plans in research/n5/plans/2026-11-20_*). Reference: the T2 row `t2_free3`
(server 40db3e8c, 23 of 32 [measured]). Change against it: the server binary of this commit with its defaults
(`--truncated-call note`, `--repeat-turn-unedited hold`, cap 5, `--tool-result-order client`) plus
`--stagnation-note on`. Variant, breaker, decoding and box are those of t2_free3:
`run,short,terse,validator,selfcheck,lessons,free`, `--repeat-turn end`, greedy, thinking off.

Three mechanisms share this T1 by the plan of 2026-11-20 (one GPU hour instead of three). They are told apart by
their counters, read per task from the server's stderr and /metrics: `carthage_truncated_calls_total`,
`carthage_stagnation_notes_total{level}`, `carthage_repeat_turn_reminded_total`,
`carthage_repeat_turn_reminded_later_total`, `carthage_repeat_turn_ended_unedited_total`. A task where no counter
moves and no result order differs is byte-identical to the reference up to the first clock byte (G724).

Numerics tier: byte_identical for every request no rule fires on; no kernel, dispatch or VRAM change; a note or
reminder adds about 15 to 45 prompt tokens [estimate].

Runs: `rec_a` and `rec_b`, the same 11 tasks each. Wall per run about 25 to 30 min [estimate from the recorded walls
of t2_free3, sum 1,366 s, plus up to 300 s where a held turn now runs on]; both under 1 h.

| Task | t2_free3 [measured] | Prediction |
|---|---|---|
| template | fail, 78 s, ended by the repeat rule before any edit | no turn ends on an untouched tree; at least one reminder; passes in 1 of 2 [estimate] |
| undo | timeout 375 s, test-only turns re-sent | stagnation notes at level 1 and 2; passes in 1 of 2 [estimate] |
| winner | fail, 90 s, stops after one edit (G723 class) | no rule aimed at it; fail 2 of 2 expected, a pass is not claimed |
| grep | fail, 34 s (fails 7 of 7 in call order, passes in client order, G700 a) | pass 2 of 2 [calc from G700 a] |
| weekdays, roman, flatten | pass | pass; a fail with an identical tool sequence up to a clock byte is G724 noise, rerun once |
| slugify, rle, intervals, defaults | pass | pass 2 of 2, zero counters, same tool calls turn for turn |

Counts predicted: truncated calls 0 to 2 over both runs (5 in 1,719 recorded turns); stagnation notes on 4.6% of
requests at level 1 [measured in replay, rule D2]; share of held repeats followed by a different answer within 2
turns at least 50% (69% after the single reminder in replay).

Read-out: per run the score on these 11, per-task consistency, each counter, the recovery rate (failed operations
followed by a successful recovery / recoverable failed operations) and successful tasks per hour.

Decision rule, fixed now:
- Confirmed for T2 (one full row): no guard fails in both runs, no turn ends on an untouched tree below the cap, and
  the targets (template, undo, grep) gain at least 2 passes summed over the two runs against the reference's 0.
- Cancelled: a guard fails in both runs with a rule's counter moved in it; the offending rule goes back behind its
  flag and the others are rerun.
- Undecided, rerun once: one guard fail in one run, or exactly 1 target pass gained.
- Not claimed from this run: a score on the 32 tasks.
