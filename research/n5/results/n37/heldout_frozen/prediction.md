# The held-out row on the frozen configuration, written 2026-11-21 before the run

Run once, for confirmation only (../heldout/README.md). No transcript of it is read, no task of it is diagnosed, and
nothing is tuned on its result.

Frozen configuration: the server built from the G739 commit with its defaults (stagnation note on, truncated-call
note, hold before an edit, pre-stop review off), variant `run,short,terse,validator,selfcheck,lessons,free`, greedy,
thinking off, task limit 375 s. This is the configuration of the E2E-2 rows t2_rec and t2_rec2 (26 and 25 of 32).

Reference rows on this set [measured, ../combined]: baseline 5 of 34 (12 timeouts, task wall 7,706 s); combined 8 of
34 (5 timeouts, 5,510 s).

Predicted:
- Score 9 of 34 [calc: 8 x 25.5 / 21.7, the E2E-2 ratio of this configuration to `combined`; low confidence], range
  8 to 11.
- Task wall 5,000 to 6,000 s, the row about 95 minutes [estimate from the combined row]. Worst case 34 x 375 s =
  3.5 h; over 2 h the reason is timeouts and is reported.
- No infrastructure failure (the row script's own check).

Reading, fixed now:
- 10 or more: the E2E-2 gain holds on tasks nobody tuned against (two or more tasks over `combined`).
- 7 to 9: no measurable difference from `combined` on this set; the E2E-2 gain is reported as not confirmed here.
- 6 or fewer: a regression on untuned tasks; reported as such, and the merge text says so. The row is not rerun
  and the configuration is not changed because of it.
Speed is not a claim of this row.
