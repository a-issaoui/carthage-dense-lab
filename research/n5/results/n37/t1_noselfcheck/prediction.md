# T1: the combined arm without the `selfcheck` prompt text (written 2026-11-20 08:30, before the run)

First use of the validation tiers (plans/2026-11-20_audit_plan_and_fast_validation.md section 1; FIXES G670, G677).
One change against the frozen combined arm (fbe6db2c, same server binary, same breaker `end`): the variant loses
`selfcheck` -> `run,short,terse,validator,lessons`. One targeted run of 13 tasks, about 25 min [estimate from the
tasks' recorded wall times, 1,436 s].

Evidence behind it (T0, from the recorded rows, no GPU): in all three combined rows roman ends at turn 6 and flatten
at turn 5 with no edit made; roman loops on identical probing commands, flatten repeats a rejected heredoc. Both
passed 2 of 2 in stage 7, which had no `selfcheck`. A nudge in place of the end is not tried: G645 measured that
after 57 reminders the model repeated the same tokens.

| Group | Tasks | Frozen rows (control of 2, combined of 3) | Prediction [estimate] |
|---|---|---|---|
| Targets | roman, flatten, getpath, duration | 2/2 -> 0/3, 0/3, 0/3, 2/3 | at least 3 of 4 pass |
| Could be harmed | table, config, movefn, template, ringbuffer, weekdays | 0-1/2 -> 3/3 (template 2/3) | at least 5 of 6 pass (they come from the breaker and the git fix, not from `selfcheck`) |
| Guards | slugify, median, csvreport | pass in all five rows | 3 of 3 pass |

Decision rule, fixed now:
- Confirmed for T2 (one full row): at least 2 of roman, flatten, getpath pass, at most 1 of the six fixed tasks
  fails, and no guard fails. A single failing fixed task or guard is rerun alone twice before it counts.
- Cancelled: fewer than 2 of the three regressions recover, or 2 or more fixed tasks fail (then `selfcheck` carries
  them and the regressions need another route: G668, G669).
- Not claimed from this run: a score. 13 tasks decide a direction, the full row decides the number.
