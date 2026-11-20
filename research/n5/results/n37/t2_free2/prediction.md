# T2: one full `free` row on server 40db3e8c without the `validator` sentence, written 2026-11-20 17:55 before the run

Register: G695 (a), G700, G703 (a), G708, G709. Reference: results/n37/t2_free (24 of 32, 3,206 s, server before the
duplicate-call drop, variant with `validator`). Changes against it, all passed at T1 (results/n37/t1_batch):
the server serves a call written twice once and renders tool results in call order; the harness pins repository
times; the variant is `run,short,terse,selfcheck,lessons,free` (no `validator`, no `clauses`). Greedy, thinking off,
Claude Code 2.1.322. Numerics: byte_identical engine, no kernel, dispatch or VRAM change.

Rows: `t2_free2` (32 tasks, about 55 min [estimate from 3,206 s]); then template alone twice (G709) and every task
that flips against t2_free alone twice. Budget 1 h 45 min.

| Quantity | Prediction |
|---|---|
| Score | 25 of 32, range 23 to 26 [estimate]: t2_free's 24, +1 weekdays (2 of 2 at T1), -0.3 template (failed 1 of its last 3 runs), -0.5 for the 25 tasks that never ran without `validator` |
| Still failing | paginate, inventory, wordfreq, version, logstats (identical in 2 T1 runs), undo; winner fails (1 of 2 at T1 under another prompt: no claim) |
| weekdays | passes, under 300 s |
| Answers at the 4,096-token limit | 0 |
| Correct tasks per hour | 26 to 30 (t2_free 27.0) |
| Decode | 31 to 33 tok/s, as every row since stage 7: this row is not a speed test |

Decision rule, fixed now:
- Confirmed as the configuration the P0 fixes (G706, G707) are measured against: 24 or more, and no task that passed
  in t2_free fails in both of its solo reruns.
- A task passing in t2_free that fails here and in both reruns: read at its first differing request (hash, G705),
  registered, and the change that caused it is cancelled if it is one of the three changes above.
- 23 or fewer after reruns: the configuration is not confirmed; t2_free's stays the reference.
- A one-task difference is not a gain. Not claimed: anything about the held-out set.
