# T2 read-out: one full row with G706 + G707 + G719 (2026-11-21, row t2_rec)

Server dce3c56f (sha256 091ffeb51112...; `--pre-stop-review` off), `--stagnation-note on`, 32 tasks, rc 0, no infra
line, 02:17 to 03:03, load 1.9 at the start and 4.4 at the end. All numbers [measured] unless marked. One row.

| | t2_free | t2_free2 | t2_free3 | t2_rec | Predicted |
|---|---|---|---|---|---|
| Score of 32 | 24 | 24 | 23 | **26** | 25 (24 to 26): inside |
| Successful tasks per hour | 27.0 | | 31.4 | **34.5** (2,716 s) | 30 to 33: 5% above the range |

Paired with the three reference rows (P pass, f fail, in row order):
- Passed in all three, fails here: **none** (20 tasks pass in all four rows).
- Failed in all three, passes here: **winner** (6 turns, 80 s; cause: the client's result order, G733).
- Mixed before, pass here: grep (Pff), intervals (PfP), weekdays (fPP), template (PPf).
- Mixed before, fail here: undo (fPf): 22 turns, 295 s, 1 of 4 hidden tests failing, ended by the repeat rule after an
  edit (G731), as in the T1's run B.
- Fail in all four: paginate, inventory, wordfreq, version, logstats: each a voluntary stop after an edit in 4 to 6
  turns and 24 to 50 s with one hidden test failing. This is G723's class, untouched by this row's changes.

Predictions: grep pass, hit. winner pass, hit. template pass at one half, passed. undo fail, hit. No turn ended on
an untouched tree: hit (0). Truncated calls 0 to 1: 0. Stagnation notes on 3 to 5% of requests: 3 notes in 237
requests, 1.3%: **miss** (the T1's two runs had 5 and 3 notes on 11 tasks, 4 of them in an undo trajectory that did
not recur here; the share depends on which trajectory undo takes and is not predictable from a mean: model bug,
predict a range per task next time). 21 tasks outside the T1 set: no outcome changed against t2_free3.

Rules fired (server stderr): 3 stagnation notes; 1 reply-repeat stop (weekdays, 1,375 bytes x 4); 1 repeat spared
before an edit with 1 first reminder (not attributed to its task here: the read-out tool does not map rule lines
to tasks yet, G708); 1 duplicate-call drop; 1 turn ended after an edit (undo, G731); 0 truncated calls.

## Decision (rule fixed in prediction.md)
26 with no task lost that passed in all three references: the rule's "gain claimed" line is met. What is and is
not claimed:
- Claimed: +2 to +3 tasks over the `free` references (26 against 24, 24, 23) on one row; the two stable flips are
  grep and winner, both from `--tool-result-order client` (G700 a), 3 of 3 runs each (two T1 runs and this row).
- Not claimed: a gain from the stagnation note (no task attributed to it) or from the truncated-call note (never
  fired). The hold (G719) removed the one class it targets (0 ends on an untouched tree in 3 runs); template passed
  2 of 3 runs with it, against 2 of 3 without, so no score gain is attributed to it.
- The row-to-row spread of the references is 1 task; a second row is needed before the mean is quoted. It is
  folded into the next row (G723's T2), which keeps this configuration and adds one flag.

## Second row of the same configuration (t2_rec2, 2026-11-21, prediction2.md) [measured]
25 of 32 (predicted 25 or 26). Two rows: 26 and 25, mean 25.5, against the three `free` rows 24, 24, 23 (mean 23.7).
Sum of task wall 2,892 s (t2_rec: 2,716 s). The only task that differs between the two rows is template (pass,
then a timeout at 25 turns); the six others fail in both: paginate, inventory, wordfreq, version, logstats by a
voluntary stop, undo after 22 turns. Both rows are above every `free` row; the difference of the means is 1.8 tasks
with a row-to-row spread of one task, so the recovery changes are a gain of one to two tasks, not more.
