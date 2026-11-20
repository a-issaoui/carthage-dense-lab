# T1 read-out: the in-reply repeat stop (G640) in the `free` condition, 2026-11-20

Prediction and rule: prediction.md (written before the run). Server carthage-server-e3a78754 (sha256 6d28f269799f),
breaker `end`, greedy, thinking off, variant `run,short,terse,validator,selfcheck,lessons,free`. `g640_a`: 7 tasks,
`g640_b`: weekdays alone. Read-out tool: tools/readout.py. All [measured] unless labelled.

| Task | t2_free (old server) | g640_a | Predicted | Tool calls against t2_free |
|---|---|---|---|---|
| slugify | pass, 70 s, 8 turns, 1,284 tok | pass, 72 s, 8, 1,284 | pass, same calls | identical |
| median | pass, 34 s, 6, 554 | pass, 35 s, 6, 554 | pass, same calls | identical |
| csvreport | pass, 30 s, 4, 606 | pass, 30 s, 4, 607 | pass, same calls | differ from turn 2 |
| ringbuffer | pass, 80 s, 9, 1,687 | pass, 103 s, 10, 2,261 | pass, same calls | differ from turn 6 |
| weekdays | timeout 375 s, 8 turns, 9,881 tok, two replies at 4,096 | fail in 194 s (g640_b: 199 s), 6 turns, 4,969 tok, longest reply 1,876 | no reply at the cap; pass 1 of 2 [estimate] | equal for 4 turns |
| base | pass, 360 s, 19 turns, 8,351 | pass, 83 s, 8, 1,741 | same calls | differ from turn 3 |
| template | pass, 276 s, 12 turns, 7,369 | timeout 375 s, 26 turns, 8,465, longest reply 797 | pass | differ from turn 2 |

Stops logged by the server: one per run, both in weekdays: "1375 bytes repeated 4 times at byte 5500 of the reply".
No reply in any task reaches 4,096 tokens. Peak VRAM 3,588 MiB (unchanged). Load at the stamps 1.6 and 5.3.

## Predicted against measured

| Quantity | Predicted | Measured | |
|---|---|---|---|
| Tokens of the stopped weekdays reply | about 1,860 [calc] | 1,876 | +0.9% |
| Its time | 61 s [calc] | 65 s | +7% |
| Period named by the log | 1,375 to 1,384 bytes | 1,375 | as predicted |
| Replies at the cap | 0 | 0 | as predicted |
| Stops outside weekdays and template | 0 | 0 | as predicted |
| The stopped reply ends as max_tokens and the client continues it | yes | no: see below | miss |
| weekdays passes | 1 of 2 [estimate] | 0 of 2 | miss |
| Guards' tool calls equal t2_free | yes | 2 of 5 | miss: see below |

## Verdict by the rule as written: cancelled, and the rule's guard clause is invalid (G694)

Three guards (csvreport, ringbuffer, base) differ from t2_free with no stop in them, which the rule reads as
"cancelled". The clause cannot tell the change from the reference's own variation: t1_free and t2_free ran the same
old server and already differ on 8 of their 15 common tasks, csvreport in the same way as here (607 tokens, calls
equal for one turn). On the three tasks that sit in the same position in t1_free and in this run (slugify, median,
csvreport), every reply of this run equals the old server's (token counts, text hashes, tool calls). The rule fired
only inside weekdays. So this run gives no evidence that the stop alters a reply it does not fire on, and none
against it beyond those three tasks. The original verdict stands as recorded; the clause is corrected for later T1s
(reference in the same task order), and no T2 row is run on this result.

## What the stop did on weekdays, and the next cause (G695)

The repeating reply is the same complete Bash call written again and again. The fourth copy ends exactly where a
call closes, so the stopped reply holds four closed identical calls and no open one: it is served with
`stop_reason: tool_use`, as a reply cut by max_tokens at that token is, and the client runs all four. Each returns
the same traceback. The model then writes the same reply again and the `end` rule ends the turn: no file was edited,
3 of 3 hidden tests fail. The run takes 194 s instead of the 375 s timeout (-181 s), and both runs are identical.
The stop removes the cap; the task still fails, now through the `end` rule on an untouched tree.

template timing out after 26 turns of ordinary replies (none over 797 tokens, no stop) is the row's other loss; it
ran after weekdays, whose content differs from the reference, and it has varied in every run (10, 12, 26 turns).
It is not attributed here.

Not shown: a score, a row-level effect, or the client's "Output token limit hit" path after an early stop (it did
not occur: the reply ended on a closed call).
