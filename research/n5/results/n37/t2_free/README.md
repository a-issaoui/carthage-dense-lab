# T2 read-out: one full E2E-2 row in the `free` condition, with the reruns, 2026-11-20

Prediction and rule: prediction.md. Server carthage-server-fbe6db2c, breaker `end`, greedy, thinking off, variant
`free,lessons,run,selfcheck,short,terse,validator`. All [measured].

| | This row | Combined rows | Predicted |
|---|---|---|---|
| Score | 24 of 32 | 22, 21, 22 | 26 to 28, point 27: **missed, below the range** |
| Refusals (tools/t0_replay.py) | 0 | 62, 50, 60 | 0 |
| Output tokens | 74,636 | about 77,000 (-3%) | -12 to -19%: **missed** |
| Wall (tools/row_timeline.py) | 3,206 s: first token 28.6%, decode 71.1%, client 0.5% | 3,000 to 3,300 s | - |

Flipped tasks, each rerun alone twice (reruns/), with t1_free where the task was in it:

| Task | Combined rows | t1_free | This row | Reruns | Reading |
|---|---|---|---|---|---|
| roman | 0/3 | pass | pass | 2/2 | recovered, repeatable |
| flatten | 0/3 | pass | pass | 2/2 | recovered, repeatable |
| getpath | 0/3 | pass | pass | 2/2 | recovered, repeatable |
| winner | 0/3 | pass | fail | 2/2 | passes alone and in the 15-task run, fails inside the full row: depends on what ran before it (G629) |
| weekdays | 3/3 | - | timeout | 0/2 | lost, repeatable |

**Verdict by the rule: not confirmed as a configuration.** The rule asked for at least 25 and no always-passing task
failing; the row has 24 and weekdays fails three times of three. The causal claim is confirmed: with no refused
command, three tasks that failed in every combined row pass four times of four.

Why weekdays fails, from the record: at turns 4 and 6 the model writes one Bash call whose `python3 -c` body repeats
the same 19-line function and prints: 350 lines, 36 distinct, each about 18 times, until the 4,096-token cap (135 s
and 146 s); the call never closes, so nothing runs. The two rerun records are identical to the row turn for turn.
In the combined rows the client refused the multi-line command at turn 3 and the model took another path. This is
G640 (repetition inside one reply), seen before on wordfreq; template turn 8 in this row hits the same cap and
still passes. Three capped replies: 12,288 tokens and 379 s; without them the row is 19% below the combined mean.

Why the prediction missed: it counted the refusals' removal (+3 held, as predicted for roman, flatten, getpath) and
did not allow for a loss. winner and duration/template were counted from one run. Model correction: a T1 that does
not include every always-passing task cannot rule out a loss elsewhere; T2 predictions carry a loss term from now on.

Still failing with no refusal in sight: paginate, inventory, wordfreq, version, logstats (requirement misread),
undo (timeout).
