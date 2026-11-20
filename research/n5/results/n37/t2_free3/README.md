# T2 read-out: one full `free` row on server 40db3e8c with the reference prompt, with the reruns, 2026-11-20

Prediction and rule: prediction.md, written before the run. Register: G718 (this result), G719 to G721, and the
updates of G700, G706, G707, G714, G716. All [measured] unless marked. Turns are numbered from 1, as readout.py
and the record number them (the worker's diagnosis numbered them from 0: its T8 is turn 9 here).

## Configuration

| | This row (t2_free3) | t2_free2 | Reference (t2_free) |
|---|---|---|---|
| Server | carthage-server-40db3e8c (sha256 cc31d986...) | the same file | carthage-server-fbe6db2c |
| Server defaults | `--dup-calls drop`, `--tool-result-order call`, `--repeat-turn-unedited remind`, breaker `end` | the same | breaker `end` |
| Variant | `run,short,terse,validator,selfcheck,lessons,free` | the same without `validator` | as this row |
| First prompt (slugify) | 1,594 tokens | 1,511 tokens | 1,594 tokens |
| Harness | repository times pinned (G700 b, c), call ids and result hashes recorded (G705) | the same | before both |
| Rest | greedy, thinking off, Claude Code 2.1.322, kat-dev.cbin, 375 s per task | the same | the same |

prediction.md and queue.sh call this the one-change arm against t2_free. It is not: the server binary changed
and the harness changed (pinned repository times and commit dates). `ls -la` in turn 2's input prints
`Jan  1  2026` here and `Nov 20 10:04` in t2_free, and the commit hash differs. Against t2_free2 it is one
change (the sentence): same binary, same harness (G720).

## Result

| | This row | t2_free2 | t2_free | Predicted |
|---|---|---|---|---|
| Score | 23 of 32 | 24 of 32 | 24 of 32 | 25, range 24 to 26: **missed, 1 below the range** |
| Summed task walls | 2,636 s | 2,480 s | 3,206 s | under 2,700 s: held |
| Wall between the queue stamps | 2,705 s (19:36:04 to 20:21:09) | 2,536 s | 3,305 s [calc] | - |
| Correct tasks per hour, on task walls (the record's field) | 31.4 | 34.8 | 27.0 | 32 to 36: **missed, 2% below the range** |
| Correct tasks per hour, on the stamps [calc] | 30.6 | 34.1 | 26.1 | - |
| Output tokens | 59,220 | 53,184 | 74,636 | - |
| Answers at the 4,096-token limit | 0 (longest answer 1,876 tokens) | 0 (1,892) | 3 | 0: held |
| Timeouts | 1 (undo) | 0 | 2 (undo, weekdays) | - |
| Decode [calc from the records] | 33.0 tok/s | 31.7 tok/s | 32.8 tok/s | - |
| Peak VRAM | 3,588 MiB | - | 3,588 MiB | - |
| Recovery rate | not computed (G708 open) | - | - | - |

Load average: 1.14 at the start, 3.85 to 4.48 at the end. The wall is not claimed as a timed result.

## Per task, against t2_free and t2_free2

From `t1_batch/tools/readout.py t2_free.json t2_free3.json` and the same with `t2_free2.json`. Against t2_free
every task first differs at turn 2 (predicted: turn 2 or later; held). Against t2_free2 every task differs at
turn 1: the system prompt differs.

| Task | t2_free | t2_free2 | This row | Flip against t2_free | Flip against t2_free2 |
|---|---|---|---|---|---|
| slugify | pass, 70 s, 8 turns | pass, 43 s, 6 turns | pass, 39 s, 5 turns |  |  |
| median | pass, 34 s, 6 | pass, 37 s, 6 | pass, 32 s, 5 |  |  |
| lru | pass, 47 s, 5 | pass, 70 s, 6 | pass, 46 s, 5 |  |  |
| csvreport | pass, 30 s, 4 | pass, 37 s, 5 | pass, 30 s, 4 |  |  |
| roman | pass, 145 s, 9 | pass, 181 s, 13 | pass, 142 s, 9 |  |  |
| paginate | fail, 24 s, 4 | fail, 28 s, 5 | fail, 23 s, 4 |  |  |
| rename | pass, 34 s, 4 | pass, 31 s, 4 | pass, 41 s, 5 |  |  |
| intervals | pass, 58 s, 6 | fail, 54 s, 5 | **pass**, 58 s, 6 |  | gained |
| config | pass, 62 s, 9 | pass, 61 s, 6 | pass, 57 s, 8 |  |  |
| inventory | fail, 34 s, 5 | fail, 36 s, 5 | fail, 34 s, 5 |  |  |
| wordfreq | fail, 38 s, 5 | fail, 56 s, 6 | fail, 38 s, 5 |  |  |
| flatten | pass, 88 s, 8 | pass, 129 s, 10 | pass, 58 s, 6 |  |  |
| rle | pass, 153 s, 11 | pass, 137 s, 9 | pass, 154 s, 11 |  |  |
| duration | pass, 86 s, 7 | pass, 93 s, 6 | pass, 124 s, 10 |  |  |
| binsearch | pass, 56 s, 6 | pass, 51 s, 6 | pass, 55 s, 6 |  |  |
| ringbuffer | pass, 80 s, 9 | pass, 77 s, 8 | pass, 83 s, 9 |  |  |
| grep | pass, 35 s, 5 | fail, 32 s, 4 | **fail**, 34 s, 5 | lost |  |
| unique | pass, 31 s, 5 | pass, 33 s, 5 | pass, 31 s, 5 |  |  |
| movefn | pass, 52 s, 5 | pass, 55 s, 5 | pass, 54 s, 5 |  |  |
| validate | pass, 56 s, 5 | pass, 48 s, 5 | pass, 56 s, 5 |  |  |
| winner | fail, 71 s, 8 | fail, 134 s, 11 | fail, 90 s, 7 |  |  |
| wrap | pass, 124 s, 13 | pass, 51 s, 6 | pass, 124 s, 13 |  |  |
| table | pass, 64 s, 6 | pass, 72 s, 8 | pass, 64 s, 6 |  |  |
| version | fail, 60 s, 6 | fail, 39 s, 5 | fail, 39 s, 5 |  |  |
| undo | timeout, 375 s, 21 | pass, 175 s, 9 | **timeout**, 375 s, 20 |  | lost |
| getpath | pass, 104 s, 6 | pass, 159 s, 8 | pass, 104 s, 6 |  |  |
| weekdays | timeout, 375 s, 8 | pass, 53 s, 5 | **pass**, 260 s, 13 | gained |  |
| logstats | fail, 51 s, 6 | fail, 44 s, 5 | fail, 50 s, 6 |  |  |
| extract | pass, 42 s, 5 | pass, 38 s, 5 | pass, 41 s, 5 |  |  |
| base | pass, 360 s, 19 | pass, 225 s, 13 | pass, 146 s, 11 |  |  |
| defaults | pass, 91 s, 9 | pass, 80 s, 7 | pass, 78 s, 8 |  |  |
| template | pass, 276 s, 12 | pass, 124 s, 13 | **fail**, 78 s, 10 | lost | lost |

Failing in all three rows: paginate, inventory, wordfreq, winner, version, logstats. The nine failures here:
those six, grep, undo (timeout) and template (4 of 4 hidden tests fail).

## The three full rows, per flipped task

| Task | t2_free (old server, sentence, harness before the pin) | t2_free2 (40db3e8c, no sentence) | t2_free3 (40db3e8c, sentence) |
|---|---|---|---|
| intervals | pass | fail, 3 of 3 | pass |
| grep | pass | fail, 3 of 3 | fail, 3 of 3 |
| undo | timeout | pass, 3 of 3 (9, 9, 18 turns) | timeout, 3 of 3 (20, 28, 28 turns) |
| weekdays | timeout | pass, 53 s | pass, 260 s |
| template | pass | pass, 3 of 3 | fail, timeout, timeout (10, 16, 21 turns) |
| Score | 24 | 24 | 23 |

## Reruns

Each rerun ran grep, undo and template alone, same binary and variant (reruns/t2f3_r1, reruns/t2f3_r2).

| Run | grep | undo | template |
|---|---|---|---|
| the row | fail, 5 turns, 34 s | timeout, 20 turns | fail, 10 turns, 78 s |
| t2f3_r1 | fail, 5 turns, 40 s | timeout, 28 turns | timeout, 16 turns |
| t2f3_r2 | fail, 5 turns, 39 s | timeout, 28 turns | timeout, 21 turns |

- grep fails 3 of 3 with 664 output tokens and the same eight calls each time.
- undo fails 3 of 3. The two reruns are equal turn for turn (28 answers with the same token counts, 8,426 output
  tokens, 41 calls of which 9 Edit, 11 error results). The row is another trajectory (20 turns, 9,252 tokens,
  36 calls of which 2 Edit, 7 error results). Where the row leaves the reruns was not looked for.
- template fails 3 of 3 with three trajectories: the row ends at turn 10 with no edit; r1 edits three times
  (27 calls, 8 error results) and times out; r2 never edits (58 Bash and 1 Read) and times out. The three share
  turns 1 and 2 (102 and 154 output tokens); r2 leaves at turn 3, the row and r1 part at turn 4. The cause was
  not looked for; the time of `..` in `ls -la` is still not pinned (G709).

## Verdict by the pre-set rule

**NOT CONFIRMED.** The rule asked for 25 or more and no task passing in t2_free, other than grep, failing in
both solo reruns. The score is 23 and template, which passes in t2_free, fails in the row and in both reruns.
By the rule's last line (24 or fewer after reruns) the server changes with the reference prompt are not a net
gain on this set.

With t2_free2 (24, same binary and harness, no sentence): 23 against 24 is a one-task difference, not a gain
either way. Neither arm beats t2_free's 24.

The rule also says the changes "stay behind their flags". They are the defaults of 40db3e8c. Because the arm
was not one change, this row cannot place the loss on the server, so the defaults are decided on a like-for-like
reference (G720), not here (recorded in G718).

## Prediction against measurement

| Quantity | Predicted | Measured | |
|---|---|---|---|
| Score | 25 (24 to 26) | 23 | missed, 1 below the range |
| weekdays | pass | pass, 260 s, 13 turns | held |
| undo | counted as half | timeout 3 of 3 | missed |
| grep | fail | fail 3 of 3 | held |
| intervals | pass | pass | held |
| template | not in the prediction | fail 3 of 3 | not foreseen |
| Answers at the limit | 0 | 0 | held |
| Wall | under 2,700 s | 2,636 s of task walls (2,705 s by the stamps) | held on task walls |
| Correct tasks per hour | 32 to 36 | 31.4 | missed, 2% below the range |
| First difference from t2_free | turn 2 or later | turn 2 for all 32 | held |

Why the score missed. The prediction was 24 + 1 (weekdays) + 0.5 (undo) - 1 (grep) = 24.5, written as 25.
Measured: 24 + 1 + 0 - 1 - 1 (template) = 23. Of the 1.5 below 24.5:
- undo, 0.5: its 3 of 3 passes were measured without the sentence and never with it. With the sentence it
  times out 3 of 3, as in t2_free.
- template, 1: not foreseen. It passed 3 of 3 in t2_free2 and in t2_free, so it got no loss term.
- The arm was not one change. The prediction said "same prompt; only result order and the drop differ". The
  harness pin also changed every turn-2 input. A prediction built on t2_free's per-task results assumed a
  like-for-like reference that no longer exists (G720).

Model correction: a per-task prediction takes its base rate from runs of the same harness, and a task with no
run in the arm's own cell (binary x prompt x harness) gets a loss term, as G715 (a) already asks for the guards.

Why the rate missed. undo ran to the 375 s limit and weekdays took 260 s, not t2_free2's 53 s. With undo
passing in t2_free2's 175 s the row gives 24 tasks in 2,436 s, 35.5 per hour [calc], inside the range.

## Diagnosis

Read by a read-only worker from the records; the items marked "checked" were read again from the records for
this read-out.

1. template, the row (checked): template.py is never edited: 20 calls, 19 Bash and 1 Read, 0 Edit. Turn 5
   starts git archaeology (reflog, fsck). Turns 6 to 9 call `git log --all --oneline -- template.py`; turns 8, 9
   and 10 are the same 113-token answer. The server log shows the duplicate-call drop, then "repeat turn spared"
   and the reminder, then "repeat turn ended". claude's result is "The server ended this turn: the answer
   repeated the conversation's previous answer." The tree is untouched, so 4 of 4 hidden tests fail. This is the
   rule as written in native/server_main.cpp (`ends` = due and repeat + 1 >= repeat_after + wait): before any
   edit it ends one answer later, it does not stop ending. Ending before any edit is a certain failure (G719).
   The worker counted 3 drops for template; the stderr tail holds 4 one-call drop lines around template's repeat
   lines and the first could not be attributed with certainty.
2. template against t2_free (checked): turns 1 are equal (102 tokens, the same two calls). Turn 2's input
   differs (the pinned dates above) with an equal prompt count (1,842), and turn 2's answer differs at its third
   call (154 against 159 tokens). The server also maps results in call order; the record stores results in the
   client's order, so the rendered order cannot be read from it. Which of the two (pin or server) sends
   template into git archaeology is not determined.
3. template, rerun 2 (checked): with no repeated answer the rule never fires, and the model still never edits:
   58 Bash calls on git objects until the timeout. So removing the early end does not by itself give a pass.
4. undo, the row (checked): 36 calls (32 Bash, 2 Read, 2 Edit; the edits at turns 6 and 10). Turns 12 to 20
   alternate two answers with no edit between: a 347-token pair of debug prints 5 times and a 994-token pair of
   tests 4 times. The period is 2, so the whole-answer repeat rule cannot fire. 0 client rejections, 7 error
   results. This is the case G707's rule D2 targets (G721). The reruns' undo was not classified.
5. The timed-out trees are not scored: e2e1.py sets `why = timeout` and skips the hidden tests (G669, open).
6. grep: the same code as in t2_free2, the final newline is lost (`end=""`).
7. No client-validator rejection in grep, undo or template (`rejected` is empty in the row and both reruns).

## Process

- The row's background command was launched with a 10-minute tool timeout by mistake. It did not kill the row:
  the row ran its full 45 minutes (rc 0, 32 tasks). No effect on the result; a near miss (G716 7).
- queue.log of the row holds every line twice (G716 8). The reruns' queue.log does not.

## Not claimed

- Not that the server changes cost template: the arm also changed the harness, and template's three runs here
  are three trajectories.
- Not that the sentence costs template or undo, though both pass 3 of 3 without it on this binary and fail
  3 of 3 with it: one row and two reruns per cell, the runs are not deterministic, and no cause was read.
- Not a rate for any task: 3 runs each.
- Not a gain or a loss against t2_free2: 23 against 24.
- Not a timed result: the load rose to 4.48 and the host was not checked for quiet.
- Not that G719's fix makes template pass: rerun 2 never edits without being ended.
- Nothing about the held-out set.

## What follows

1. G719: while no edit has succeeded the repeat-turn rule never ends a turn; it escalates through G707's note
   ladder. Tests first, then T1 on template, undo, weekdays, roman, flatten and the guards.
2. G721: G707's D2 must show at T1 that it reaches undo's period-2 alternation.
3. G720: the reference row is recorded again on the current harness with the old server flags
   (`--dup-calls keep --tool-result-order client --repeat-turn-unedited end`) when a full row is next
   affordable; until then only rows recorded after the pin are compared (t2_free2 and t2_free3 are).
4. G700 (a): the pair of grep runs per result order is still owed; grep now fails in call order in 7 of 7 runs
   (4 in t2_free2, 3 here).
5. G706 and G707 carry their open review issues; both drafts are uncompiled since their last round.
