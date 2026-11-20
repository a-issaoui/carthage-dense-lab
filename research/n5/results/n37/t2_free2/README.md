# T2 read-out: one full `free` row on server 40db3e8c without the `validator` sentence, with the reruns, 2026-11-20

Prediction and rule: prediction.md, written before the run. Register: G714 (this result), G715, G716, and the
updates of G700, G703, G706 to G710, G713. All [measured] unless marked.

## Configuration

| | This row (t2_free2) | Reference (t2_free) |
|---|---|---|
| Server | carthage-server-40db3e8c (sha256 cc31d986...) | carthage-server-fbe6db2c |
| Server defaults | `--dup-calls drop`, `--tool-result-order call`, `--repeat-turn-unedited remind`, breaker `end` | breaker `end` |
| Variant | `run,short,terse,selfcheck,lessons,free` | the same plus `validator` |
| First prompt (slugify) | 1,511 tokens | 1,594 tokens |
| Harness | repository times pinned (G700 b, c), call ids and result hashes recorded (G705) | before both |
| Rest | greedy, thinking off, Claude Code 2.1.322, kat-dev.cbin, 375 s per task | the same |

Two changes against t2_free in one arm: the server binary, and the prompt without the validator sentence
(83 tokens shorter). That is one change too many (G715).

## Result

| | This row | t2_free | Predicted |
|---|---|---|---|
| Score | 24 of 32 | 24 of 32 | 25, range 23 to 26: 1 below the point, inside the range |
| Summed task walls | 2,480 s | 3,206 s | about 3,300 s (55 min) |
| Wall between the queue stamps | 2,536 s (17:54:53 to 18:37:09) | 3,305 s [calc] | - |
| Correct tasks per hour, on task walls (the record's field) | 34.8 | 27.0 | 26 to 30: **missed, 16% above the range** |
| Correct tasks per hour, on the stamps [calc] | 34.1 | 26.1 | - |
| Output tokens | 53,184 | 74,636 | - |
| Answers at the 4,096-token limit | 0 (longest answer 1,892 tokens) | 3 | 0 |
| Timeouts | 0 | 2 (undo, weekdays) | - |
| Decode [calc from the records] | 31.7 tok/s | 32.8 tok/s | 31 to 33 |
| weekdays | pass, 53 s | timeout | pass, under 300 s |
| Recovery rate | not computed (G708 open) | - | - |

The 34.1 of the first read used the stamps for this row and task walls for the reference. On one basis the gain is
27.0 to 34.8, or 26.1 to 34.1.

Load average: 1.94 at the start, 4.05 to 5.08 at the end. Reviews and workers ran on the host during the row.
t2_free ended at 4.36 to 4.83, so most of it is the engine's own threads, but the stamp cannot separate them
(G716 4). The wall is not claimed as a timed result.

## Per task, against t2_free

From `t1_batch/tools/readout.py t2_free.json t2_free2.json`. Every task differs from the reference at turn 1, as
expected: the system prompt differs.

| Task | t2_free | This row | Flip |
|---|---|---|---|
| slugify | pass, 70 s, 8 turns | pass, 43 s, 6 turns | |
| median | pass, 34 s, 6 | pass, 37 s, 6 | |
| lru | pass, 47 s, 5 | pass, 70 s, 6 | |
| csvreport | pass, 30 s, 4 | pass, 37 s, 5 | |
| roman | pass, 145 s, 9 | pass, 181 s, 13 | |
| paginate | fail, 24 s, 4 | fail, 28 s, 5 | |
| rename | pass, 34 s, 4 | pass, 31 s, 4 | |
| intervals | pass, 58 s, 6 | **fail**, 54 s, 5 | lost |
| config | pass, 62 s, 9 | pass, 61 s, 6 | |
| inventory | fail, 34 s, 5 | fail, 36 s, 5 | |
| wordfreq | fail, 38 s, 5 | fail, 56 s, 6 | |
| flatten | pass, 88 s, 8 | pass, 129 s, 10 | |
| rle | pass, 153 s, 11 | pass, 137 s, 9 | |
| duration | pass, 86 s, 7 | pass, 93 s, 6 | |
| binsearch | pass, 56 s, 6 | pass, 51 s, 6 | |
| ringbuffer | pass, 80 s, 9 | pass, 77 s, 8 | |
| grep | pass, 35 s, 5 | **fail**, 32 s, 4 | lost |
| unique | pass, 31 s, 5 | pass, 33 s, 5 | |
| movefn | pass, 52 s, 5 | pass, 55 s, 5 | |
| validate | pass, 56 s, 5 | pass, 48 s, 5 | |
| winner | fail, 71 s, 8 | fail, 134 s, 11 | |
| wrap | pass, 124 s, 13 | pass, 51 s, 6 | |
| table | pass, 64 s, 6 | pass, 72 s, 8 | |
| version | fail, 60 s, 6 | fail, 39 s, 5 | |
| undo | timeout, 375 s, 21 | **pass**, 175 s, 9 | gained |
| getpath | pass, 104 s, 6 | pass, 159 s, 8 | |
| weekdays | timeout, 375 s, 8 | **pass**, 53 s, 5 | gained |
| logstats | fail, 51 s, 6 | fail, 44 s, 5 | |
| extract | pass, 42 s, 5 | pass, 38 s, 5 | |
| base | pass, 360 s, 19 | pass, 225 s, 13 | |
| defaults | pass, 91 s, 9 | pass, 80 s, 7 | |
| template | pass, 276 s, 12 | pass, 124 s, 13 | |

Still failing in both rows: paginate, inventory, wordfreq, version, logstats, winner. All six were predicted.
undo was predicted to fail and passes.

## Reruns

| Run | Tasks | Result |
|---|---|---|
| template_r1, template_r2 | template | pass, pass; 13 turns and 2,673 tokens each, as in the row: template 3 of 3 |
| reruns/t2f2_r1 | intervals, grep, undo | fail, fail, pass (undo 9 turns, 86 s) |
| reruns/t2f2_r2 | intervals, grep, undo | fail, fail, pass (undo 18 turns, 306 s) |
| reruns/rerun1 | - | did not start: its work directory already existed (G716 1); the failed start is kept in reruns/queue.log |

intervals and grep fail 3 of 3. Their prompts, answers and results are equal in the three runs once call ids and
the order of results in the record are set aside (1,172 and 645 output tokens each time). readout.py prints "first
difference at turn 2" for them because it compares the ids (G716 2).

undo passes 3 of 3 but is not deterministic: 9, 9 and 18 turns, 175, 86 and 306 s. The first differing request is
turn 4 in both reruns, with an equal prompt token count: `ls -la` prints the time of the parent directory `..`
(18:22 in the row, 18:46 and 18:50 in the reruns). That time is not pinned (G705 3, G709).

## Which change lost intervals and grep

Three more short runs of the two tasks on the same binary, with the row and its two reruns in the last line:

| Prompt | Tool results | Run | intervals | grep |
|---|---|---|---|---|
| with the validator sentence | client order | t2f2_validator_client | pass (6 turns, 64 s) | pass (5 turns, 36 s) |
| with the validator sentence | call order (default) | t2f2_validator | pass (6 turns, 76 s) | fail (5 turns, 36 s) |
| without | client order | t2f2_client | fail (5 turns, 53 s) | fail (4 turns, 34 s) |
| without | call order (default) | t2_free2, t2f2_r1, t2f2_r2 | fail 3 of 3 | fail 3 of 3 |

intervals follows the sentence: 2 of 2 with it, 0 of 4 without, in either order. grep needs the sentence and the
client's result order. The first three cells hold one run each, so this table is not a rate. With the sentence the
first difference from t2_free is at turn 2; without it, at turn 1.

## Diagnosis of intervals and grep

Read by a worker from the records; the two expressions were checked in the recorded edits.

- No drop, reminder or repeat rule fired in these runs, and no call was rejected. The server's duplicate drop and
  reminder are ruled out. grep already differs at turn 1, before any tool result, so result order is ruled out for
  grep in the cell without the sentence.
- intervals: the final code merges on `a <= end + 1`, so adjacent intervals become one. The hidden test wants (0,0)
  and (1,4) kept apart. The model's own probe carries the same misreading and confirms it. The reference run
  happened to probe a case that exposed it.
- grep: the code prints with `end=""` and loses the final newline when the last line has none. The reference passed
  by construction (rstrip, then print). Neither run tested the case.

Both are the model's untested edge: its self-check inherits its own reading of the task (G710). A prompt 83 tokens
shorter, or two results in another order, tips them. Neither change has a defect.

## Verdict by the pre-set rule

**NOT CONFIRMED.** The rule asked for 24 or more and no task passing in t2_free that fails in both solo reruns.
The score is 24, but intervals and grep fail in the row and in both reruns. t2_free stays the reference. This
result is kept as measured.

The rule also says the change that caused a loss is cancelled. The 2x2 names the removal of the sentence for
intervals, and the sentence together with call order for grep. So the next arm is the one-change arm, t2_free3:
t2_free's variant with the sentence, binary 40db3e8c with its defaults. Its prediction.md is already committed
(25 of 32, range 24 to 26). A pair of grep runs per result order then decides the default of `--tool-result-order`
(G700 a).

## Prediction against measurement

| Quantity | Predicted | Measured | |
|---|---|---|---|
| Score | 25 (23 to 26) | 24 | inside the range, 1 below the point |
| weekdays | pass, under 300 s | pass, 53 s | held |
| Still failing | paginate, inventory, wordfreq, version, logstats, undo, winner | the same without undo, plus intervals and grep | missed on three tasks |
| Answers at the limit | 0 | 0 | held |
| Correct tasks per hour | 26 to 30 | 34.8 | missed, 16% above |
| Decode | 31 to 33 tok/s | 31.7 [calc] | held |
| template | -0.3 of a task | 3 of 3 | held |

Why the score prediction missed. It gave the 25 tasks that had never run without the sentence a loss term of 0.5.
The loss was 2. The arm changed two things, so the prediction had no way to place the loss, and the T1 guard set
held neither intervals nor grep (G715). The gain on undo was not predicted either: the prediction counted it as
still failing.

Why the rate prediction missed. It kept t2_free's wall of about 55 minutes. weekdays and undo no longer run to the
375 s timeout, which gives back 522 s [calc]; base and template give back another 287 s [calc]. Model correction:
a rate prediction subtracts the timeouts that the predicted passes remove.

## Not claimed

- Not a gain in score: 24 against 24.
- Not that the server changes cost intervals or grep. t2_free3 measures them alone.
- Not that undo is fixed: 3 of 3 passes, but the runs differ and one took 306 s of 375 s.
- Not a timed result: the host was not quiet during the row.
- Not a pass rate for any cell of the 2x2 with one run.
- Nothing about the held-out set.
