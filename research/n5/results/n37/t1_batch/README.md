# T1 read-out: the batch of four fixes (G695 a, G698 a, G700, G703 a), 2026-11-20

Server 40db3e8c (sha256 cc31d9869b0a), Claude Code 2.1.322, greedy, thinking off, `free`. Prediction: prediction.md
(written before the run). All numbers [measured] from the row records here; reference row t2_free.

| Row | Tasks | Predicted | Measured | Verdict by the written rule |
|---|---|---|---|---|
| b_clauses (`clauses` in place of `selfcheck`) | 6 targets + 4 guards | 2 of 6 targets (1 to 3), list written in at least 5 of 6, guards 4 of 4 | 1 of 6 (winner), list in the asked form in 0 of 6, guards 4 of 4 | undecided, one rerun |
| b_clauses_rerun | the 6 targets | - | 0 of 6 | **cancelled** |
| b_srv1, b_srv2 (the same row twice) | 7 | at least 5 of 7 identical turn for turn | 4 of 7 identical; 6 of 7 and 7 of 7 pass | not met |
| b_noval (no `validator` sentence) | 7 | at least 6 of 7 pass | 7 of 7 | **confirmed** |

## The checklist sentence (G698 a): cancelled
- The model does not write the list: no `->` line before the first edit in any of the 12 target runs. logstats
  writes the docstring's rules without outputs; the others edit at their third answer with no list.
- winner passed once (13 turns) and failed in the rerun (7 turns) with no list in either: its pass is not the
  checklist's. paginate, inventory, wordfreq and logstats are identical turn for turn in both runs and fail.
- Model bug of the prediction: it assumed an instruction sentence is followed. The `terse` sentence (one sentence
  between calls, G704 1) is the first suspect; not tested. The arm is kept as failed, not revised in this experiment.

## The same row twice (G700): 4 of 7 identical
- Identical: slugify, median, csvreport (as predicted) and weekdays (13 turns, 6,090 tokens, both pass).
- ringbuffer differs from answer 5 and base from answer 7: the previous answer, the prompt token count (3,028 and
  4,386) and the stored results are equal in both runs, and the answers differ (607 against 636 and 549 against 865
  output tokens). The record cannot tell a result that differs past the snippet's cut at an equal token count from
  an engine cause (G705 2). The harness now stores a hash of the whole request and of each whole result (this
  commit), so the next row decides it.
- template differs from answer 2 (prompt 2,330 against 2,326 tokens) and fails in b_srv1 (27 turns, 334 s) and
  passes in b_srv2 (13 turns): one row cannot be trusted on template.

## weekdays passes, 2 of 2 (it timed out in t2_free and its two reruns, and failed in g640_a, g640_b and g695_a)
Answers 0 to 3 equal t2_free's. Answer 4 is the same call written four times: stopped at 1,876 tokens (G640) and
served as one call (G695 a) where t2_free served 4,096 tokens of text. The model then edits at answer 7 and passes
at 262 s and 259 s of 375 s. The server's drop counter is not in the row files (G705 4): the attribution is from
the transcript.

## No `validator` sentence (G703 a): confirmed
7 of 7 including roman and flatten; zero client rejections is not checked here (the box answers yes in `free`).

## Dup drop and result order: no guard failed at a turn where a call was dropped (rule: not cancelled).

## Correct tasks per hour (sum of task walls; small rows with different task sets, not comparable to each other)
t2_free 24 of 32, 27.0 per hour. b_clauses 5 of 10, 27.7. b_srv1 6 of 7, 22.1. b_srv2 7 of 7, 28.5. b_noval 7 of 7, 40.5.

Not claimed: a score. Next: one full `free` row on this server without `validator`, `selfcheck` kept.
