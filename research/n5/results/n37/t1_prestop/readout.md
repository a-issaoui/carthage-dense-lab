# T1 read-out: the forced continuation (G723, `--pre-stop-review on`), 2026-11-21, runs pre_a and pre_b

Server dce3c56f, `--stagnation-note on --pre-stop-review on`, 10 tasks, both runs rc 0, no infra line. [measured]

| Task | t2_rec | pre_a | pre_b | Predicted |
|---|---|---|---|---|
| paginate, inventory, wordfreq, logstats | fail | fail, same turn count, +4 to +6 s | same | 2 of the 5 pass in both runs: **miss, 0 of 5** |
| version | fail, 5 turns | fail, 5 turns | fail, 6 turns | (as above) |
| undo | fail, 22 turns | pass, 12 turns, 151 s | fail, 14 turns, 189 s | unchanged: 1 pass of 2, not claimed |
| slugify | pass, 5 turns, 39 s | pass, 8 turns, 71 s | pass, 5 turns, 45 s | pass, 1 to 3 more turns |
| rle, grep, defaults | pass | pass | pass | pass |

The sentence was fed 8 times per run (predicted 10: rle never got it in either run, slugify not in pre_a, version
not in pre_b; why those answers were not eligible is not examined, G734). After it the model made a tool call
**0 times of 16** (predicted at least 6 of 10 per run): it ended at once (the answer stops right after the
sentence), or added one line asserting the check ("All tests passed.", "I reread the request and run the changed
code...") without running anything.

## Decision (rule fixed in prediction.md)
0 of 5 voluntary-stop targets pass: **cancelled**. The flag stays off; the code and this result are kept.
`then="call"` is 0 of 16, under the rule's 3 of 10: the sentence is not acted on. Cause [reading of the 16
continuations]: a first-person statement in the habitual present, appended to an answer the model has already
closed, reads as one more closing line; nothing in it opens an action. No guard was lost (4 of 4, twice); cost when
on: +4 to +6 s per task.
Not replaced inside this experiment. The revised mechanism is a separate row and experiment (G734): the
continuation ends by opening the tool call itself (the format's own call tag), so the model has to fill in a check.
