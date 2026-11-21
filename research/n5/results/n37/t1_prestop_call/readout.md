# T1 read-out: the continuation that opens the tool call (G734, `--pre-stop-review call`), 2026-11-21

Two runs of 10 tasks, binary e6c718b3 (server sha 005329f8c207), `--stagnation-note on --pre-stop-review call`,
greedy, thinking off. Prediction and rule: prediction.md, written before the run. All numbers [measured].

## Verdict by the fixed rule: cancelled, the flag stays off
1 of the 5 voluntary-stop targets passes in both runs (the rule needs 2). No guard fails. The result is kept;
any new wording or mechanism is a separate experiment (G736).

| | call_a | call_b | t1_prestop pre_a / pre_b | predicted |
|---|---|---|---|---|
| Score | 6 of 10 | 5 of 10 | 5 / 4 | |
| Continuations fed | 9 | 7 | 8 / 8 | 8 |
| Followed by a complete tool call | 9 of 9 | 7 of 7 | 0 / 0 | at least 7 of 8 |
| Targets passing (of 5) | 1 (paginate) | 1 (paginate) | 0 / 0 | 2 in both runs |
| Guards passing (of 4) | 4 | 4 | 4 / 4 | 4 |
| Sum of task wall, s | 1028 | 1090 | 709 (pre_a) | |

Per task (identical in both runs unless noted): slugify, rle, grep, defaults pass; paginate passes; inventory,
wordfreq, version, logstats fail 1 hidden test each; undo passes in call_a (294 s) and times out in call_b (375 s).

## What the mechanism does
- It works as built: the model filled a complete call after every one of the 16 fed openings (0 of 16 under `on`).
  The call is a Read plus one to four shell checks with inputs the model chooses.
- paginate: the check printed a wrong page, the model edited again and re-ran; passes in both runs (0 of 4 `free`
  rows and 0 of 2 under `on`). This is the only case where the forced check found the fault.
- The four other targets: the check ran and every printed value looked right to the model, because the failing
  input was not among the ones it chose. Hidden tests re-run on the final trees (boxed):
  - wordfreq: `n = -1` returns all but the last pair; the check tried `n = 0` only (the docstring says `n <= 0`).
  - version: `newest(["1.9", "1.10", "1.2"])` gives 1.9; the check tried `newest` on single-digit parts only.
  - logstats: the first error message loses a doubled space; no checked line held one.
  - inventory: `remove` with no quantity raises; the checks passed a quantity each time.
- Cost: +45% task wall against pre_a over the 10 tasks (1028 s against 709 s; part of it is the undo and defaults
  runs taking a different path). undo's timeout in call_b is one run; it is not a guard in the rule and is noted.

## Prediction against measurement
- Fires: 8 predicted, 9 and 7 measured (within one task each).
- Complete call: at least 7 of 8 predicted, 16 of 16 measured.
- Targets: 2 of 5 predicted [estimate, low confidence], 1 of 5 measured: a miss. Cause: the prediction assumed a
  forced check exercises the clause that is wrong; in 4 of 5 the model checks the cases it already implemented.
  The limit is the choice of inputs, not the absence of a check.

## Consequence
The five stable failures are no longer "the model stops without checking": with a check forced, 4 of 5 still stop
because the check cannot see the fault. The next experiment (G736) is about where the check's inputs come from.
