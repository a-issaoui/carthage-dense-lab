# T1: the forced continuation (G723, `--pre-stop-review on`), written 2026-11-21 before the run

One change against row t2_rec (results/n37/t2_recovery): the flag `--pre-stop-review on`. Same binary (dce3c56f),
same variant, `--stagnation-note on`, greedy, thinking off. Two runs (`pre_a`, `pre_b`) of 10 tasks.

Targets (the 5 tasks that fail in all four `free` rows by a voluntary stop after an edit, plus undo): paginate,
inventory, wordfreq, version, logstats, undo. Guards (pass in all rows, each ends with a voluntary stop after an
edit, so the sentence fires in every one): slugify, rle, defaults, grep.
Wall [estimate]: targets 480 s + guards 330 s as in t2_rec, plus 40 to 90 s per task for the continuation: about
20 min per run, 40 min in all.

Numerics tier: byte_identical up to each task's first voluntary stop after an edit; no kernel, dispatch or VRAM
change; about 75 prompt tokens added once per conversation [calc: the sentence's token count].

Predicted [estimate; no measurement of this mechanism exists yet]:
- The continuation fires once in every task of the run (10 of 10; counter `then="any"` = 10 per run).
- After the sentence the model makes a tool call in at least 6 of 10 (`then="call"`); it ends again without one in
  the rest.
- Targets: 2 of the 5 voluntary-stop tasks pass in both runs. undo: unchanged (its turn is ended by another rule).
- Guards: 4 of 4 pass in both runs; each costs 1 to 3 more turns.

Decision rule, fixed now:
- Confirmed for T2: no guard fails in both runs and at least 2 of the 5 voluntary-stop targets pass in both runs.
- Cancelled (flag stays off, the result is kept): 0 or 1 target passes in both runs, or a guard fails 2 of 2.
- Undecided, one more run: a guard fails once, or targets pass in one run only.
- If `then="call"` is under 3 of 10, the sentence is not acted on: the wording is the fault, recorded as its own
  row before any new wording is tried in a separate experiment.
