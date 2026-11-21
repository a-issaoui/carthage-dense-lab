# T1: the opened check takes its inputs from the written contract (G736, `--pre-stop-review contract`)

Written 2026-11-21 before the run. Plan, T0 read and Codex plan review: plans/2026-11-21_g736_contract_check.md.
One change against t1_prestop_call (call_a, call_b: the paired control): the fed sentence. Same 10 tasks, same
flags otherwise (`--stagnation-note on`), greedy, thinking off, two runs (`con_a`, `con_b`).

Targets: paginate, inventory, wordfreq, version, logstats (undo reported, not counted). Guards: slugify, rle,
defaults, grep.

Predicted:
- Tier: byte_identical up to each task's first voluntary stop after an edit [calc]; about 70 fed tokens once per
  conversation [calc from the sentence length].
- Fires 7 to 9 per run; a complete call after at least 7 of 8 [from call: 16 of 16 measured].
- Attributable targets passing in both runs: 3 of 5 (paginate as under call; wordfreq by "n <= 0"; inventory by
  "KeyError for an unknown item"; version and logstats not) [estimate, low confidence].
- Guards 4 of 4 in both runs. Sum of task wall up to 1,130 s per run (+60% on pre_a's 709 s) [estimate].

Decision table, fixed now, in this order (G2 = guards failing in both runs, G1 = in exactly one, T = attributable
targets passing in both runs, U = targets passing in at least one run; attributable = the check holds an input of
the failing clause and the model edits after its output):
1. G2 >= 1: cancelled.
2. A complete call after fewer than 75% of the feeds: not confirmed (the mechanism did not run).
3. T >= 2 and G1 = 0: confirmed for one T2 row against t2_rec and t2_rec2.
4. U >= 2, or T >= 2 with G1 >= 1: one third run, then the majority of three per task: confirmed if at least 2
   targets and all 4 guards pass by majority, else cancelled.
5. Otherwise cancelled; the flag stays off and the result is kept.
This T1 is tuning evidence (the sentence was written against these failures); effectiveness is claimed from the T2
row and the frozen held-out row only.
