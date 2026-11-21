# T1 read-out: the check that takes its inputs from the written contract (G736, `--pre-stop-review contract`)

2026-11-21. Two runs of 10 tasks, binary 2ebd0887, `--stagnation-note on --pre-stop-review contract`, greedy,
thinking off. Paired control: t1_prestop_call (call_a, call_b). Prediction and table: prediction.md. [measured]

## Verdict by the fixed table: cancelled (step 5), the flag stays off
G2 = 0, G1 = 0; a complete call after 15 of 15 feeds; T = 1 attributable target in both runs (inventory), U = 1.

| | con_a | con_b | call_a / call_b | predicted |
|---|---|---|---|---|
| Score | 5 of 10 | 5 of 10 | 6 / 5 | |
| Continuations fed, each followed by a complete call | 8 of 8 | 7 of 7 | 9 of 9 / 7 of 7 | at least 7 of 8 |
| Targets passing (of 5) | 1 (inventory) | 1 (inventory) | 1 / 1 (paginate) | 3 in both runs |
| Guards passing (of 4) | 4 | 4 | 4 / 4 | 4 |
| Sum of task wall, s | 983 | 1,113 | 1,028 / 1,090 | up to 1,130 |
undo (reported, not counted): a timeout and a failed hidden test; it passed in call_a and timed out in call_b.

## Paired per target against the control
- inventory: fail, fail -> pass, pass. The check ran `remove` on an unknown item, saw ValueError where the docstring
  says KeyError, and the model edited. Attributable.
- paginate: pass, pass -> fail, fail. The contract check ran seven named cases, all printed as expected; the failing
  input is not among them. Under `call` a shorter check happened to print a wrong page.
- wordfreq: fail in all four. The check is the model's earlier command again, byte for byte (`n = 0`, never a
  negative n), followed by "all stated rules are satisfied".
- version: fail in all four. The check is wider (nine compare cases, eight error cases, newest three times) and
  still runs `newest` on one-digit parts only.
- logstats: fail in all four. Four asserted cases, none with a doubled inner space.

## Prediction against measurement
Targets 3 of 5 predicted [estimate, low confidence], 1 of 5 measured: a miss, as for G734. The sentence changes
which inputs are tried (inventory in, paginate out) and how many, not whether the one failing input is found: the
net over the 5 targets is 1 under both wordings, with a different task each time.

## Consequence
Two wordings, two cancellations by rules fixed in advance. The opened call is reliable machinery (31 of 31 complete
calls over both experiments), but a check written by the same model, in the same pass, shares the blind spot of
the code it checks. No third wording is tried: on 5 tasks it would be fitting sentences to tasks. What remains
open is a check whose inputs do not come from the author's own pass (G738).
