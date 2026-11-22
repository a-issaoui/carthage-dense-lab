# Rule-grounded checks (gen2.py). Written 2026-11-22 12:35, before the run.
Source: arXiv 2607.06636 (one test per enumerated spec rule: false alarms 33% -> 0% on large hosted models); never
measured on a small local model. The G768 prompt already asked for assertions "from the text" in one step; the change
is two steps: rules quoted verbatim with their stated result first (rules whose result must be worked out are left
out), then exactly one assertion per quoted rule.
Reference [measured, t0_fresh]: the one-step check is wrong on the reference solution in 14 of 31 tasks; fires on
paginate, version among g64s_w32's failing products.
Prediction [estimate]: wrong on the solution in 6 to 10 of 32; still fires on g64s_w32's paginate and version; fewer
assertions per task; about 32 x 40 s = 21 min GPU.
Rule (fixed): the grounded checks replace the one-step ones in any later build only with wrong-on-solution <= 7 of 32
AND paginate and version (g64s_w32 products) still caught. 8 or more: the two-step form is cancelled; no third wording.

## Read-out 2026-11-22 13:37 [measured] (g2/gen.json, g2/score.json; generation 21 min)
Wrong on the reference solution: 14 of 32 (predicted 6 to 10; the one-step form: 14 of 31). 7.4 rules per task.
Fires on all 6 failing products of g64s_w32 it could (paginate, grep, winner, table, version, getpath) and on 8 passing.
The wrong ones are check errors, not rig faults: wrong wanted values (weekdays, table, winner), the check's own
bugs (lru, rename finds the old name in itself, config), 2 syntax errors (validate, getpath), 1 stale name (extract).
Rule: 8 or more -> the two-step form is CANCELLED and the check line is closed; no third wording.
Prediction missed (14 against 6 to 10): the paper's effect (33% -> 0% false alarms) did not transfer to this model;
quoting the rule does not make the wanted value right. KAT cannot write a check precise enough to judge its own work.
