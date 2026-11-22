# Second session with an independent check as evidence (not a verdict). Written 2026-11-22 12:01, before any run.
Why: the thinking + sampling row shows the same four stop patterns as greedy (first defect fixed, the rest of the
contract not checked: paginate, inventory, winner; ringbuffer printed its own defect and went on). G768 measured
that a check written in a fresh context catches the literal clauses (paginate 19 of 19, inventory 18 of 18) but is
wrong on a correct product in 14 of 31 tasks, so it cannot be a verdict. Untested: the same check shown to the
model as evidence it must weigh against the text.
Design: products of row g64s_w32 (final configuration, 25 of 32). The recorded checks fire on 19 products
[measured, fire_g64s.json]: 6 failing (paginate, version: check right on the solution; grep, winner, table,
getpath: check wrong on the solution) and 13 passing (11 with a wrong check, movefn and extract with a right one).
One new session per fired task: request + check output; scored by the hidden tests. Same server, model file, window
and variant as the row; greedy, thinking off.
Prediction [estimate, low confidence]: gains 2 to 4 of 6 (paginate and version expected); breaks 1 to 4 of 13;
about 19 x 100 s = 32 min.
Rule (fixed): the mechanism goes on to a server-side build only with gains - breaks >= 2 and breaks <= 1.
Otherwise cancelled as designed; no second wording. A timeout of a passing product counts as a break.
Limits: a second session is not a continuation (no history), and the checks were generated once, greedy; a
development-set probe, never run on held-out.

## Read-out 2026-11-22 13:15 [measured] (res/second_g64s.json, 19 fired tasks, wall 2,351.6 s, 146 turns)
Gains 2 of 6 (paginate, winner; predicted 2 to 4). Breaks 3 of 13 (rename, movefn, extract; predicted 1 to 4; none a
timeout). Still failing: grep, table (timeout), version, getpath. Net -1.
Rule: gains - breaks >= 2 and breaks <= 1: NOT met. The second session with the one-step check as evidence is
cancelled; no second wording. Two of the three breaks (movefn, extract) had a check that is right on the reference
solution, so "the check can be wrong" did not protect a passing product: the model edits passing code when shown
any failure line. The rule-grounded checks (g2) are still measured for their own false-alarm rate, as written.
Instrument fault found 13:20 (fire.py and run2.py): only the shipped file names were copied from the product tree,
so files the first attempt created (extract: common.py; movefn: 1 of 3 hidden tests ran) were missing. extract and
movefn are invalid in both the firing table and this probe. On the 17 valid tasks: gains 2, breaks 1 (rename: a wrong
check, 5 identical answers, ended by the repeat breaker). Net +1: the rule is still not met; the verdict stands.
