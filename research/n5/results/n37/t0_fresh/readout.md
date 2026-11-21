# Read-out 2026-11-22 01:00 [measured]: cancelled by its rule
32 generations, greedy, thinking off, kat-dev-g64s.cbin at 32,768; 1,372 s of generation (median 1,220 output
tokens, 14.5 assertions per check). Files: gen.json (the checks), score.json (every run of every check), gen.log.

| | measured | predicted | rule |
|---|---|---|---|
| a usable check | 31 of 32 (roman cut at 3,000 tokens) | 30 to 32 | |
| the check passes on the reference solution | 17 of 31 | 22 to 28 | at most 4 wrong: 14 wrong |
| the check fails the files as shipped | 28 of 31 | none written | |
| GPU minutes | 23 | about 10 | |

Verdict: 14 checks wrong on a correct product, above the 8 that would have allowed one revision. G768 as designed
(a verdict from a check the model writes in a fresh context) is cancelled. No revision, by the rule.
Both predictions missed (solution passes by 5 tasks; GPU time by 2.3 times: the checks are longer than the 1,000
tokens assumed and each prompt carries the files). No model existed for either; the measured figures are now the model.

Why the 14 are wrong (the last lines of each run on the solution, score.json):
- a wanted value computed wrongly by the model (duration, wrap, table, undo, wordfreq, intervals, unique, rename): 8;
- a requirement the text does not state (lru: a capacity of 0 must raise; winner, getpath, template: an error type
  for an input the text does not name): 4;
- the script itself (flatten: a syntax error in an f-string; grep: a file the check never created): 2.
In most of them 1 to 3 assertions of 11 to 33 are wrong and the rest hold.

On the recorded products of the 8 tasks of ../t0_stops (task-runs; 4 of the 8 checks are among the 14 wrong ones,
so only the other 4 count):
| task (check right on the solution) | failing products the check fails | passing products it fails |
|---|---|---|
| paginate | 19 of 19 | 0 of 2 |
| inventory | 18 of 18 | 0 of 3 |
| version | 6 of 21 | none recorded |
| logstats | 2 of 22 | none recorded |
wordfreq, winner, table, intervals: the check fails nearly everything, passing products included (31 of 37 over
the 8 tasks): a wrong check, not recall.

What it says:
- Where the requirement is a literal in the text (paginate "0 when there are no items", inventory "Raises
  KeyError"), a fresh context turns it into the right assertion and catches every recorded wrong product.
- Where the wanted value must be worked out (a formatted table, a wrapped line, a duration), the model computes it
  wrongly about as often as it writes the code wrongly: the check has the author's weakness without the author's
  context. A verdict from it would send a correct product back to work in 14 of 31 tasks.
- The implied requirement (logstats) is missed by the check as it is by the code.
Open as an idea only, not a plan: assertions restricted to values quoted from the text (the G738 b direction,
"inputs enumerated mechanically from contract literals"); it needs its own prediction and rule.
