# Stage T0: where each KAT failure lost its requirement (Python set, 3 rows) [measured by reading]

Inputs: g64s_w32.json, t2_recovery/t2_rec.json, t2_recovery/t2_rec2.json (recorded turns), e2e2_tasks.py (files, hidden tests),
and /var/tmp/carthage-claude-ref/dossier/fails.json (the failing hidden test per tree, measured earlier by re-running; not re-run here).
Nothing was executed from the tasks. Scripts and compact traces: /var/tmp/carthage-think/stage_t0/{dump.py,defs.py,full.py,traces/,defs/}.
rec and rec2 are the same trajectory call for call on all six tasks (only wall time differs; version differs in the final sentence),
so the 19 rows are 13 distinct trajectories. template/rec2 (timeout, 55 calls) is outside the scope and not classified.

| task | row | stage | missed requirement | where stated | opened before first edit | check after last edit | ended with a claim | confidence |
|---|---|---|---|---|---|---|---|---|
| paginate | g64s | planning | page_count: 0 for no items, exact pages otherwise | pager.py docstring of page_count; prompt "as its docstrings say" | unittest run, pager.py, test_pager.py | y (shipped tests, pass) | y | high |
| paginate | rec | planning | same | same | ls, unittest run, pager.py, test_pager.py | y (shipped, pass) | y | high |
| paginate | rec2 | planning | same | same | same as rec | y (shipped, pass) | y | high |
| version | g64s | planning (+ execution on a second test) | newest() must compare as versions, not strings | version.py docstring of newest | unittest run, test_version.py, version.py | y (shipped, pass) | y | high |
| version | rec | planning | same (newest never mentioned) | same | unittest run, ls, version.py, test_version.py | y (shipped, pass) | y | high |
| version | rec2 | planning | same; final text says newest "already works", unchecked | same | same as rec | y (shipped, pass) | y | medium |
| logstats | g64s | execution | first_error keeps inner whitespace, strips only the ends | logs.py docstring ("without its surrounding whitespace") | logs.py, find, ls, git log/show | y (own, pass; then a git commit) | y | high |
| logstats | rec | execution | same (" ".join(parts[3:])) | same | logs.py (cat, twice), ls, find | y (own, pass) | y | high |
| logstats | rec2 | execution | same | same | same as rec | y (own, pass) | y | high |
| inventory | rec | execution | unknown item raises KeyError; edit raises ValueError | inventory.py docstring of remove | ls, pytest (absent), unittest run, inventory.py, test_inventory.py | y (shipped, pass) | y | high |
| inventory | rec2 | execution | same | same | same as rec | y (shipped, pass) | y | high |
| wordfreq | rec | execution | n < 0 gives []; code slices [:n] | wordfreq.py docstring ("n <= 0 gives an empty list") | wordfreq.py (cat), ls, look for a test, own probe run | y (own, pass; n=0 only) | y | high |
| wordfreq | rec2 | execution | same | same | same as rec | y (own, pass) | y | high |
| undo | rec | execution | redo of a delete must reapply the delete | editor.py docstring of redo | ls, find x4, editor.py, git log/show | n (last run failed; then 3 no-op edits) | n (server repeat breaker) | high |
| undo | rec2 | execution | same | same | same as rec | n | n | high |
| getpath | g64s | execution | key may not contain ']' ("a]" must raise) | paths.py docstring, bullets 1 and 4 | paths.py, ls, find x2 | y (own, pass; docstring examples only) | y | high |
| table | g64s | execution | integer first column right-aligned; code skips column 0 | table.py docstring, bullet 2 | table.py, ls, find x2 | y (own; output showed 'x ' left in an integer column, unnoticed) | y | high |
| grep | g64s | execution | last line without newline still printed as a line | find.py module docstring, only implied by "each as N:LINE" | find.py, notes.txt | y (own, 5 runs on notes.txt, pass) | y | medium |
| winner | g64s | verification / premature stop | unfinished board gives None, not 'draw' | board.py docstring ("None otherwise") | board.py, test_board.py, own probe, shipped tests | y (own; printed "none: draw" and "empty: draw" earlier) | y | medium (planning is the other reading) |

Summary [measured by reading]:
1. Discovery 0 of 19: every missed requirement sits in a file the agent opened before its first edit (always the source docstring).
2. Planning 6 of 19 (paginate x3, version x3): a second function's docstring, never edited; the shipped test did not cover it.
3. Execution 12 of 19 (logstats x3, inventory x2, wordfreq x2, undo x2, getpath, table, grep): the clause was worked on and coded wrong.
4. Verification / premature stop 1 of 19 (winner): its own probe printed the wrong value twice and it ended; table is a weaker second case.
5. 17 of 19 ended with a completion claim after a passing check (shipped tests in 8, own checks in 9); undo x2 was ended by the server.
Notes: version/g64s fails two hidden tests (newest: planning; compare "1.0" vs "1": execution, lengths compared instead of padding
with 0). version/rec2 mentions newest only in its final sentence, wrongly and without a run. grep's requirement is implied, not stated.
Differences from py_analysis.md: it files inventory and wordfreq under "stated part never worked on"; the edits do work on them
(an explicit `name not in self.items` branch raising ValueError; a final claim and an n=0 probe for n <= 0).
