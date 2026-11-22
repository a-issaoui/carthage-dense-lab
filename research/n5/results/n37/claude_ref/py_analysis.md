# Python development set: Claude (claude-opus-5-5) against KAT, same rig. Analysis 2026-11-22 09:55 [measured unless marked]
Rows: Claude 32 of 32 (154 turns, 150 calls, 1,026 s); KAT g64s_w32 25, t2_rec 26, t2_rec2 25.
Confound: the client asked Claude for adaptive thinking (154 of 154 requests; thinking present in 55 answers); KAT
rows are thinking off (G748). The reference is not a same-regime comparison.

## Failing hidden test per KAT failure (hidden tests re-run boxed on the trees KAT left; dossier/fails.json)
| task | rows failing | failing test | class |
|---|---|---|---|
| version | 3 of 3 | newest: '1.9' returned for '1.10' (g64s also compare '1.0' vs '1') | stated part never worked on (second function) |
| paginate | 3 of 3 | page_count [1,1,2,2,4,4] for [0,1,1,2,3,4] | stated part never worked on (second function) |
| logstats | 3 of 3 | first_error 'disk full' for 'disk  full' | text normalised that the text says to keep |
| inventory | 2 of 3 | errors leave stock: ValueError path | stated part never worked on |
| wordfreq | 2 of 3 | n <= 0 returns words | stated part never worked on |
| undo | 2 of 3 | undo/redo sequence; rec ended by the repeat breaker at 30 calls | semantics wrong, long loop |
| grep | 1 of 3 | trailing empty line in the output | output format |
| winner | 1 of 3 | 'draw' returned for an unfinished board | stated part never worked on |
| table | 1 of 3 | right alignment of a numeric column | output format |
| getpath | 1 of 3 | malformed path does not raise | misread |
| template | 1 of 3 | timeout (55 calls) | loop |

## How the two work (all 32 tasks)
| | Claude | KAT (3 rows) |
|---|---|---|
| calls in the first answer | 1.0 | 1.97 to 2.12 |
| first call reads source, tests and runs them in one command | 31 of 32 | 0 of 32 |
| tasks with an own check | 24 | 26 to 27 |
| tasks that delete their scratch files | 25 | 0 |
On the 11 tasks: Claude writes one check file or one heredoc that walks every clause of every docstring, runs it
once, deletes it. KAT on the "fix" tasks with a shipped test (version, paginate, inventory) writes no check at all in
any row and stops when the shipped test passes; on the "implement" tasks it writes many small checks (undo 10 to 12,
getpath up to 18, template up to 28) that repeat inputs it already handles.

## What this adds to the register (G723, G734, G736, G768: stop-time sentences and a fresh-context check, all cancelled)
1. The tasks and the rig are sound on Python: 32 of 32 is reachable through this client, box and scorer.
2. The gap is where those rows put it: a stated requirement not worked on. Claude's difference is not a stop-time
   check but the first step: it enumerates every function and clause before the first edit and edits all of them.
3. Untried and general: (a) the regime (thinking on, G748), now with direct evidence that the reference thinks;
   (b) one combined first read (source + tests + run) instead of 2 calls: a prompt-side efficiency lever;
   (c) a pre-edit enumeration ("functions and clauses in the files named") rather than a stop-time one.
Not to do: copy Claude's check files or answers into lessons (test-set leakage).
