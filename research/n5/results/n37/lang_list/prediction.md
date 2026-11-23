# Languages with the server's list (G804 a): prediction and rule, written 2026-11-23 05:17 before the run

Arm: server 2ce016b4 (binary ec5525b4), `--stagnation-note on --repeat-turn-results same --ledger server`, gate off;
kat-dev-g64s.cbin, window 32,768; variant run,build,short,terse,validator,selfcheck,lessons,free (as the baseline);
task limit 375 s. First batch: Go, the 12 devset2 tasks. Baseline on the same rig: lang_base d2go 6 of 12.

Prediction [estimate]: Go 6 to 8 of 12 (the list writer reads comments and docstrings with Pygments in any
language; the Go stubs are short, so the lists are short; 2 tasks need types only the tests name, G797).
Rule (fixed): a development measure, one row: 8 or more = a candidate gain in Go (a repeat follows); 5 to 7 = no
claim; 4 or fewer = a candidate loss, read first. Infra failure voids; timeouts reported with the files' own score
(G794 a); the under-specified tasks reported apart (G797).

## Read-out 2026-11-23 06:02 (d2go, rc 0, infra '') [measured]
| | with the server list | baseline (lang_base) | predicted |
|---|---|---|---|
| passed of 12 | **4** | 6 | 6 to 8 |
| timeouts | 2 (say, word-search) | 2 (kindergarten-garden, word-search) | |
| no hidden test ran | 4 (the same four) | 4 | |
| wall s | 2,566 | 2,019 | |

- Passed: alphametics, crypto-square, dnd-character, sublist. Lost against the baseline: error-handling (hidden tests
  failed), say (timeout); gained: none (kindergarten-garden still fails, now not by timeout).
- Lists placed in message 0 on every list request; 5 to 33 rows per task (the exercise texts are long).
- **Rule: 4 or fewer: a candidate loss; the cause is read first** (which list lines the model followed on
  error-handling and say; whether a long list costs the time). One row: a 2-task difference is inside G740's noise,
  so it is not called a regression either.
