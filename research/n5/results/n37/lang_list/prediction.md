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

## Rust, 13 tasks (written 2026-11-23 09:49 before the run)
Same arm (server ec5525b4, `--ledger server`), same rig and tasks as the Rust baseline (lang_base d2rust: 3 of 13,
8 timeouts). Rule (fixed): 5 or more = a candidate gain in Rust (a repeat follows); 2 to 4 = no claim; 1 or fewer =
a candidate loss, read first. Infra failure voids; timeouts reported apart.

### Rust read-out (run 2026-11-23 09:51:49 to 10:55:34, git c9ee56a8, server ec5525b4, rc 0) [measured, queue.log]
| | with the list | baseline (lang_base) |
|---|---|---|
| passed of 13 | **3** | 3 |
| timeouts | 7 | 8 |
| hidden tests failed | 3 | 2 |
| wall s | 3,664 | 3,933 |
| turns | 204 | 220 |

- Passed: gigasecond, macros, word-count (baseline: gigasecond, nucleotide-codons, word-count).
- **Rule: 2 to 4 = no claim.** Timeouts dominate both rows. Load 1.3 at the start, 5.5 at the end.
