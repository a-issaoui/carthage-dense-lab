# Languages on the current rig, no gate, no lists (G793): prediction and rule, written 2026-11-22 23:10 before the run

Arm: kat-dev-g64s.cbin, window 32,768, server dddba0b6 `--stagnation-note on --repeat-turn-results same`, variant
run,build,short,terse,validator,selfcheck,lessons,free, task limit 375 s, rig at c0ab2936 (box G777, client end G778).
First batch: Go, 12 tasks (the shortest language batch). Budget about 45 to 75 min [estimate].

Prediction [estimate]: Go 3 to 5 of 12 (devset2_ref, on the old rig: 3 of 12, no box or pipe fault in Go).
Rule (fixed): this is the baseline the gate's language arm is compared with; no setting is chosen by its score; a
batch with an instrument flag (readout.py INSTRUMENT) is not counted, its cause is registered and it is rerun once;
timeouts are reported with the files' own score as well (G794 a); under-specified tasks are reported apart (G797:
for Go, the two tasks that need types only the tests name). Host note: CPU tests of the gate (nice, fake engine) may
run during this row; the load average is in the stamps.

## Read-out 2026-11-22 23:50 (d2go, rc 0, infra '') [measured]
| | this row (current rig) | devset2_ref d2go (old rig) | predicted |
|---|---|---|---|
| passed of 12 | **6** | 3 | 3 to 5 |
| timeouts | 2 | 3 | none written |
| no hidden test ran | 4 | 4 | none written |
| wall s | 2,019 | 2,332 | 45 to 75 min |
| turns | 138 | 132 | none written |
| peak MiB | 3,590 | 3,588 | none written |

- Passed: alphametics, crypto-square, dnd-character, error-handling, say, sublist. Timeouts: kindergarten-garden,
  word-search. No hidden test ran: matrix, palindrome-products, protein-translation, robot-simulator.
- The prediction missed upward (6 against 3 to 5). The old row's Go sessions showed no box or pipe fault (the
  classification of devset2_ref), so the rig fixes do not explain the difference on their own; crypto-square passed
  here and timed out with passing files there (G794). One row per rig cannot separate rig from run-to-run variation
  (G740: rows vary by 1 to 2 tasks of 32). No gain is claimed; this row is the Go baseline for the gate's arm.
- "No hidden test ran" on 4 tasks: the class is read before the gate arm (compile failure at the end, or the
  scorer); it is registered with this read-out.
- Host: load 1.5 at the start, 4.4 to 6.8 during the row (the gate's CPU tests, nice); timeouts are reported with that.

## Second batch: Rust, 13 tasks (written 2026-11-23 02:47 before the run)
Same arm and rule as above. Prediction [estimate]: 4 to 7 of 13 (devset2_ref on the old rig: 5 of 13 over two
batches, accumulate's pass tainted by the box fault G777, so 4 clean).

### Rust read-out (run 2026-11-23 06:06:02 to 07:14:49, git fa121002, server dddba0b6, rc 0) [measured, queue.log]
| | this row | prediction |
|---|---|---|
| passed of 13 | **3** | 4 to 7 |
| timeouts | 8 | none written |
| hidden tests failed | 2 (acronym 1 of 10, ocr-numbers 3 of 17) | none written |
| no hidden test ran | 0 | none written |
| wall s | 3,933 | 45 to 75 min |
| turns | 220 | none written |
| peak MiB | 3,590 | none written |

- Passed: gigasecond, nucleotide-codons, word-count. Timeouts: accumulate, decimal, doubly-linked-list, fizzy,
  luhn-from, macros, simple-cipher, xorcism.
- The prediction missed downward by one task (3 against 4 to 7). 8 of 10 failures are timeouts: on Rust the
  375 s budget, not the reading of the task, decides most sessions (cargo builds inside the box are part of each turn).
- Host: load 0.8 at the start, 4.9 at the end (a read-only diagnosis agent ran during the row): timeouts are
  reported with that caveat. This row is the Rust baseline for the list's arm (G806).
