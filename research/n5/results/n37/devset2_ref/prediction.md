# The first row on the second development set (G751 h): prediction and rule, written 2026-11-22 04:03 before the run
Arm: the final configuration as the KAT launcher serves it at commit c7b64932 (kat-dev-g64s.cbin, window 32,768,
`--stagnation-note on --repeat-turn-results same`, server e4ad99a4), the reference variant plus `build` (the
languages' tools allowed in the agent's box): run,build,short,terse,validator,selfcheck,lessons,free. 60 tasks in
batches by language (d2_go 12, d2_js1 7, d2_js2 6, d2_rust 13, d2_java 13, d2_cpp 9), task limit 375 s as the rows.
Preflight: 5 tasks, one per language, on the fake engine: the stubs fail their hidden tests, the scorers run.
Time: a batch starts only if its worst case (tasks x 435 s) ends before 06:10, so the GPU is free for the other
project's Sunday job (06:20 to 07:15); the rest runs after it. Budget: 2.5 to 5 h of GPU in all [estimate]; the
reason for more than 3 h is that no row of this set exists and every other language claim rests on it.

Prediction [estimate; G751 wrote 6 to 10 of 23 for Go and Rust, no measurement exists]:
- passed: Go 3 to 6 of 12, JavaScript 5 to 10 of 13, Rust 3 to 6 of 13, Java 4 to 8 of 13, C++ 0 to 3 of 9 (its
  stubs declare no function, G752 a): 15 to 33 of 60;
- 150 to 300 s per task; timeouts: up to a third of the tasks; peak under 3,600 MiB; every answer HTTP 200.
Rule (fixed):
- this is the set's reference, not a comparison: no setting is chosen by its score;
- a batch with an infrastructure flag is not counted; its cause is registered and it is rerun once;
- read afterwards, per language: which failures are the instrument's (G752 b, c, e: scorer limit, the `short` path,
  the cold Go cache) and which Python-specific prompt texts were served (G751 d); C++ is reported apart;
- every general finding is registered; nothing is tuned on a single task.

## Read-out 1, 2026-11-22 05:47: Go counted, JavaScript void (instrument) [measured]
| batch | tasks | passed | timeouts | hidden tests failed | no hidden test ran | wall s | turns | peak MiB |
|---|---|---|---|---|---|---|---|---|
| d2_go | 12 | 3 | 3 | 2 | 4 | 2,332 | 132 | 3,588 |
| d2_js1 | 7 | 1 | 6 | 0 | 0 | not counted | not counted | not counted |
- Go 3 of 12: inside the predicted 3 to 6, at its low end. Passed: alphametics, say, sublist. The 4 tasks where no
  hidden test ran are not all model failures: in matrix the type the hidden test needs is in neither the prompt nor
  the stub (G774); the other 3 are to be read the same way before the Go figure is used for anything.
- JavaScript is void by the rule above (an infra-flagged batch is not counted, is registered and runs once more):
  `npm install` and `npx jest` waited for a registry the box cannot reach, 1 or 2 two-minute waits in each of the 7
  timed-out tasks (d2_js1 6, d2_js2 1 before the stop); rectangles, the one pass, had none. The queue's own infra
  field was empty: the harness does not see this class (part of G775). The queue was stopped at 05:36 in d2_js2.
  Fixed for the wait (`npm_config_offline=true`, G775); both batches run again after the fix.
- Time per task, Go: 194 s mean (predicted 150 to 300).
