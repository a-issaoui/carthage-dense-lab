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
