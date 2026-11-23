# T1 score: server end gate + server list (arm C), results/n37/t1_gate run1/run2

CPU only. SEAM: <repo-root>/build/anthropic_map (commit 5620d7e0 build). Each task's final request body
through op end_gate; fed blocks and the answer after them from the served frames of raw_turns.jsonl. Rows: the
server's list notes are rendered into the server's prompt only, never into the client body, so they are NOT in the
raw log; the rows the gate named were recovered verbatim from the marker blocks and passed as `rows`. List notes per
task (R-line count, message attached) are therefore not recoverable from these records: only the counters
(ledger_list_total 11, 80 s, 0 failed, 0 units cut, per run). Reference wall: g64s_w32 (G798).

## Per task-run

| run | task | pass | ref g64s_w32 | fired (server) | then | counted markers in final body (trig,row,msg) | first_marker_msg | last_edit | gate pass | u_criterion | N1 tokens | wall s | ref wall s | end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | getpath | P | F | stop R8 | end | - | -1 | 5 | no | None | - | 90 | 305 | end |
| 2 | getpath | P | F | stop R8 | end | - | -1 | 5 | no | None | - | 91 | 305 | end |
| 1 | grep | F | F | stop R2 | call | (stop,2,7) | 7 | 3 | no | na | - | 74 | 30 | end |
| 2 | grep | F | F | stop R2 | call | (stop,2,7) | 7 | 3 | no | na | - | 74 | 30 | end |
| 1 | movefn | P | P | - | - | - | -1 | 5 | no | None | - | 64 | 51 | end |
| 2 | movefn | F | P | repeat | call | (repeat,0,23) | 23 | 5 | no | None | dates | 169 | 51 | guard |
| 1 | winner | P | F | stop R6 | call | (stop,6,39) | 39 | 35 | no | no | - | 337 | 60 | end |
| 2 | winner | P | F | stop R6 | call | (stop,6,39) | 39 | 35 | no | no | - | 339 | 60 | end |
| 1 | config (guard) | P | P | stop R9 | call | (stop,9,13) (stop,9,15) (stop,9,17) (stop,9,19) | 13 | 7 | no | no | - | 192 | 36 | guard |
| 2 | config (guard) | P | P | stop R9 | call | (stop,9,13) (stop,9,15) (stop,9,17) (stop,9,19) | 13 | 7 | no | no | - | 187 | 36 | guard |
| 1 | defaults (guard) | P | P | stop R3 | call | (stop,3,7) (stop,3,11) | 7 | 9 | YES | na | - | 182 | 39 | end |
| 2 | defaults (guard) | P | P | stop R3 | call | (stop,3,7) (stop,3,11) | 7 | 9 | YES | na | - | 182 | 39 | end |
| 1 | ringbuffer (guard) | P | P | stop R8 | call | (stop,8,9) | 9 | 9 | no | None | - | 98 | 54 | end |
| 2 | ringbuffer (guard) | P | P | stop R8 | call | (stop,8,9) | 9 | 9 | no | None | - | 98 | 54 | end |
| 1 | unique (guard) | P | P | - | - | - | -1 | 5 | no | None | - | 48 | 34 | end |
| 2 | unique (guard) | P | P | - | - | - | -1 | 5 | no | None | - | 48 | 34 | end |
| 1 | validate (guard) | P | P | - | - | - | -1 | 5 | no | None | - | 62 | 56 | end |
| 2 | validate (guard) | P | P | - | - | - | -1 | 5 | no | None | - | 63 | 56 | end |
| 1 | wrap (guard) | P | P | stop R5 | call | (stop,5,7) | 7 | 3 | no | na | - | 69 | 30 | end |
| 2 | wrap (guard) | P | P | stop R5 | call | (stop,5,7) | 7 | 3 | no | na | - | 69 | 30 | end |

Server fires per run [measured, counters + stderr]: run 1: 7 stop/U (6 then call, 1 then end: getpath); run 2: the
same 7 plus 1 repeat/F (movefn, spared then fed, then call). 15 fires, 14 followed by a tool call (93%; predicted >=15
of 16). The extra counted markers in config (3 per run) and defaults (1 per run) were written BY THE MODEL, copying
the block (config even increments the counter: "stop 2/1", "3/1", "4/1"); the SEAM op counts them as markers
(finding below). Counted markers never exceed the server fires in effect: the budget was already spent.

## Rule of prediction.md, line by line

| condition | measured | holds |
|---|---|---|
| >= 3 of 8 gate passes | **0 of 8** (getpath 0/2: passed both, but the block was answered with an end, no counted marker; winner 0/2: passed both, last_edit 35 < marker 39, no edit after the block; movefn 0/2: run 1 passed with no fire, run 2 failed after F; grep 0/2: failed) | no |
| no guard fails in both runs | guards 12/12 pass | yes |
| no guard times out after a fire | 0 timeouts | yes |
| gated wall <= +60% | +94% on the fired task-runs (2,252 s vs 1,160 s); +276% without getpath, whose reference ran into the 300 s limit (305 s); all 20 task-runs +82%; unfired task-runs +24% | no |
| u_criterion met on >= half of eligible U fires | 0 of 4 eligible (config x2, winner x2 "no"; grep, wrap, defaults "na"; ringbuffer, getpath not bound to a run) | no |

**Verdict: <= 1 of 8 -> the gate is cancelled** ("fails alone" until an all-on arm, G787). Also failing on their own:
wall (+94% against <= +60%) and U (0 of 4: the U-only cancel applies too). No guard break and no timeout traces to a
fire, so no C1-only cancel is needed beyond the gate cancel. The 2-of-8 branch (keep counters, N1 and the list
writer, measure the list writer alone at T2-B) does not apply by the rule.

Beside the rule [measured, no claim]: raw target passes 5 of 8 (getpath 2/2, winner 2/2, movefn 1/2, grep 0/2) against
g64s_w32's 1 of 4 on the same tasks (getpath F, grep F, movefn P, winner F). None of the three gains is a gate pass:
getpath and winner were already right when the block came (no later edit), movefn run 1 never fired. If the gain is
real it comes from the server list (list notes in the prompt) or run-to-run variation; only a list-only arm
(T2-B-like) separates them; the rule does not order one at <= 1 of 8.

Counting edge: ringbuffer (guard) makes its edit in the marker's own message, after the block (the bound call is an
Edit), so last_edit == first_marker_msg (9) and the strict `>` of the rule counts no edit after the block. It
changes no target count (no target has last_edit == first_marker_msg); the rule's wording should say "an edit call
after the marker block, the marker's own message included".

## movefn run 2 (failed)

m5 edits utils.py, report.py and schedule.py to import parse_date from a module `dates` it never creates (run 1 wrote
dates.py with a Bash heredoc in the same reply and passed). From m8 every run fails `ModuleNotFoundError: No module
named 'dates'`; N1 attached the fact note (token "dates", path report.py) to each of those results from m8 on (20 notes
by the end). The model ran `ls`, `sys.path`, the same imports with different sys.path inserts (m9-m22), and at m17
even `find /tmp/w -name "dates*"` (empty) without creating the file. At m22 the repeat guard would have ended the turn:
the server spared it and m23 starts with the F block (repeat 1/1: the failing command, its output, the fact sentence),
followed by a call: the model Read report.py, schedule.py and utils.py (m23), then re-ran the identical three
failing imports (m25); the repeat guard ended the turn (budget spent). last_edit stays m5: no edit after the block.

## grep (both runs identical)

m3 edits find.py; m5 runs five probes on notes.txt (match, exit codes 0/1/2), all ok. The model ended; the server fed
the U block on R2 ("find: prints every line of FILE containing WORD as a substring, case-insensitive.", word "every")
and the model answered with a call: it wrote /tmp/w/_find_test.py (a subprocess test of its own cases), ran it ("All
tests passed."), deleted it, and ended ("All tests pass..."). No edit after the block; the hidden edge (a last line
without a newline) was not among its inputs; 1 of 3 hidden tests still fails. u_criterion "na" (R2 has no literal).

## Findings to register

1. **Model copies of the gate block count as markers.** In config the model re-emits "[Carthage end check: stop 2/1,
   R9] ..." (n > B) before its calls, 3 times per run, and in defaults once; ledger() counts them (exact template
   bytes + a tool_use after). Harmless for the budget here (already spent), but they inflate markers/metrics, feed the
   repeat guard (config ended by the guard after identical copies), and a copy written before any server fire would
   spend the budget and set `first_marker_msg` without the server having fed anything. Candidate fix: count a marker only when its n equals
   the running count + 1 and n <= B (a model copy with n > B or out of order never counts), or key markers to the
   server's own spare/prefix positions.
2. **The gate's blocks do not produce edits.** 15 fires, 14 calls, 1 edit after a block (defaults, a guard). The
   model answers U with a self-written probe or test that passes (grep, config) and F with Reads and the same
   failing command (movefn). u_criterion 0 of 4.
3. **Wall cost far above the model:** config 190 s vs 36 s (the copied blocks loop until the repeat guard), winner
   337 s vs 60 s (fire at m39, near the limit). Predicted +30-60%, measured +94% (fired), the model's per-fire cost
   (70-130 fed tokens + one call) misses the loops the block starts.
4. **List notes are invisible to any replay of client bodies:** the server attaches them to its own prompt only and
   logs neither their text nor their position, so T1 cannot report R-line counts per task. A stderr line per list
   note (task-blind: message index, R count, sha256 of the note) would make them auditable.
5. **Run-to-run divergence at m2 in movefn** (grep output order differs between runs: run 1 lists test_report.py
   first): runs 1 and 2 are not repeats of one trajectory on this task, so "2 runs" measures two different sessions.
