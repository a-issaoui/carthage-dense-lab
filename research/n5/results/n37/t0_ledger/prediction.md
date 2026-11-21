# T0: a no-progress ledger on the recorded runs (G761, G762), written 2026-11-21 23:20 before the replay's result is read

CPU only, held-out excluded by path, no server change. The replay scores four detectors on every recorded E2E-2
task-run of the KAT engine. Fingerprints: a call = tool name + canonical arguments; a result = its text with ids,
durations and clock times normalised; the epoch = the count of potentially mutating operations seen in the
conversation so far (edit tools whose result is not an error, and shell commands matched by a conservative write
heuristic). The epoch is a signal read from the conversation, not the state of the files: a shell write the
heuristic misses hides progress, and an edit call does not prove a change.
- D1 the answer equals the previous one (today's rule, for reference).
- D2 the last k answers repeat the k before them, k from 2 to 8, no mutating operation inside.
- D3 the same call with the same result in the same epoch, a 2nd time; D3b a 3rd time.
- D4 the same error line a 3rd time in one epoch.

Predicted [estimate; no measurement of these detectors exists]: D2 fires in under 5% of passing task-runs; D3 (2nd
time) fires in more than 20% of passing task-runs and is too loose; D3b and D4 fire mostly on failing ones; the
union D2, D3b, D4 reaches at least 25% of failing task-runs; failing runs that end with a voluntary stop after one
edit (paginate, version, logstats) are caught by none.

Rule, fixed now (thresholds are not changed after the read):
- A detector is built (behind a flag, as a note, never an end) if, counted per task-run at its first firing:
  failing / fired is 80% or more; it fires in at least 10% of all failing task-runs; and in the failing runs it
  catches, the median wall left after the firing is 60 s or more (early enough to matter).
- Passing runs in which it fires are listed one by one with the turns that followed: if more than half of them made
  their passing edit after the firing, the detector's note must be shown harmless on those tasks at T1 before any
  default; if the detector were an end it would have destroyed them, so no detector here may end a turn.
- Under 80% or under 10%: cancelled, the table kept.
- The note names what the server saw, nothing more: the repeated call or error line, quoted, and that no change
  operation was seen in the conversation since it first appeared. Once per epoch.
- A build is followed by T1 on undo and extract in call order plus guards; no default from the replay alone.
grep (a last line printed without its newline) is outside this: no repetition in it. Registered apart.

## Read-out 2026-11-22 00:15 [measured on the records; report.txt, t0_ledger.json, scripts beside this file]
50 runs, 622 task-runs (207 failing: 135 voluntary stops, 48 timeouts, 24 server-ended; 415 passing). Greedy reruns
repeat transcripts: 361 are unique (118 failing), so the rows are not independent; both counts are given.

| detector | fired | failing | passing | failing / fired | of 207 failing | median wall left, failing (s) | unique: fail / pass |
|---|---|---|---|---|---|---|---|
| D1 (today's rule) | 55 | 41 | 14 | 74.5% | 19.8% | 14.5 | 25 / 8 |
| D2 | 23 | 23 | 0 | 100% | 11.1% | 224.5 | 16 / 0 |
| D3 | 94 | 62 | 32 | 66.0% | 30.0% | 91.5 | 41 / 23 |
| D3b | 55 | 48 | 7 | 87.3% | 23.2% | 92.7 | 28 / 5 |
| D4 | 92 | 52 | 40 | 56.5% | 25.1% | 220.1 | 35 / 27 |
| D2, D3b or D4 | 114 | 69 | 45 | 60.5% | 33.3% | 195 | 46 / 30 |

Wall left is model time only (tool time excluded); the report has the upper bound with tool time, first-fire turn,
total turns and turns left, each with median and range, failing and passing apart.

By the rule:
- **D2: eligible to build** (100%, 11.1%, 224.5 s). First fire at turn 12 of 28 (medians), 15 turns left. No passing
  run touched. Coverage is small and narrow: 23 failing task-runs, 16 unique, 10 of the 23 in undo, 5 in weekdays.
- **D3b: meets the thresholds** (87.3%, 23.2%, 92.7 s). 7 passing runs touched, 3 of them edited after the firing
  (not more than half). It is the rule the server already has: G707's note at its second level (native/stagnation.h,
  on in every reference row since t2_rec, no task attributed to it). Nothing new to build from this line; the
  difference is the barrier (G707 also resets on a new non-read-only call), counted in the overlap section below.
- **D3: cancelled** (66.0%). **D4: cancelled** (56.5%): 27 of its 92 firings are the client's refusals
  ("requires approval", "Newline followed by # ... path validation"), 16 of them in passing runs; the other 65 are
  program errors, 24 passing and 41 failing. 30 of the 40 passing runs it fires on edit afterwards: an error
  repeated three times is normal work in progress, not a stall. The table is kept.
- **Not caught by anything: 138 of 207** (all five detectors: 132), of which 128 are voluntary stops with a wrong
  product and no repetition (version 21, paginate 19, wordfreq 19, logstats 19, inventory 18, grep 11, winner 8,
  table 5, intervals 4, four singles). A no-progress ledger cannot reach them at any threshold.

The two T1 failures that started this:
- undo in call order (ro_a, ro_b): D2 does not fire (the period is 6 and only 10 turns of it exist before the
  limit; k = 6 needs 12). D3b fires at turn 22 of 24. A note there has two turns left.
- extract in call order: no D2, no D3b. D4 fires at turn 4 (three parallel results in one turn), D3 and D1 at
  turn 8 of 9. The detector that sees it is one of the two cancelled ones.

Predictions against the result: D2 under 5% of passing: 0 of 415, held. D3 over 20% of passing: 32 of 415 (7.7%),
wrong (too loose by precision, not by that count). D3b and D4 mostly failing: D3b yes, D4 no (56.5%). Union at
least 25% of failing: 33.3%, held. Voluntary stops caught by none: held (128).

Practical value, apart from eligibility: the detectors that pass are D2 (new, 16 unique failing transcripts, two
tasks hold 15 of the 23) and D3b (already running as a note, no task gained in T1 or T2). Detection of repetition
is not what limits the score: 62% of the failures are stops on a wrong product with nothing repeated.

Not verified: the shell write and read-only heuristics are textual and were not audited call by call (216 of 7,627
Bash calls counted as writes); six n35 runs come from older server builds.

## Overlap with the note the server already has (G707, native/stagnation.h) [measured, report.txt addendum]
The replay of the existing rule agrees with the real server's "stagnation note:" lines in all 13 runs that had the
flag on (count per request and order). On the 23 failing task-runs where D2 fires (16 unique; all period 2, all
timeouts):
- in 17 (12 unique) the existing rule already has a note in the prompt when D2 would fire, in 16 a second-level one;
- in 6 (4 unique) it has none yet, and its first note lands on the results of that same turn: D2 is one answer
  earlier there, nothing more;
- 4 of the 23 ran with the flag on. undo (call_b, con_a, rec_a: one transcript) alternates A B A B, gets the first
  note, then runs A C A C A to the limit: C is a new shell command, the existing rule counts any new command outside
  the read-only tools as a barrier, the count restarts and the second-level note (the one with the directive) is
  never sent. template (t2_rec2) got both levels; the answer after the second-level note is again one of the block.

What this says about value: D2's detection is nearly all inside the existing note's. The gap the records show is
the barrier, not the detector: a cycle that swaps one of its commands for a new read-only-in-effect command resets
the existing count. The epoch of this replay (only potentially mutating operations reset) keeps counting there, and
that is the definition under which D3b measured 87.3%. No record shows a note of either kind turning a failing run
into a passing one (T1 and T2 of G707: none attributed); the expected task gain of a better-aimed note is 0 to 1
task [estimate], its certain effect is that the directive is no longer skipped.

## Decision 2026-11-22 (amended 01:30 after the sizing addendum, report.txt ADDENDUM 2, final.py) [measured]
- D2 without any shell-write heuristic (D2': the last k answers' calls equal the k before, no successful edit-tool
  call among the last k) fires on the same 23 task-runs, 0 passing; k = 2 alone gives the same 23; ignoring the firing
  answer's own edit result changes no firing turn in 622 of 622 task-runs, so the server can decide it from the request.
  Tasks: undo 10, weekdays 5, ringbuffer 3, movefn 2, template 1, config 1, logstats 1.
- The existing rule (native/stagnation.h) at its first note with the directive fires on 48 task-runs (42 failing, 6
  passing: 87.5%, 20.3% of failures), a strict subset of D3b. The epoch barrier would add 6 failing (undo 5, winner 1)
  and 1 passing (defaults) and needs a list of shell commands that may write. Not built: small, and the list is the
  kind of table the engine avoids. This replaces the first decision below ("both built").
- Built: D2' only, as a note, behind `--stagnation-cycle on` (default off), in native/stagnation.h (G765). D3 and D4
  stay cancelled. Its T1: ../t1_cycle.
- First decision (00:20, superseded): the period-k repeat and the epoch barrier, both built.

## grep (T0, results in ../t0_grep) [measured]
29 grep task-runs (11 unique transcripts), 18 pass, 11 fail, all 11 voluntary stops in 4 to 5 turns. No run ever
gave its function an input whose last line has no final newline: every check used the shipped notes.txt (which ends
in a newline), a missing path or an empty file. The task text and docstring do not mention the case. The failing
product line is `print(f"{i}:{line}", end="")` in all four failing transcripts; passing ones strip the newline and
let print add it (17 runs) or add it when missing (1). Replayed on CPU, the four failing transcripts fail
test_matches only (the hidden input ends without a newline). Two facts that bear on any fix: the tool result as the
client records it drops the output's trailing newline, so a bare run could not show the defect even on such an
input; the run file names no failing hidden test, only the count. Registered: G766, G767.
