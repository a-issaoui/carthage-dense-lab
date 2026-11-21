# T1: one reminder after an edit (G731) and tool results in call order (G740, part 3), written 2026-11-21 before the run

Two flags against the reference rows t2_rec and t2_rec2 (results/n37/t2_recovery): `--repeat-turn-edited remind` and
`--tool-result-order call`. Same variant, `--stagnation-note on`, greedy, thinking off. Two runs (`ro_a`, `ro_b`) of
10 tasks on the instrument with G740's part 1 (the box's TMPDIR). The two flags share one run because their tasks
are disjoint apart from weekdays, and the server log names each firing (`N5 G731`,
`carthage_tool_results_reordered_total`).

Tasks:
- G731 target: undo (ended at turn 22 by the repeat rule after an edit, failing, in both reference rows).
  G731 guards: ringbuffer, weekdays (ended after an edit and passed in recorded rows).
- Order tasks (their first divergence between the reference rows is the completion order of parallel results):
  slugify, movefn, weekdays, extract, base, defaults. Guard: grep (7 of 7 failing in call order under the old
  reference prompt, G700 a).
- Instrument check: template (its outcome changed between the reference rows on the time of `..`).

Wall [estimate]: the nine reference tasks took 1,032 s and 821 s; with template and the load, about 20 min per run,
40 min in all. No reference run on the new instrument unless the rule below asks for one.

Numerics tier: byte_identical for a request with one tool result per message and no repeat after an edit; no kernel,
dispatch or VRAM change; the reminder adds about 40 prompt tokens to a reminded request [calc: its token count].

Predicted [estimate unless marked]:
- undo: the reminder fires in both runs; undo passes in at most 1 of 2 (in the records the same end fell on 4
  passing and 4 failing turns).
- Order tasks: the two runs' requests are byte-identical on at least 5 of the 6 (ids and the billing suffix
  normalised), against 0 of 6 between the reference rows [measured]. All six pass in both runs.
- grep: passes in both runs (the failure belonged to the old prompt).
- template: identical requests in both runs, the same outcome twice.
- G735 (`--edit-evidence followup`) is not in this run: in the 30 recorded runs where it would apply, no answer
  after that point repeats the one before it [measured, g735_t0], so the flag changes no recorded request.

Decision rule, fixed now:
- `--repeat-turn-edited remind` becomes the default if undo passes in at least 1 of 2 and neither guard fails in
  both runs. It stays off, the result kept, if undo fails twice. A guard failing twice: cancelled.
- `--tool-result-order call` becomes the default if grep passes twice, no order task fails twice, and at least 5 of
  6 order tasks have identical requests across the two runs. grep failing twice: cancelled as in G700 a. Otherwise
  it stays `client` and the divergence is left to the read-out protocol.
- A task that fails in both runs and passed in both reference rows is attributed through the log; if the log shows
  neither rule fired in it, one reference run on the new instrument (same 10 tasks) decides between the instrument
  and the flags.

## Addendum 2026-11-21 21:50, before the run: the reference moved to the final model configuration
The model decision came first (G742, G626 a): kat-dev-g64s.cbin at the 32,768 window, server sha256 bdd3c995...,
row gptq/g64s_w32 (25 of 32). This T1 runs on that configuration, so its reference for the ten tasks is that one row:
nine pass, undo included (11 turns), and grep fails (4 turns, 1 hidden test of 3). Consequences, fixed now:
- undo no longer fails without the flag, so "undo passes" shows no gain. `remind` becomes the default only if no task
  that passed in the reference fails in both runs and the counter carthage_repeat_turn_reminded_edited_total is above
  zero in at least one run whose task then passes; otherwise it stays off, with T0 (4 of 8 ends after an edit fail) as
  its only evidence, and waits for the next full row.
- The call-order rule is unchanged (grep passes twice, no order task fails twice, 5 of 6 order tasks with identical
  requests between the two runs). grep failing in the reference under client order makes a grep pass informative.
Wall [estimate]: 690 s per run in the reference, about 25 min for both.

## Read-out 2026-11-21 22:45 (ro_a, ro_b; rc 0, no infra failure) [measured; attribution from the recorded requests and server.err]
| | reference g64s_w32 (flags off) | ro_a | ro_b |
|---|---|---|---|
| passed of 10 | 9 | 7 | 7 |
| fail | grep | grep, extract, undo (timeout, 24 turns) | the same three, the same turn counts |
| wall s | 690 | 986 | about 1,050 |

Decisions by the rule fixed before the run, each flag on its own:
- `--repeat-turn-edited remind` stays off: undo and extract pass in the reference and fail in both runs. By the log
  the reminder is not their cause: it fired once per run, in extract at answers 7 and 8, after the task had left
  the reference's path at answer 2; the model repeated the same 308 tokens after the reminder and the turn was
  ended one answer later. Effect measured: two more turns, no change of behaviour. It did not fire in undo (no two
  consecutive identical answers; the repeats there have period 6). Prediction "the reminder fires in undo in both
  runs": wrong.
- `--tool-result-order call` stays `client`, cancelled by two gates: grep fails twice, and an order task (extract)
  fails twice. Attribution: grep's four answers and its final file are byte-identical in the reference and both
  runs (the flag is not its cause; prediction "grep passes" wrong, the failure is the model's, a last line printed
  without its newline). undo and extract leave the reference at the first message whose results the reference's
  client sent out of call order; in call order both take a failing path, identically in both runs.
- The identity gate alone passes: with results in call order all ten tasks have identical requests in the two runs
  except slugify (a time in `ls -la`: the `..` entry, 21:48 against 22:05), 5 of 6 order tasks as predicted; nine
  of ten tasks have identical answers. Call order makes the runs repeat; it does not make them pass.
- The counters named in the rule were not recorded by any run file; the firings are read from server.err and
  derived from the requests (G763).
Findings registered: a repeat of period greater than one is not seen by the repeat rule (undo, G761); an edit that
imports a module never created, then identical failing runs (extract, G762); the missing end-of-run metrics dump
(G763); the `..` time still differs between runs after G740's part 1 (G764).
Wall prediction (25 min for both): 34 min measured, 36% over: the estimate assumed the reference's paths; undo alone
ran to its 375 s limit twice.
