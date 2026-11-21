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
