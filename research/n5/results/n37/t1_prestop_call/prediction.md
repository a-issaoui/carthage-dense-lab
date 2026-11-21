# T1: the continuation that opens the tool call (G734, `--pre-stop-review call`), written 2026-11-21 before the run

A separate experiment from G723's T1 (results/n37/t1_prestop: cancelled, 0 tool calls after 16 continuations). One
change against row t2_rec: the flag `--pre-stop-review call` (a new binary that adds only this mode; `off` and `on`
are unchanged by its tests). Same variant, `--stagnation-note on`, greedy, thinking off. Same 10 tasks, two runs
(`call_a`, `call_b`), same rule.

Numerics tier: byte_identical up to each task's first voluntary stop after an edit; no kernel, dispatch or VRAM
change; about 50 tokens fed once per conversation [estimate], plus one tool round trip.
Wall [estimate]: 12 to 13 min per run as in t1_prestop, plus 20 to 60 s per continued task: about 35 min in all.

Predicted:
- The continuation fires in 8 of 10 tasks per run, as measured in t1_prestop [measured there; the other 2 edit
  through the shell after a failed edit call, G735]. Trajectories are identical to t1_prestop up to the firing [calc].
- A complete, valid tool call follows in at least 7 of 8 per run [estimate: decoding resumes inside the call tag].
- The check finds the fault only where the model picks an input in the failing area. Targets: 2 of the 5
  voluntary-stop tasks pass in both runs [estimate, low confidence: the first real measurement of whether a forced
  check is aimed well]. undo: not predicted.
- Guards: 4 of 4 pass in both runs; each continued guard costs 1 to 3 more turns and 20 to 60 s.

Reported besides passes (Codex plan review 14): per run, continuations with a complete call / not finished / cut at
the limit; the tool chosen; whether the call's result was followed by an edit; pass-to-fail changes.

Decision rule, fixed now (that of t1_prestop):
- Confirmed for T2: no guard fails in both runs and at least 2 of the 5 voluntary-stop targets pass in both runs.
- Cancelled (flag stays off, the result is kept): 0 or 1 target passes in both runs, or a guard fails 2 of 2.
- Undecided, one more run: a guard fails once, or targets pass in one run only.
- If complete calls follow but no target passes, the check runs and is aimed wrong: the next step is to read what the
  16 checks ran against each task's failing hidden case, not a new wording.
