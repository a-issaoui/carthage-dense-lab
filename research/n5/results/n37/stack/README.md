# The general stack fixes of G635 / G636 / G533, measured on 16 E2E-2 tasks (2026-11-19)

The fixes (research/n5/results/claude_backend/e2e1/e2e1.py, tests in tests/test_e2e1_harness.py and
tests/test_evolve_loop.py). None names a task, file or function of E2E-2 or of the held-out set.
- **Permission policy (G635).** `git_read_rules`: `git -C <dir> log|show|diff|status|blame|rev-parse` on `.` and, in
  the `short` box, on its work directory. `DENIED` (`--disallowedTools`): `git *--output*`, `*--ext-diff*`,
  `*--textconv*` and `git -c *`. A deny rule wins over every allow rule, so a prefix rule cannot pass a writing flag.
- **`validator` (G635):** the client's two Bash validator rejections, stated once (the transcripts' messages: "Newline
  followed by # inside a quoted argument ..." and "Contains brace with quote character ..."). G390's HINT says the
  first, but its "single line" names a task word, so the rule is restated.
- **`selfcheck` (G636):** list every stated rule, check each with a quick test, fix what fails.
- **`lessons` (G533 route, no training):** research/n5/results/n37/lessons/lessons.md, the five lessons L1-L5 of
  stage 7's failures.md, reworded so that none names a task.
- **Prompt hygiene.** `e2e1.task_words` and `text_hygiene` are now the single implementation, and n36/evolve.py calls
  them. `variant_hygiene` checks the task-blind variants against every registered task set: E2E-2, plus the held-out
  set when `research/n5/results/n37/heldout/heldout_tasks.json` is in the tree. A test plugs in its own set. A run
  refuses a task-blind variant that names a task. evolve's `prompt_hygiene` also checks the lessons file.
  - Checked against the main checkout's held-out file (34 tasks, plugged in by path): 0 hits.
  - The older texts are not checked. They name common words that are also task words: TERSE 'answer' (held-out),
    HINT 'line', and others.

## Evidence the fixes failed first [measured]
- `perm_before.json` / `perm_after.json` were produced by tools/probe_perm.py: the real client 2.1.322 on the fake engine, one session per
  command.
  - Before: every `git -C` form is denied. Plain git log, show, blame and rev-parse already run, through the client's
    own read-only check. `git diff --output=o.txt` RAN through the old `Bash(git diff:*)` prefix rule, a write the old
    policy allowed.
  - After: every read-only `-C` form runs. commit, checkout, reset, tag, stash, config, `-C /etc`, a compound with a
    commit, and every `--output` / `--ext-diff` / `-c` form are denied.
  - An Edit with `old_string ""` creates a new file, the route VALIDATOR names.
- The new tests fail to load against the base harness (`AttributeError: TASK_BLIND`).
- `test_g635_the_clients_own_matcher_...` checks the client's matcher on 20 commands in one session.

## Rows [measured]
- Both arms: `e2e1.py run --engine kat --suite e2e2 --thinking off --task-timeout 375 --tasks <16>`, the stage 7
  server binary (sha256 02a43bbb...), under the lock (tools/arm.sh).
- arm A: `run,short,terse`. arm B: `+validator,selfcheck,lessons`. The permission fix is in both.
- Read-out: tools/compare.py -> compare.json.

| | stage 7 r1 | stage 7 r2 | arm A | arm B |
|---|---|---|---|---|
| failing 13 solved | 1 | 1 | 4 | 6 |
| guards solved | 3 | 3 | 3 | 3 |
| wall s (16 tasks) | 2,992 | 3,083 | 2,266 | 2,765 |
| turns | 286 | 286 | 190 | 171 |
| output tokens | 60,658 | 63,125 | 42,203 | 56,831 |
| refused: permission / validator # / validator brace | 21 / 23 / 1 | 178 / 20 / 1 | 11 / 22 / 1 | 4 / 24 / 7 |

Per task: compare.json and the table that compare.py prints.

The prediction (prediction.md) against the measurement:
- **Arm A missed.** It solved 4 of 13 against the predicted 0-2. config passes and uses `git -C` freely (the fix at
  work). ringbuffer, movefn and undo pass with no git call, so their gain is the run-to-run spread of a different
  task order and environment, not the fix. A single row of 16 does not separate the two.
- **Arm B against arm A:** +2 net, inside the predicted +2 to +4. Gained: table, winner, weekdays. Lost: undo
  (timeout) and wordfreq (timeout).
  - wordfreq's loss is a decode degeneration: turns 2-3 repeat one tool call as text until max_tokens 4,096, about
    150 s per turn.
  - With one row per arm and this spread, +2 is not yet a decided gain (G473: 3+ rows per side).
- **The validator sentence changed nothing it targets.** The "#" rejections went 22 -> 24 and the brace rejections
  1 -> 7. The model moved its checks into heredoc files, which the brace rule also rejects, and never used the Edit
  route.
- **Guards:** 3 of 3 in both arms. defaults cost 269 s / 21 turns against 114 / 9, the closest call to a timeout. That
  is the harm risk prediction.md named.
- **Host:** not fully quiet. Other agents' Codex processes ran, with load 6-8 at the stamps against stage 7's 4.6-4.9
  (queue.log). Walls are therefore comparable only roughly. The 375 s timeouts are exposed to this.
