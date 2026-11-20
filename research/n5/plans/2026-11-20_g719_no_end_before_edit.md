# Plan: the repeat-turn rule never ends a turn before an edit (G719), draft 2026-11-20 22:50

User priority P1 "premature termination prevention: measure and fix". Moves to research/n5/plans/ with the code.

## Problem [measured]
`--repeat-turn end` with `--repeat-turn-unedited remind` (the default since 40db3e8c) serves the N-th identical
answer of a conversation with no successful edit, reminds once, and ENDS the turn at N + 1 (native/server_main.cpp,
`ends`: `c.repeat + 1 >= repeat_after + wait`). A turn ended on an untouched tree cannot pass.
- t2_free3, template: ended at turn 10 with template.py never edited; 4 of 4 hidden tests fail.
- Earlier replay over 20 rows: 14 turns ended by the rule, 12 before any edit, all 12 failed.
- The reminder is one fixed text; under greedy decoding the model answered it with the same answer (3 of 9 in the
  batch T1, and here).

## Change (general: no task, tool-name or language knowledge beyond --edit-tools)
New value `--repeat-turn-unedited hold` (remind and end stay selectable; the default is decided by the T1):
1. While the history holds no successful edit, an identical answer is never replaced by an end of turn below a
   liveness bound L (see 3). It is served (spared, counted).
2. The reminder escalates with the run length r = am::assistant_tail_run (stateless, a function of the history):
   - r = N: today's text.
   - r = N + 1: adds "This is the same answer for the K-th time; it gives the same result. State in one sentence what
     you now know, then make the edit the task asks for."
   - r >= N + 2: adds the count only (the text keeps changing, so a greedy model never sees the same prompt twice).
   The reminder stays the request's last user text, so the prompt prefix up to it is unchanged (KV reuse as today).
3. Liveness bound L: an interactive client has no turn limit, so an unbounded identical loop must stop somewhere.
   L is not imposed: T0 replay measures, on recorded runs where repeats were served and not ended (count / nudge /
   off rows and spared turns), the longest identical run after which a run still recovered (changed its answer);
   L = that maximum + 1, stated as a correctness (liveness) bound, flag `--repeat-turn-unedited-limit L`.
   At L the turn ends with a text that says no file was changed (the model and the user both see it).
4. Interaction: G707's result note fires on the repeated results from k = 2 independently; the duplicate-call drop
   is unchanged; after a successful edit the rule is today's `end` at N.

## Predictions
- Numerics tier: byte_identical for every conversation in which the rule does not fire, and for `remind` / `end`.
  No kernel, dispatch or VRAM change; one extra reminder of about 40 tokens per held request [estimate].
- T0: on the recorded rows, `hold` removes all 12 pre-edit ends [calc: by construction] and changes no request
  of a run where no pre-edit repeat occurred [calc].
- T1 (template x2, weekdays, roman, flatten + guards slugify, rle, defaults): no turn ends on an untouched tree
  (0 against 1 of 3 here); template passes in at least 1 of 2 [estimate]; guards unchanged turn for turn where no
  repeat occurs [calc]. Wall: a run that never edits now runs to the task limit (up to +300 s for that task).
- Recovery: the share of held repeats followed by a different answer within 2 turns is reported; under 50% over
  the T1 cancels the escalation text (the hold itself stays if no guard fails).

## Tests first (tests/test_server_repeat_turn.py, tests/test_server_messages.py)
1. hold, no edit, run N: served, reminder level 1 on the next request. 2. run N + 1: served, level 2 text with
the count. 3. run N + 2: level 3. 4. run reaches L: ended, the text names "no file was changed". 5. an edit
succeeded: ends at N as today. 6. a failed edit (is_error) is not an edit. 7. remind and end: byte-identical to
today (golden). 8. prefix: request k's prompt minus its reminder is a byte prefix of request k + 1's.
9. history ending in an assistant prefill: no reminder. 10. the metrics: spared, reminded per level, ended_unedited.
11. `--repeat-turn-unedited-limit` without hold is refused (never a silently ignored flag).

## Order
Codex plan review -> T0 replay for L -> tests -> implement on top of the merged G706 + G707 -> tier1 -> Codex code
review until clean -> the T1 shared with G706 / G707.

## Revision 1 (23:15): T0 replay and the Codex plan review (16 findings, scratchpad/codex_g719_plan.txt)
T0 [measured], g719_t0/g719_t0.txt: 33 rows, 344 task runs, 31 identical-answer runs.
- Ended by the server before any edit: 18 turns, 0 of 18 tasks pass. Ended after an edit: 2, both pass.
- After the one reminder (13): the next answer differs in 9 (69%); 8 of the 9 later edited, 7 passed. The other 4
  were ended at once by the rule (no second reminder was ever tried).
- No identical run ever changed without a reminder (0); the longest unended run is 18 answers, 285 s, no recovery.
- Mean 24.6 s per repeated answer. 41 A-B-A alternations in 4 runs are outside this rule (G707's domain).
So: ending before an edit is a certain loss, one reminder recovers about two thirds, and the data holds no case
past a first reminder: the cap cannot be read from the records.

Accepted from the review:
- (1)(13) The guarantee is "held for at most H identical answers before an edit, then ended". Event table, N = 2:
  | identical answers in a row (this one included) | no edit yet | an edit succeeded |
  |---|---|---|
  | < N | served | served |
  | N .. H - 1 | served (spared); the next request carries the reminder | ended (today) |
  | >= H | ended, text: "...repeated the previous answer H times; no file was changed." | ended |
- (2) The reminder asks for no edit: level 1 is today's text; from the second reminder on, one stable text:
  "The same answer was sent again and gave the same result. Do something different now: a different command, a
  file change, or your final answer." (15: one escalation, no per-count variants; the count is not shown.)
- (4)(9) H is a stated liveness cap, not the replay maximum: flag `--repeat-turn-unedited-limit H`, default 5
  [three reminders after the first spare; worst case (H - N) x 24.6 s = 74 s of extra generation per held
  conversation, calc from the measured mean]. Register row (H3 class): H is to be measured by the T1 and later rows
  (recoveries per reminder ordinal); a reminder ordinal with 0 recoveries in 10 held runs lowers H to it.
- (10) Gates separated: the hold is kept if no turn ends on an untouched tree below H and no guard regresses; the
  second text is kept if at least one second-or-later reminder is followed by a successful edit.
- (11) Precedence, fixed and golden-tested: G706 note, G707 note (on results), then the repeat reminder as the
  request's last user text; the duplicate-call drop acts on the answer before the repeat count, as today.
- (12) The prefix test compares token sequences from the map binary, not text.
- (16, part) Tests added: A-B alternation does not count (documented, G707 owns it); a failed edit; H = N refused
  (H must exceed N); non-hold modes golden.
Recorded as limits, not changed here:
- (3) Non-identical loops are not bounded by this rule (G707 notes them; no stop by decision of the D2 replay).
- (5) Stateless: a client that truncates history resets the count; it then holds longer, never ends sooner.
- (6)(7) `am::edited` is the existing definition (any non-error edit-tool result in the history, whole
  conversation): unchanged here; scoping it to the current user request is a separate row.
- (8)(14) The text at H reaches the user; the model sees it only if the client resends it.

## Implementation record (2026-11-20, worktree agent, not committed)

Built on 04e274e8 (research/n35-kat-oracle), tests first.
- Server (`native/server_main.cpp`): `--repeat-turn-unedited hold|remind|end`, default hold;
  `--repeat-turn-unedited-limit H`, default 5, minimum 3, refused without hold under `--repeat-turn end` and refused
  when H <= N. Remind and end are unchanged (golden test, which also passes on the server before the change).
  `--tool-result-order` defaults to client (G700 a). Header comment, help table and startup record
  (`repeat_unedited` = "hold:5" | "remind" | "end") updated.
- Texts: the first reminder is the existing one; the later one is the Revision 1 sentence inside
  `<system-reminder>` tags, as the first is. The end text at H: "The server ended this turn: the same answer was
  given K times in a row and no file was changed." (K is the run counted, H in practice).
- Metrics, always written: `carthage_repeat_turn_reminded_later_total` (subset of reminded_total) and
  `carthage_repeat_turn_ended_unedited_total` (subset of ended_total, hold only).
- Numerics tier: byte_identical for the engine (no kernel, dispatch or device allocation changes; prompt text only).

Decisions the plan left open:
- `--repeat-turn-after N >= 5` with the default hold is refused by name until a larger limit is given.
- The seam driver (`build/anthropic_map`) keeps its own `tool_result_order` default (call); only the server flips.
- Plan test 9 (prefill) became "a history ending with an assistant message is a 400", since /v1/messages refuses it.
- The precedence golden test with the G706 and G707 notes was not written: neither note exists on this branch.

Fail first [measured]: 19 tests failed on the binary before the change. After it [measured]:
`measuring_lock.py run -- python3 -m pytest -q tests/test_server_messages.py tests/test_server_reply_repeat.py
tests/test_messages_loop.py tests/test_server_repeat_turn.py tests/test_server_recurrent_reuse.py`: 390 passed,
1 skipped, 5 errors. The 5 errors are the tests of test_server_repeat_turn.py that need a stamped
build/libcarthage_dense.so, absent in a worktree. `make lint-py`: clean.

Not measured here: the effect on tasks. H = 5 stays a register row (H3 class) until the T1 row measures the
recoveries per reminder ordinal.

## Code review (Codex, 2026-11-21)
- Round 1, two findings, both fixed with tests (test_g719_flags_refused_by_name):
  - P1: a cap H whose history of 2 H - 1 messages exceeds the 256-message bound could never be reached: refused at start.
  - P2: an explicit `hold` outside `--repeat-turn end` was ignored: refused at start. The same hole for an explicit
    `remind` or `end` is older and is register row G729.
- Round 2, on the tree merged with G706 and G707: clean.
- Added with the merge: test_g707_the_notes_and_the_g719_reminders_in_their_fixed_order (notes on their results, the
  reminder as the last user text, the end at the fifth identical answer). 561 server tests pass on the combined tree.
- T1: research/n5/results/n37/t1_recovery (prediction written before the run). Open rows: G725 (the cap), G729.
