# G695 (b): the `end` rule ends a turn only after an edit; before any edit it reminds once (2026-11-20)

Register: FIXES G695 (with G684 R2, G687). Evidence: research/n5/results/n37/g695_t0/end_before_edit.txt.

## Evidence [measured]
Over 20 recorded E2E-2 rows `--repeat-turn end` ended 14 turns. 2 came after a successful Edit: both tasks pass.
12 came before any edit: all 12 tasks fail (roman 3, flatten 4, template 2, winner 1, weekdays 2), the tree
untouched. Ending there cannot pass; it only shortens the failure.

## Change (server, /v1/messages, mode `end` only; no kernel, dispatch or VRAM change)
Today: an answer equal to the request's last assistant message ends the turn once the run of identical answers,
the new one included, reaches `--repeat-turn-after` N (default 2).

New, stateless as today (a function of the request and the generated tokens):
- `edited` = the request's history holds a tool_use whose name is in `--edit-tools` (default
  `Edit,Write,MultiEdit,NotebookEdit`) and whose tool_result is not an error.
- If `edited`: unchanged (ends at N).
- If not: the turn ends at N + 1. The N-th identical answer is served as it is (as `count` serves it), with one
  stderr line and `carthage_repeat_turn_spared_total`. The next request, whose history then ends with N identical
  assistant messages and no edit, gets one user text after the last tool result:
  `<system-reminder>The last answers were identical and no file has been changed. Do not send that answer again:
  change a file with an editing tool, or run a different command.</system-reminder>`
  (`carthage_repeat_turn_reminded_total`). If the answer to that request repeats again, the turn ends as today.
- `--repeat-turn-unedited end` restores today's behaviour (the A/B arm); default `remind`.
- The reminder is placed as the existing `nudge` places its own (after the last tool result, before the generation
  prefix), so the prefix reuse of everything before it holds.

A file written through Bash is not seen as an edit: such a conversation gets one more answer and the reminder
before the end, never an earlier end. Unknown clients (no tool in the set): the same.

## Prediction [calc unless marked]
- Numerics tier: byte_identical for every request where the rule does not act (no repeat, or an edit before it).
- T0: of the 14 recorded ends, 2 unchanged, 12 become one served repeat plus a reminder.
- Cost where it acts: one more model answer and one more client round. weekdays: +1,876 tokens, about +65 to 80 s
  (its repeat is stopped by G640); roman, flatten: under 200 tokens, about +10 s each.
- Outcome after the reminder: unknown; `nudge` alone solved 4 of 7 loop tasks against 5 for `end` (G645), a
  different rule. Estimate: 1 to 3 of the 5 target tasks pass [estimate]. No guard changes (the rule fired on no
  passing task before an edit).

## Tests first
tests/test_server_repeat_turn.py (fake engine): (1) unedited history, second identical answer: served whole,
stop_reason tool_use, spared metric 1, ended 0; (2) the following request carries the reminder exactly once, at the
tail (prompt tokens equal the request without it plus the reminder's); (3) third identical answer ends, notice
text, calls dropped; (4) edited history (Edit with a non-error result): ends at the second, as today; (5) an Edit
whose result is an error is not an edit; (6) `--repeat-turn-unedited end`: today's behaviour; (7) `--edit-tools`
parsing and the startup line; (8) streamed equals non-streamed blocks; (9) mode `count`, `nudge`, `off` unchanged.
Mutant via CARTHAGE_TEST_FAULT: `edited_always` (4 and 1 must then disagree).

## Validation
Tier 1 (tools/tier1.py), Codex until clean, then T1 written first with a same-order reference (G694):
`free` condition: weekdays, template + 3 guards; standard combined condition: roman, flatten, winner. Reference rows
on the previous server in the same order, run once in the same queue. Cancel: a guard fails, or no target's
reminder is followed by a different answer.

## Not in this change
(a) identical calls inside one reply (8 of 58 in passing runs: needs its own plan). Regenerating inside the same
request instead of serving the repeat (saves a round, needs buffering the stream): later, if the reminder works.

## Codex plan review, round 1 (plan text only, 10 findings; scratchpad codex_g695_plan.txt)
| # | Finding | Decision |
|---|---|---|
| 1 | `edited` from client history is not proof | Accepted in part: the tool_result must match the call's tool_use_id; the history is the client's own (the same trust as every other field); no executor field exists in the API. A history without the evidence is unedited. |
| 2 | Tool names are not proof of editing | By design, stated above: an unseen edit costs one more answer and a reminder, never an earlier end. |
| 3 | Behaviour for N other than 2 | Accepted: defined for every accepted N (at least 2): edited ends at N, unedited at N + 1, reminder when the history's tail run is at least N. Tested at N = 2 and 3. |
| 4 | "Next request", "exactly once" undefined | Accepted: the reminder is never stored (the client's history does not hold it); it is recomputed per request from the tail run and `edited`, so a resent request gets the same prompt. An edit inside the run makes `edited` true. |
| 5 | Placement when there is no tool result | Accepted: one user message appended at the tail, as `nudge` does; no reminder when the last message is an assistant message. Tests: text-only repeats, trailing user text. |
| 6 | Streamed bytes cannot be taken back | Existing contract, unchanged: text streams, calls are held to the finish and dropped at an end. |
| 7 | Token arithmetic does not prove reuse | Accepted: the test asserts the reused-token metric equals the unreminded prompt's length, with the `nudge_at_start`-style mutant placing it first. |
| 8 | Equality comparator unspecified | Existing contract (G532, tested): the mapped message, tool_use ids excluded. |
| 9 | The A/B flag can reach production | The startup line and each row's `server_cmd` record it. |
| 10 | Model efficacy is not a correctness gate | Accepted: tier 1 conformance gates the build; T1 measures the effect and decides the default. |

## Implementation record (2026-11-20)

Built as designed: `am::edited` (native/anthropic_map.h), `--repeat-turn-unedited remind|end` and `--edit-tools`
(native/server_main.cpp), two counters, two stderr lines, two startup-line fields. The existing G532 tests keep
testing G532's rule through the helper's explicit `--repeat-turn-unedited end`; G695's tests use `remind` and one
runs a server with no flag. Tier 1 (research/n5/tier1/g695-end-after-edit.json): pass (build, lint, tests) [measured].
The timed A/B is waived: no kernel, dispatch, memory or scheduling change; byte_identical where the rule does not act.

Codex on the code:

| Round | Finding | Decision |
|---|---|---|
| 1 | Two calls sharing one id (a Read and an Edit) and one result count as an edit | Fixed: an id carried by more than one call of the message proves nothing; test added |
| 1 | A control byte in `--edit-tools` breaks the startup line's JSON | Fixed: the field is JSON-escaped |
| 2 | Two results for one Edit, one an error, count as an edit | Fixed: exactly one result, and no error; test added |
| 2 | The startup line's two fields are untested | Fixed: the real-engine startup test reads them, default and overridden |
