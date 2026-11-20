# G532: the repeat-turn breaker's action, three arms on native KAT (2026-11-19)

The server gains `--repeat-turn off|count|end|nudge` (default `count` in this row; `end` since G645, below) and
`--repeat-turn-after N` (nudge only, default 2): native/server_main.cpp, native/anthropic_map.h (`repeat_run`), tests in tests/test_server_messages.py (`g532`).
One row per arm in ABC order, each the stage 7 command (`e2e1.py run --engine kat --suite e2e2 --variant
run,short,terse --task-timeout 375`, thinking off) restricted to the five loop tasks and two guards, the arm passed as
`E2E1_SERVER_ARGS` (the harness's existing knob, now applied to KAT too; recorded in server_cmd and in the startup
line's `repeat_turn`). Driver `tools/arms.sh` (stage 7's metrics poller by path), read-out `tools/analyse.py` ->
`analysis.json`. Prediction written before the run: `prediction.md`.

Host: git f8cc64f7 + this change, server sha256 a5b649aa..., lock taken 16:27-17:38 (71 min of GPU), load 2.1-5.0 at
the stamps (the engine's CPU experts), 23-25 GiB RAM available, no builds (two `codex` processes of another session
at the first stamp). Peak VRAM 3,588 MiB in all arms, as stage 7. No infrastructure failure, rc 0 for all three.

## What repeats (stage 7 transcripts, /var/tmp/carthage-e2e/stage7) [measured]
An assistant turn made only of tool calls, no text: 3 identical parallel Bash calls (ringbuffer), 2 identical calls
(weekdays, undo) or the same two greps (movefn), and every result identical (movefn's two results arrive in either
order). The commands are verification runs whose output is already right (ringbuffer `2 4 3 / [2, 3, 4]`; weekdays
and undo end in the ValueError the task asks for): the timed-out trees pass the hidden tests (ringbuffer, weekdays,
undo 2 of 2 rows, movefn 1 of 2, template 0 of 2; copies scored with e2e1.check_hidden).

## Per task and arm [measured]
repeats / ends / nudges attributed per request from the client transcripts; the arm totals equal the server's own
counters (count 40 repeats; end 2 repeats, 2 ended; nudge 57 repeats, 57 nudged). A nudge is counted in the nudge
arm only.

| task | count | end | nudge | stage 7 r1 / r2 |
|---|---|---|---|---|
| slugify | pass 30 s, 5 t | pass 85 s, 10 t | pass 85 s, 10 t | pass / pass |
| ringbuffer | timeout, 30 t, 23 repeats | **pass 82 s, 8 t, 1 ended** | pass 65 s, 7 t, no event | T / T |
| movefn | pass 76 s, 8 t | wrong 54 s, 6 t, no event | timeout, 48 t, 40 repeats, 40 nudges | T / P |
| undo | timeout, 36 t, 0 repeats | pass 143 s, 13 t, no event | pass 120 s, 12 t, no event | T / T |
| getpath | pass 59 s, 5 t | pass 58 s, 5 t | pass 60 s, 5 t | P / P |
| weekdays | timeout, 22 t, 17 repeats | **pass 59 s, 5 t, 1 ended** | timeout, 22 t, 17 repeats, 17 nudges | T / T |
| template | timeout, 30 t | timeout, 30 t | timeout, 30 t | T / T |
| **solved / wall** | 3 / 1,666 s | 5 / 856 s | 4 / 1,454 s | |

Predicted [estimate] against measured:
- count: 2-3 solved and ~2,000 s; measured 3 and 1,666 s. movefn passed by client noise (as r2), so there were 4
  timeouts rather than the 5 assumed; that difference explains the wall time.
- end: 5-6 solved, flipping ringbuffer, weekdays and undo, in ~800-1,000 s; measured 5 and 856 s.
  - The breaker caused two flips: ringbuffer and weekdays were each ended once, on a tree that passes.
  - undo passed with no breaker event: its run diverged early by client noise, and the count arm's undo timed out
    with 0 identical repeats (a loop that is not identical).
  - movefn's wrong answer came with no breaker event either.
- nudge: 2-3 loop flips and 4-6 solved; measured 0 flips caused by the nudge and 4 solved. This was wrong.
  - movefn received 40 reminders and weekdays 17. After each one KAT answered the same tokens again: greedy decoding
    on this model does not react to the reminder.
  - ringbuffer and undo passed without any nudge (noise).
- Guards: 2 of 2 kept in every arm. No end or nudge fired on a task that was not looping. slugify's 10 turns under end
  and under nudge come from the same client-noise divergence; neither arm acted there.

## Reuse under nudge [measured], and a prediction miss
The prediction was that only the tail changes, so the restored share stays within a few points of count. The fake
engine test (Qwen2.5 template) passes that claim. On KAT the measurement does not hold it:
- Restored share over the arm: 87.3% under nudge against 89.4% under count. On weekdays it is 78.8% against 88.1%.
- On weekdays the first nudged request reuses 1,024 of 4,380 tokens, where count reuses 3,072. The later nudged
  requests match count, or reuse one block less.

The cause is in KAT's chat template (chat_template.jinja). It computes `last_query_index`, the last user message that
is not a tool response, and renders every assistant turn after it with a think block. An appended user message moves
that index, so the first nudged request re-renders the whole history after the task prompt. The claim "changes only
the tail" therefore holds for Qwen2.5-style templates only, not for KAT.

## Verdict
Make `end` the default on the evidence of this row:
- Both repeats it acted on became passes, on trees that the hidden tests accept.
- It changed nothing elsewhere: 0 events on 5 non-looping task runs.
- It halved the wall time (856 s against 1,666 s).

Nudge cost reuse and broke no loop in 57 tries.

Limits:
- One row per arm.
- Client noise flips 2 to 3 of the 7 tasks per row on its own (undo, movefn, ringbuffer under nudge).
- The gain the breaker itself caused is +2 of these 7 tasks: ringbuffer and weekdays, both stage 7 timeouts in r1
  and r2.

## After the row: the default and the review (G645)
- `end` is the server's default (`--repeat-turn count` restores the detection alone).
- The contract of `off` (the coordinator's decision, after Codex round 5): response bodies and token streams are
  identical to the base, no repeat counter increments, and the metric families (`carthage_repeat_turn_total`,
  `carthage_repeat_turn_ended_total`, `carthage_repeat_nudge_total`) are always present at 0, a stable scrape
  schema. `GET /metrics` itself is not the base's: the help text of `carthage_repeat_turn_total` changed and the
  two other families are new. `test_g532_off_serves_a_repeat_as_its_first_occurrence_and_every_repeat_metric_stays_0`.
- A truncated reply (Codex round 5, #1): the comparison uses exactly the blocks the client was sent, mapped with the
  choice's own finish mode (`finish_of`, the writer's). A reply cut by max_tokens inside a tool call is served as its
  raw text; given again after that same text it is a repeat, and it never equals the complete call. Today the finish
  mode changes only the stop reason, never the blocks, so the two new tests passed before the change too.
- A repeat is per conversation (Codex P0). The previous answer is one server-wide slot, and Claude Code interleaves
  side requests on one server, so a side request's first answer could equal the main conversation's last answer token
  for token and be ended. On /v1/messages an answer is now a repeat only when its ids equal the previous answer's and
  the request's own last assistant turn is that answer, as the next request maps it (tool_use ids not kept). The loops
  of this row are that case (each repeat follows its own identical turn), so the measured behaviour stands. Test:
  `test_g532_end_is_per_conversation_a_side_request_is_never_ended`, with its mutant `repeat_any_history`.
- What an ended answer keeps (the coordinator's spec, after Codex): the text it had before its tool calls stays; only
  the calls are dropped, and the notice is appended as the last text block. Streamed and not, the blocks are the same
  and the stream stays valid (contiguous indexes, each start closed by its stop, one message_delta with end_turn):
  `test_g532_end_keeps_the_prose_and_drops_only_the_calls_streamed`. The repeats of this row had no text.
- `--repeat-turn-after N` is for every mode but `off` (Codex on the merge): `end` ends the turn once N answers in a
  row are identical, the new one included. The default stays 2, what this row's `end` arm ran: the first repeat is
  ended. `test_g532_end_fires_at_the_configured_repeat`.
- The count is stateless (the coordinator's decision, after Codex): it is the run of identical assistant messages at
  the tail of the request's own history, and the stored previous answer only links the new tokens to the last of
  them. No counter is kept between requests, so two clients never share one:
  `test_g532_the_repeat_count_is_the_requests_own_history_never_shared`, with its mutant `repeat_global_count`.
- The link is stateless too (Codex round 4): the one server-wide previous answer still decided whether the new
  answer belonged to the request's last assistant message, so replies A:X, B:Y, A:X left A's repeat unlinked and
  served. On /v1/messages the answer, mapped as the next request maps it, is now compared with the request's own last
  assistant message: the decision is a function of the request and the generated tokens. The client holds the
  message, never the ids, so two token spellings of one message are one turn there (the other routes still compare
  ids with the server's previous answer, and only count). Every repeat of this row was token for token, so it is a
  repeat under this rule as well. Tests: `test_g532_end_survives_another_clients_answer_in_between` and
  `test_g532_end_compares_the_message_the_client_holds`, with their mutant `repeat_one_slot`.
- The read-out attributes a repeat within one task (Codex round 4: `prev` was shared by the tasks, so a task's first
  answer equal to the previous task's last one would have counted). Rerun on this row's records: `analysis.json` is
  byte-identical, no number here changes. `tests/test_breaker_analyse.py`.
- The notice's wording (Codex round 6): this row's `end` arm was served "The server ended this turn: the answer
  repeated the previous answer token for token." Since two spellings of one message are one turn on /v1/messages,
  the server now says "The server ended this turn: the answer repeated the conversation's previous answer." The
  read-out knows both and counts an end by the answer's last block, so an ended answer that kept its prose is
  counted too (it compared the whole answer with the notice). Rerun on this row's records: `analysis.json` is
  byte-identical, no number here changes (this row's ended answers had no text).
- The search loop's `run` refuses a variant that names a task before it creates anything, as the harness's own
  command line does (Codex round 6): `test_run_refuses_a_variant_that_names_a_task_before_any_session`.
- The read-out counts a nudge in the nudge arm only (Codex round 7): the count arm's transcripts showed what nudge
  would have done (`analysis.json`, count arm, `nudged`: ringbuffer 22 -> 0, weekdays 17 -> 0), while its server
  made none (`carthage_repeat_nudge_total` 0). No other number changes; the table above never showed them.
