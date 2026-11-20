# Plan: result-aware stagnation note (G707), 2026-11-20

One plan: the draft of 18:00 with the Codex plan review (14 findings) and the D2 replay folded in. Evidence:
`research/n5/results/n37/stagnation_t0` (17 E2E-2 rows, 223 task runs, 3,380 calls [measured]). User priority P0
(2026-11-20). Code: `native/stagnation.h` (the detector), hooks in `native/anthropic_map.h` (`result_calls`,
`map_request`'s `notes`), `native/server_main.cpp` (flags, counter, startup line), `native/anthropic_map_main.cpp`
(the seam). Tests: `tests/test_server_stagnation.py`.

## Problem
A run repeats a call whose result cannot tell it anything new (undo: 12 test-only turns re-sending identical failing
scripts; weekdays: a scratch test re-sent). The whole-answer rule (G695) covers 20 of 74 failing runs [measured]. No
threshold separates failing from passing runs, so the mechanism informs and never stops.

## What the server can know
It sees the conversation, never the workspace. It cannot prove "nothing changed"; it can prove "nothing new was
tried": the same call returned the same result, and between the two the model edited no file and ran no command it
had not already run. The rule and the note's wording say exactly that.

## Rule D2 (stateless: recomputed from the request's history on every request, like G695)
The calls are the `tool_use` blocks of the assistant messages, in message then block order.
- **Key** of a call: the tool name and the input serialised by the server's JSON writer (`tmpl::json_dump`) with keys
  sorted at every depth, no whitespace. A body the parser refuses never reaches the rule.
- **Result** of a call: by `result_order`'s id rule, all or nothing per user message (`am::result_calls`, one
  implementation for both): the calls are those of the nearest earlier assistant message with only system messages
  between; every `tool_result` carries a string id, no two the same, the calls' ids are pairwise distinct and every
  result's id is one of them. A message that fails the rule pairs nothing: its calls have no result.
- **Payload** of a result: `is_error` (absent = false) and the complete `content` as the client sent it, compared
  byte for byte through the same writer in the client's key order, before any note. The `cache_control` key of a
  content block is left out: Claude Code moves its cache markers between requests, and the note of a result must not
  depend on the request that carries it. No truncation, no hash, no normalisation.
- **Stagnant**: call j is stagnant if an earlier call i has the same key and an equal payload (both paired), and
  between i and j there is
  (a) no successful call of an `--edit-tools` tool, and
  (b) no call of a tool outside `--readonly-tools` (default `Read,Glob,Grep`: a declaration per tool, not a command
      list) whose key first appears after i.
- **n** = the number of such earlier calls i, plus 1 (n = 2 at the first repeat).

Equivalent form the code uses: a *barrier* is a call that is (a) or the first appearance of a key of a tool outside
both lists; i counts when no barrier lies strictly between i and j, that is when i is at or after the last barrier
before j.

### Transition table (one test per line)
| Event between two equal (key, payload) occurrences | Effect |
|---|---|
| nothing | stagnant |
| a call of a readonly tool (Read, Glob, Grep), new key or old | none: stagnant |
| a command already run before the first occurrence, same or different result | none: stagnant |
| the same call with a different result | none: a result that differs moves no state; the equal pair is still stagnant |
| a new command (key never seen, tool outside both lists) | reset, whatever its result (see open point 1) |
| a successful edit, new key | reset |
| a successful edit that changes nothing (no-op edit) | reset: the server cannot see the file |
| a successful edit with a key already seen (repeated edit) | reset |
| a failed edit (`is_error`), new key or old | none: stagnant (nothing was edited, no command was run) |
| an edit-tool call with no paired result | reset (unknown outcome: fewer notes, never more) |
| a new command with no paired result | reset |
A, B, C, A, B, C, A, B, C (three commands): the second C is the first stagnant call (n = 2; the second A and B have a
first appearance between them and their first occurrence); in the third round A and B have n = 2 and C n = 3.

Decisions taken while writing the code, to be confirmed by the Codex code review:
1. (b) does not apply to `--edit-tools` tools: an edit is governed by (a) alone, so a failed edit of a new key does
   not reset (plan test 3, the transition table). A tool in both lists is an edit tool.
2. An edit-tool call whose result is not paired resets (conservative).
3. `cache_control` inside a result's content blocks is not compared (prefix stability, above).

## What the model sees
Every stagnant result carries its note as the last text of that result in the rendered prompt, on every request that
renders it: the note is a pure function of the history up to that result, so the prompt of request k stays a byte
prefix of the prompt of request k + 1 and the KV reuse is unchanged.
- n = 2: `[Same call and same result as before; no file was edited and no new command was run between them.]`
- n = 3: that plus ` Do something different: edit, run another check, or say what blocks you.`
- n >= 4: that plus ` This is repeat N.` with N = n - 1.
The levels (factual at 2, directive at 3, count from 4) come from the D2 replay below: k = 2 touches 6 passing runs,
k = 3 none.

Rendering: exactly as a final text block of that result would be mapped (G416's rule): the result's text, a newline,
the note; `Error: ` still leads a failed result. A string result (empty included) and a list with at least one text
block get the note. A result with no text block (image only, an empty list, no `content`) is compared and gets no
note. The client's history is never modified; notes are added in a last step and never read back.

Order of annotations in one prompt, fixed: the G706 note (its own text, when it lands), the G707 note (inside the
tool result), the G695 / G532 reminder (a user message after the last tool result). A truncated call (G706) has no
result and is never stagnant; a copy dropped by `--dup-calls` never reaches the history.

Generation only: `count_tokens` counts the client's conversation as sent, as it does for the G695 reminder.

## Surface
- `--stagnation-note off|on`, default off until its T1. `--readonly-tools A,B,..`, default `Read,Glob,Grep`.
- `carthage_stagnation_notes_total{level="1|2|3"}`: per generation request, the notes on its LAST user message (a
  system message may follow it), never those of earlier messages re-rendered with the history; level =
  min(n, 4) - 1. Always written, 0 when off. The server keeps nothing between requests, so the same request sent
  again (a client's retry) is counted again, exactly as `carthage_repeat_turn_reminded_total` (G695) and
  `carthage_tool_results_reordered_total` (G629) do (code review round 2, finding 2).
- Startup JSON: `stagnation_note`, `readonly_tools`. One stderr line per request with a note on its last user message.
- The seam (`build/anthropic_map`, op render): `"stagnation_note": "on"|"off"`, optional `"edit_tools"`,
  `"readonly_tools"`; the result gains `"stagnant": [[message index, block index, n], ...]` (indices as the client
  sent them) and `"compared"`, the payload bytes the detector handed to a byte comparison. An option of the wrong
  kind is an error of that case alone (type `invalid_case`).

## Model [calc]
No kernel, dispatch or VRAM change (`research/n5/dispatch.json` untouched). Numerics tier: byte_identical for every
prompt with no note, and for every prompt under `off`. Prompt cost per note: about 25 tokens at n = 2, 40 at n = 3,
46 from n = 4 [estimate; not measured: the first T1 row's prompt-token delta gives it]. CPU per request: one walk over the
history, one serialisation, one hash and at most one byte comparison per call and result (a table of counts per
(key, payload) since the last barrier, indexed by hash); under `off` the detector is not called.

## Evidence: D2 measured (replay worker, 17 rows, per-row pairing [measured])
| | D1 (writer list) | D2 (no new command, no edit) |
|---|---|---|
| Stagnant calls, failing / passing runs | 216 / 60 | 172 / 20 |
| Runs with one | 31 / 28 | 24 / 7 |
| k=2 | 31 / 27 | 23 / 6 |
| k=3 | 13 / 4 | 10 / 0 |
| k=8 | 2 / 0 | 2 / 0 |
undo 3 of 3 runs, weekdays 4 of 4, winner 4 of 4, roman 6 of 6 kept. D2 loses logstats (5 runs; not a loop task) and
one each of flatten, getpath, template. Notes on 93 of 2,018 requests (4.6%) from k = 2, 8 in passing runs; 54 (2.7%)
from k = 3, 0 in passing runs. 56 of 192 verdicts rest on a 300-character snippet.
Decision: D2. Factual note at k = 2, directive at k = 3, count from k = 4. No stop (k = 3 separates on 10 runs only,
from rows where `end` cut loops short).

## T0: why the 192 cannot be reproduced by the server's detector, and what replaces it
The row records hold no requests: per result only `is_error` and the first 300 characters of `content`, no
`tool_use_id`, no block order as sent. The detector needs complete payloads and ids, so it cannot be run on them, and
a request rebuilt from a record would differ from the real one in exactly the places the rule reads:
- 56 of the 192 verdicts rest on a snippet: with full payloads some of them are not equal (the count can only fall);
- the replay pairs by co-occurrence and position, the server by id;
- the replay's key drops Bash's `description`; the server's key is the whole input (a repeat with a reworded
  description is not stagnant for the server). To be measured, see open point 2.
So 192 on 17 rows is the replay's number, an upper calibration bound for the server, not an equality gate.
What replaces it:
1. Correctness gate (decides the merge): `tests/test_server_stagnation.py`, the hand-labelled oracle sequences with
   zero tolerated mismatches, the transition table, the pairing cases, and the off-mode byte identity.
2. Calibration (decides nothing alone): the first T1 rows run with full request capture, which the server does not have
   today (only `tools/cc_trace.py`, through strace): a capture of the request bodies is a register row to add first
   (the seam's render op over each captured body then gives the note list offline); predicted share of requests with a
   new note 4.6% at n = 2 and 2.7% at n >= 3 [calc from the replay]; the server's share is expected at or below it.
   A share above the replay's, or below it by more than 15% after the snippet and description effects are counted
   separately, is a model bug to explain before the read-out.
3. Until a row with full requests exists, the T0 claim in the register stays "replay only".

## Tests first (tests/test_server_stagnation.py)
Seam: the 11 plan cases (repeat; successful edit between; failed edit between; r1, r2, r2; levels 2 and 3 with the
count; results equal in the first 300 bytes; key order; unmatched ids; prefix stability; off = today's output; two
stagnant results of one message in call order), the transition table, the pairing cases (duplicate call ids,
duplicate results, reused ids across messages, results in non-call order), the result forms (string, text blocks,
mixed with an image, image only, empty), the golden prompt, A B C x 3, and the oracle table.
Server (fake engine): the prompt the engine receives equals the client's request with the note written in as a final
text block; the counter counts new notes only; G695's reminder after the note; flag values refused by name; --help.

## Gates
- Correctness (merge): the tests above, tier1 (build, lint, affected tests, sanitizer smoke), Codex until clean.
- Default (T1, twice: weekdays, undo, winner + slugify, rle, grep, defaults, flatten): undo or winner gains a pass
  in at least 1 of 2 [estimate]; same-answer rate after a note below 24% at n = 2 (the recorded reminder: 3 of 9
  repeated). Recovery rate (G708): strict recovery above the recorded 69% on the target tasks.
- Cancel: a guard fails 2 of 2; the same-answer rate after a note is 24% or more at n = 2 and 38% or more at n = 3;
  no target gains a pass in two runs.

## Limits (recorded, not fixed)
- A client that drops or summarises history hides earlier occurrences: the rule then fires less, never more, unless
  exactly an edit or a first appearance between two kept occurrences is dropped (compaction removes a prefix, so not
  expected). After a compaction the notes of the kept results can change once, as the prompt does anyway.
- The flag is fixed per server process; a conversation moved between servers with different flags loses prefix
  reuse once. No cache-identity change.
- A file written through a readonly-declared tool or by a repeated old command (`make`, a formatter) is not seen: the
  note's wording claims only what the server knows.

## Open points (decided by measurement, not parked)
1. A new command the client refused (never ran) resets today. Whether an `is_error` result of a new key should not
   reset is decided by the first row with full requests (count of notes lost to refused commands).
2. Bash's `description` in the key: count, on the same captured requests, the repeats that differ only by it.

## Order
Codex plan review (done) -> tests -> implement -> tier1 -> Codex code review until clean -> T1 twice with request
capture -> calibration read-out -> register read-out.

## Code review round 2 (Codex, 2026-11-20; fixes written while a timed GPU row ran: NOT compiled, NOT run)
1. **P1, quadratic compares (`native/stagnation.h`): confirmed.** Each occurrence was compared with every earlier
   occurrence of its key: n identical calls with a p-byte result cost n (n - 1) / 2 x p bytes (127 x 250 KiB: about
   2 GiB [calc]). Fix: one walk. A table hash(key, payload) -> entries {key, payload, count since the last barrier};
   byte equality only on a hash match with the same key and size; a barrier empties the table and keeps its own
   call with count 1 (the old `s.at >= barrier`). Cost now (n - 1) x p [calc]; memory falls too (one copy per
   distinct payload since the barrier, not one per call). Numerics tier: byte_identical (same verdicts; the oracle
   table is the gate). Test: `test_g707_the_detector_compares_each_payload_once`, deterministic, no clock: the seam
   reports `compared` (payload bytes handed to a byte comparison); 32 / 64 / 128 occurrences of a 32 KiB result must
   cost (n - 1) x p exactly in ratio, differing results 0, a barrier before every repeat 0.
2. **P1, a resent request is counted twice (`native/server_main.cpp`): confirmed as behaviour, the contract was
   wrong, not the code.** A byte-identical resend cannot be told from a first send without state. The existing
   counters decide (one algorithm, one implementation): G695's `carthage_repeat_turn_reminded_total` and its log
   line are per request with nothing kept between requests ("a resent request gets the same prompt"), and G629's
   help text says "a history sent again is counted again". G707 does the same: no dedup state added. Changed: the
   Surface section above, the counter's help text, a code comment, and the server test's name and body (the same
   request twice counts twice). Consequence for read-outs: the counter is requests-with-a-note, an upper bound on
   distinct notes when a client retries (issue R2-1).
3. **P2, a trailing system message hides the note from the counter: confirmed.** The check was "the last array
   element". Fix: the last message with role user. Test: the server test sends a history ending with Claude Code's
   empty system message (G446) and expects the count and the log line.
4. **P2, a malformed seam option kills the batch (`native/anthropic_map_main.cpp`): confirmed, low stakes.** It is
   the test driver, and aborting on a malformed case is its convention elsewhere (`tool_result_order`, `mode`,
   an unknown op). Fixed for the G707 options as asked: `stagnation_note` not "on" / "off" (any kind) and
   `edit_tools` / `readonly_tools` not a list of strings return `{"error": {"type": "invalid_case"}}` for that case;
   the rest of the batch renders. Test: `test_g707_a_malformed_seam_option_is_the_error_of_its_case_alone`.

New issues for the register (to be given G numbers by the orchestrator; none is fixed here):
- R2-1. `carthage_stagnation_notes_total`, `carthage_repeat_turn_reminded_total` and
  `carthage_tool_results_reordered_total` count a retried request again; a read-out that wants distinct notes must
  dedupe offline on the captured requests (the request-capture row of the T0 section), or all three counters get one
  shared rule later. Size: small; no engine effect.
- R2-2. The seam aborts the whole batch on the other malformed case fields (`tool_result_order` of another kind or
  value, `template`, `mode`, an unknown op): either all return a per-case `invalid_case` or the convention is
  written in the driver's header. Size: small, test driver only.
- R2-3. A history ending with an assistant message (a prefill) after the noted result counted that note. Decided
  (coordinator, 2026-11-20): as G695's reminder, such a request counts none. Measured while testing: the server
  refuses a final assistant message with a 400 ("prefill is not served"), so the condition is a guard that today's
  server never reaches, like G695's; the test checks the 400 and the unchanged counter.
- R2-4. The detector's key walk still costs O(log n) key comparisons per call in `keys` (a large Write input is
  compared about log2(calls) times); linear-ish and far below the old payload cost, not measured. Measure with the
  seam on a captured long conversation before changing anything.
- R2-5. The round-2 fixes are uncompiled: build, the 30 tests (28 + 2 new, 3 changed) and tier1 must run before the next Codex round.

## Code review round 3 (Codex, 2026-11-20)
1. **Pairing quadratic in the number of calls: confirmed, narrower than stated.** The pairing is per assistant
   message, so the cost was quadratic in the calls of ONE message, not of the conversation (1,024 calls in 1,024
   messages were already linear). One message with c calls cost about c^2 / 2 id comparisons in `am::result_calls`
   (shared with `--tool-result-order`, so G629 had it before G707) plus c scans of `pairs` in the detector; a 32 MiB
   body can hold on the order of 10^5 minimal calls in one message [estimate]. Fix, once, in
   `native/anthropic_map.h`: a hash of the call ids (one lookup per call and per result); in `native/stagnation.h` a
   vector call position -> result block. Numerics tier: byte_identical (same pairs, same order). Test:
   `test_g707_the_pairing_looks_each_call_and_each_result_up_once`: the seam's `steps` is exactly 3 per call at
   256 / 512 / 1,024 calls per message, results in reverse order, no clock.

New issue for the register:
- R3-1. `result_calls` walks back over the system messages before each user message (`while (a > 0 && system)`), and
  the detector forward over them: a run of s system messages between many pairs is s steps per message. Bounded by
  the message count; not measured. Size: small.
