# Truncated tool-call recovery: a call the length limit cut is never served, and the model is told (2026-11-20)

Register: FIXES G673 (a), G640, G702 (related rows); this change has no row of its own yet (see "New issues", 0).
Evidence: the task brief's T0 (below); the harness record format in research/n5/results/claude_backend/e2e1/e2e1.py.
Revision 2 (same day): after the Codex plan review (9 findings accepted, 3 rejected, see "Review decisions").

Status: written, NOT built, NOT tested (a timed GPU row held the host: no build, no pytest, no make). The code and
the tests were written by reading only; `ruff check tests/test_server_messages.py` passes and nothing else has run.
Everything under "To run" is open.

## T0 [measured, from the orchestrator's brief; not re-derived in this worktree]
- 5 of 1,719 recorded turns end at the output-token limit (4,096) inside a tool call. All 5 are in failing tasks.
- Rows: wordfreq x2 and template x1 in stack/e2e2_armB; weekdays x2 in t2_free.
- Before the rule the server serves the unfinished call as text with stop_reason max_tokens. Claude Code answers
  with "Output token limit hit ...". Nothing tells the model that its call was not executed.
- The same shape arises when the G640 stop (`--reply-repeat stop`) ends a reply inside a call.
- Settled by records [measured, orchestrator]: Claude Code 2.1.322 continues after a max_tokens reply (it sends
  its "Output token limit hit" text), so a marked reply is followed by a request.

## Rule (`--truncated-call note`, the default)
A reply that the length limit ends inside a tool call (finish length: max_tokens, or the G640 stop) never serves
that call, as a call or as text. Calls are buffered until the reply ends, so a stream never carries a byte of it.
1. Cut alone (no complete call before it): the reply is the text before the call, then one mark, stop_reason
   max_tokens: `[carthage: the tool call was cut off after N bytes, before it was complete, and was not run; ref
   HHHHHHHH]` (N = the cut call's byte count, H = FNV-1a 32 of its bytes, 8 lower-case hex digits).
2. Complete calls, then a cut one: the complete calls are served and run (stop_reason tool_use, as G640 and the
   duplicate drop do today). The text block before them ends with the mark of that shape, so the cut is visible
   in history: `[carthage: one more tool call, after the calls of this reply, was cut off after N bytes, ...]`.
3. The next request, and every later one that still holds the marked reply, gets one note at the end of the user
   message that follows it, after all of its tool_result blocks. Shape 1: the call was not executed, send it
   again shorter, put long content in a file. Shape 2: only the unfinished last call did not run, the calls
   before it ran and their results are above, do not run them again, send the unfinished call again shorter.
4. Bound: once the request's history ends with `--truncated-call-notes` N (default 2) marked replies in a row, a
   reply that is cut again serves no call and no markup: the text before the cut, then one plain sentence that
   the call could not be completed, stop_reason end_turn. The raw call is never sent.
5. `--truncated-call raw` is the server before the rule (the unfinished call as text, no note). It is an explicit
   flag value for reference runs only; no path under note reaches it.

### The bound's transition table
State: k = `am::cut_run(body)`, the number of marked replies at the tail of the request's history, walking back
over assistant messages and stopping at the first one that is not marked. A marked reply is an assistant message
whose joined text ends with the exact mark and whose shape matches (mark 1: no tool_use in the message; mark 2: at
least one). N = `--truncated-call-notes`. k is a function of the request body only, so a request sent again gets
the same mode, and the same host and configuration give the same reply.

| row | state      | the reply                         | served                                    | stop_reason | next k |
|-----|------------|-----------------------------------|-------------------------------------------|-------------|--------|
| T1  | any k      | not cut                           | as generated (byte_identical to raw)      | unchanged   | 0      |
| T2  | k < N      | a call cut alone                  | text + mark 1                             | max_tokens  | k + 1  |
| T3  | k < N      | complete calls, then a cut one    | text + mark 2, the complete calls         | tool_use    | k + 1  |
| T4  | k >= N     | a call cut alone                  | text + the end sentence, no call          | end_turn    | 0      |
| T5  | k >= N     | complete calls, then a cut one    | text + the end sentence, no call          | end_turn    | 0      |
| T6  | no assistant message                          | k = 0                                     |             |        |
| T7  | user messages, tool results (any content)     | never change k                            |             |        |
| T8  | any k, `--repeat-turn end` at its threshold, the reply is cut | as T2 - T5 by k: the end rule does not apply | as T2 - T5 | as T2 - T5 |

What counts: T2 and T3 (a complete-before-cut reply counts, it does not reset). What resets: any reply that is not
marked: complete calls with no cut, a text reply, the end reply of T4 / T5, a reply served by raw. Under T5 the
complete calls of that reply are not run: the turn ends, and the sentence says no call of the reply ran.
Precedence, fixed (code review round 1, finding 2): truncated-call handling (this rule, G706) comes before the
repeat-turn end rule (G532 / G695). When the parser reports a cut under note / end, `ends()` is false: no call is
dropped, no end text is appended after the mark, and "repeat turn spared" is not logged. The repeat is still
counted (`carthage_repeat_turn_total`). A run of identical cut replies is ended by this rule's bound N, not by
the repeat threshold. Under raw the repeat rule applies as before this rule existed.
Detection is independent of serving (round 1, findings 1, 3, 4): whether a reply is a cut one never depends on
`--truncated-call` or on tool_choice; only the served form does. With tool_choice none, whole calls are the text
they were written as and a call cut after them is replaced by mark 1 (no call of the reply runs).
Tests: `test_truncated_a_cut_reply_is_never_rewritten_by_repeat_turn_end` (T8, both shapes, streamed and not),
`test_truncated_the_bound_transitions` has one case or more per row on the server (13 cases, each with and
without the mutant), `test_truncated_the_run_counts_marked_replies_at_the_tail_and_any_other_reply_ends_it` checks
the count in the mapping, `test_truncated_a_cut_call_is_never_a_block_and_never_text` the parser's side of T1-T5.

### Note position and prefix reuse
The note is the last text of the user message that follows the marked reply: joined to a closing text run with one
newline (the G416 join), or its own user message after the tool messages when that user message ends with tool
results. Role order stays legal for the template: assistant, tool results, user (the note), assistant. The place
is fixed in the history, so the prompt of a longer history starts with the prompt of the shorter one; a reminder
at the tail of the prompt would move every turn and break the reuse. The assistant message is mapped by the
unchanged `assistant_message` / `reply_message_json`, so the warm renders the bytes the next request renders.

### Why a mark in the assistant text
It is the only thing that survives the client round trip (the client returns the assistant's text blocks
unchanged). A user message or a tool result that holds `<tool_call>` or the mark is text. The byte count and
hash make two different cut calls two different messages for the G532 / G695 repeat check, and the same cut bytes
the same message; the ref also names the diagnosis file.

### Diagnosis
`--truncated-call-dir DIR` (absent: nothing is kept; no default path): each cut call is written whole to
`DIR/cut-<pid>-<seq>-<ref>.txt`, mode 0600, opened with O_EXCL. The directory is created (0700) or the server
refuses to start. One stderr line per cut reply names the file, the byte count and the ref, and holds none of
the generated text; it contains "tool call rejected" so the harness keeps it in `server_rejection_lines`.
A file that could not be written whole (a short write, a failed close) is unlinked: a file in DIR is always the
whole call its name refers to, and the stderr line says "NOT kept".
TEST ONLY: CARTHAGE_TEST_FAULT `truncated_dir_short_write` (the write stops after its first byte).

### Thinking blocks and partial openers
- A call cut inside an unclosed thinking block (the tag followed by the start of its line): handled. At the
  length limit under note / end it goes to the parser as a cut call; the reasoning before it stays the thinking
  block. Under raw it is served as reasoning, as before, and recorded as the same cut (the counter, the file,
  reason `unterminated`). When the model ended the turn itself it is reasoning and no cut.
- An unclosed thinking block that ends with the tag itself (plus whitespace), nothing of a call's line after it:
  refused explicitly, reasoning under every mode (round 1, finding 5: a quoted tag at the limit was marked).
- A partial opener at the limit inside an unclosed thinking block, and a tag the reasoning quotes in prose:
  refused explicitly, they stay reasoning under every mode (no mark, no count).
- A partial opener of 2 characters or more at the limit in the answer (`<tool_ca`, `<functi`): a cut call (mark,
  counted), also after complete calls. A lone `<` is text (code and comparisons end with it; `<tool_call>` is one
  token in Qwen2.5 / Qwen3).

### usage.output_tokens
The tokens the model generated, cut call included, the same in the streamed and the non-streamed reply (both
writers read the one counter; confirmed by reading, tested).

## Change (server, /v1/messages only; no kernel, dispatch, memory or scheduling change)
- native/anthropic_map.h: `enum class Cut { raw, note, end }`; `cut_ref`, `cut_mark(raw, after)`, `cut_marked`
  (0 / 1 / 2), `CUT_NOTE`, `CUT_NOTE_AFTER`, `CUT_END`, `cut_reply`, `cut_run`; `map_request(..., Cut)` writes
  the note; `Parser::finish` records where the unterminated call starts (the existing scan, no second parser),
  `cut_out`, `terminal_cut`, `call_end`, `cut()`, `cut_text()`; `ThinkSplit::finish(cut_call)`; `Reply` passes the mode.
- native/server_main.cpp: `--truncated-call note|raw`, `--truncated-call-notes N`, `--truncated-call-dir DIR`,
  `cut_mode(cfg, body)` (note, or end once k >= N), `keep_cut`, `carthage_truncated_calls_total` (counts under
  note, end and raw), the stderr line, the startup line's `"truncated_call"` (`note:N` or `raw`), HELP entries.
  TEST ONLY: CARTHAGE_TEST_FAULT `truncated_call_unbounded` (the bound is never applied).
- native/anthropic_map_main.cpp: optional `"truncated_call": "note" | "end" | "raw"` on render, parse and reply;
  render returns `cut_notes` and `cut_run`; parse and reply return `cut`.

Model-alongside-engine: no kernel-selection condition (dispatch.json unchanged), no device allocation (VRAM model
unchanged), no bytes moved or launches changed per token.

## Prediction [calc unless marked]
- Numerics tier: byte_identical for every reply that does not end inside a call at the length limit (1,714 of
  1,719 recorded turns). Token streams are never changed; only the blocks of a cut reply and the prompt of the
  requests that return one.
- Recorded turns touched: 5. The counter over those rows would read 5.
- Prompt size after a cut alone: the raw call (up to about 4,096 tokens) leaves the history; the mark and the
  note add about 100 tokens [estimate, not tokenised].
- Outcomes [estimate]: 0 to 2 of the affected tasks flip. Whether the model then writes a shorter call is the T1
  question.
- VRAM: none. Dispatch: none.

## Tests first (written, not run)
tests/test_server_messages.py, `test_truncated_*`:
1. `a_cut_call_is_never_a_block_and_never_text`: 18 parser cases x chunks whole / 1 / 7 x note and end.
2. `raw_serves_the_cut_call_as_its_text_and_still_records_it`.
3. `every_proper_prefix_of_a_valid_call_is_a_cut_call` (property): hermes, xml, xml without its opening tag;
   every proper prefix of 2 characters or more, alone (note and end, chunks whole / 1 / 7) and after a complete
   call; the full call equals raw.
4. `no_byte_of_a_call_opener_is_streamed_before_the_call_closes`: the whole reply path with a thinking block and
   non-ASCII text, split at every byte and in chunks of 1 and 7 bytes; cut at every byte from the opener's second
   on, with every split around the opener. No text delta holds `<`, every delta is valid UTF-8.
5. `a_call_cut_inside_an_unclosed_thinking_block`: handled and refused cases, hermes and xml.
6. `the_rendered_prompt_is_exactly_this`: the golden prompt for both shapes (Qwen2.5 template).
7. `the_note_is_rendered_once_at_the_end_of_the_user_message_that_follows_the_cut_reply`.
8. `only_this_servers_own_cut_reply_gets_a_note`; `the_run_counts_marked_replies_...`.
9. Server: `reply_is_served_without_the_cut_call` (3 shapes, streamed and not, output_tokens equal),
   `a_text_reply_at_the_limit_and_a_whole_reply_are_the_same_under_note_and_raw`,
   `the_whole_cut_call_is_kept_in_one_file_under_the_directory_flag`, `the_bound_transitions`,
   `the_next_request_holds_the_note_once_and_later_turns_reuse_it` (the reused length is derived from the two
   rendered prompts, no assumed generation-prompt size), `values_refused_by_name`.
10. Code review round 1: `tool_choice_none_never_serves_a_cut_call_as_text` (seam, hermes and xml),
   `tool_choice_none_gets_the_mark_and_the_bound` (server), `a_cut_reply_is_never_rewritten_by_repeat_turn_end`,
   `a_call_cut_inside_a_thinking_block_is_counted_and_kept_under_raw` (server, the thinking stand-in template),
   `a_file_that_cannot_be_written_whole_is_removed`; `opener_after_a_call` joins the raw cases; the thinking
   test holds the raw record and the three tag-at-the-end cases.
11. Code review round 2: the invariant below, asserted inside the tests' `seam()` on every parse case of the
   file; `every_prefix_of_a_call_is_a_cut_call_whatever_stands_before_it` (property: every prefix of a valid call
   after a rejected call, after a call and prose, and under tool_choice none after a call and prose and after two
   calls; hermes and xml; note in one piece and in chunks of 7, end, raw); the thinking test holds the two
   inline-quotation cases.
tests/test_server_reply_repeat.py: a G640 stop inside a call under note and raw (unchanged by revision 2).
tests/test_server_recurrent_reuse.py (GPU): the startup field, default and raw (unchanged).

## Review decisions (Codex plan review, 2026-11-20)
Accepted: findings 1-9 (never raw after the bound; complete-before-cut visible and counted; the transition
table; the whole cut output in a file; note position with a golden test; streaming quarantine tests;
output_tokens; thinking and partial openers; the prefix property test).
Rejected, with the reason:
- A separate test hook in place of CARTHAGE_TEST_FAULT: the server's mutants all use that convention and the
  tests strip every CARTHAGE_ variable from the environment; a second mechanism is a second copy.
- An authenticated (keyed) mark: the server is single-user on loopback. A forged or imitated mark costs one
  spurious note and one step of the bound, never an executed call. Listed as a known limit (issue 4).
- Recovery counters in the server: the recovery metric is computed offline from the row records and the stderr
  lines; the server only counts cut replies.

## Code review round 1 (Codex, 2026-11-20): six findings, all confirmed by reading, all fixed
1. tool_choice none + a cut call was raw text, unrecorded: the scan now classifies the cut before tool_choice.
2. `--repeat-turn end` rewrote a cut reply: precedence fixed above (T8).
3. raw: a cut inside a thinking block was not recorded: `am::Reply` records it (`cut()`, `cut_text()`,
   `rejected()` = `unterminated`); the served form is unchanged.
4. raw: a partial opener after complete calls was `text_after_call`, unrecorded: now `unterminated`, recorded;
   the served text is unchanged. The label of that reply in `carthage_tool_call_rejected_total` changes under raw.
5. A thinking block ending with the bare tag was a false cut: `open_call()` needs at least one byte of the line.
6. A short write left a partial file: unlinked.

## Code review round 2 (Codex, 2026-11-20): three findings, all confirmed by reading, all fixed
Findings 1 and 2 were the defect of round 1 again: cut detection lived inside the call-parsing loop, so each
early exit lost it (1: `rejected_` set by a closed, rejected call ended `while (rejected_.empty())` before the cut
call was seen; 2: `if (skipped) break` stopped at prose before the partial opener at the end). The two exits
were not patched. The classification is now one function.

**Invariant: for every length-finished reply, `cut()` equals `terminal_cut(bytes)`.** `Parser::terminal_cut(s)`
depends on the reply's bytes and the family only (not on tool_choice, the mode, or the validity of the calls
before). It walks the openers: one with a structural close (`call_end`, the same close the parser uses) is passed
over whole; the first one without a close is where the cut call starts, unless a later opener has a close (then
it was a tag quoted in prose, G415); with no unclosed opener, a reply ending with the first 2 or more characters
of an opener ends inside that opener. `Parser::finish` calls it once, first, on every finish. On a cut reply it
takes the cut call out of the buffer before the calls are parsed, so the loop parses what stands before the cut
as the whole reply it is and has no cut-specific branch left (it is the pre-G706 loop again); the one block
after the loop serves the result:
- before the cut, whole valid calls only: note serves them with mark 2, end serves CUT_END (as before);
- before the cut, anything else (nothing, a rejected call, text after a call, the calls of tool_choice none):
  that text, as it would be without the cut, then mark 1 (no call of the reply runs), or CUT_END;
- raw: the reply's bytes as text, the cut recorded the same.
`rejected()` is `unterminated` for every cut reply. Test: `seam()` in tests/test_server_messages.py asserts, for
every parse case of the file, `cut == terminal_cut` at `length` and `cut is None` otherwise; the driver computes
`terminal_cut` on the joined chunks with the same function, before any byte is fed. The property test above checks
the value against the constructed prefix, so an early exit added later fails the property.
Scope: the invariant is the Parser's (the answer). A call cut inside an unclosed thinking block is classified by
`ThinkSplit::open_call()` (the template's tags), not by `terminal_cut`.

3. `open_call()` took a tag inside a sentence for a call: the tag must now begin a line (only spaces and tabs
   between the line's start and it; the start of the block counts only when no reasoning went out before, since
   the whitespace before a held tag is held with it).

Behaviour that changed with the single function (not asked by a finding):
- tool_choice auto, `call, prose, cut call`: was one cut of everything from the first call on (the prose was
  released into it, the first call's text was in the diagnosis file and not served); now the call and the prose
  are text and the cut is the last call alone.
- tool_choice auto, `call, prose, partial opener` at the limit: was `text_after_call`, raw text, unrecorded; now
  a cut (text, mark 1).

## Code review round 3 (Codex, 2026-11-20): two findings on `terminal_cut`, both confirmed, fixed (a-e below)
1. P0, confirmed. `call_end` falls back to `s.find(CLOSE, body)` for the XML family ("closed but malformed").
   An XML call cut inside a parameter value that holds the text `</tool_call>` has no structural close
   (`xml_close_at`), the fallback takes the value's text as the close, `terminal_cut` returns npos: raw text, no
   mark, no file, no counter.
2. P1, confirmed. Any unclosed opener is a cut start: `The literal <tool_call> token opens a tool call.` at the
   limit is served as `The literal` plus a mark, and the next turn gets a note. Present since the first version of
   this change (round 1 code did the same); before the change it was raw text with reason `unterminated`.

First stopped here, as instructed (the fix needs a prefix-accepting structural walk and the parser had none);
then written against the compiler and the suites once builds were allowed. As built:
- a: `cj::prefix(text, from)` -> `cj::Prefix {whole | ended | invalid, end}` in native/json.h; the parser sets one
  flag at each site where the text ran out. `cj::parse` is unchanged: the same result or message on 11,119
  inputs (every prefix of 8 seeds and 40 random byte edits of each), old header against new [measured]; 8 new
  checks in native/test_json.cpp.
- b: `Parser::xml_walk(s, i, lim, whole, name, params)`, the one walk; `validate_xml` calls it whole,
  `call_prefix` calls it in prefix mode. The whole mode keeps the accept set: the XML tests and the 9,000-case
  chunking fuzz pass.
- c: `terminal_cut` and `call_prefix` as described. `call_end` (with the fallback) stays for the parser loop's
  label only.
- d, e: below and in the tests (`test_truncated_every_proper_prefix_of_a_valid_call_is_a_cut_call` with 5
  formats, `test_truncated_prose_that_holds_a_whole_opener_is_text`).

The reading that led to the stop:
- hermes: `cj::Parser` (native/json.h) is all or nothing. Its error offset equals the end of the input only in
  `peek()` and at a `\` that ends the text; a cut literal (`tru`), number (`-`, `1.`, `1e`), `\u12` and half a
  surrogate pair fail earlier with other messages, and a whole object followed by a cut close tag fails as
  "trailing data" with no end offset. So "the parse failed because the input ended" cannot be read off it.
- xml: `validate_xml` needs the closed inner text (it checks the trailing `</function>` first and bounds every
  parameter by `body_end`).

The smallest change (estimate: about 25 lines in native/json.h, about 50 in native/anthropic_map.h; it must be
compiled and run against the XML and JSON suites, so it was not written blind):
a. native/json.h: `cj::Parser` records why it failed: "the input ended" at every site where more bytes could make
   the text valid (`peek`, an escape or `\uXXXX` or the low surrogate running out, a proper prefix of
   true / false / null / NaN / Infinity / -Infinity, a number that ends after `-`, `.`, `e` or its sign), and the
   offset where a whole value ended. One new entry, e.g. `cj::prefix(text, from)` -> whole (end offset) | ended |
   invalid. `cj::parse` keeps its behaviour and messages.
b. native/anthropic_map.h: the structural part of `validate_xml` (the function tag, the name, each parameter tag,
   key and structural `</parameter>`) becomes one walk with two modes: whole (today's checks, same accept set) and
   prefix (every "ran out of input" is accepted, every wrong byte is not). `validate_xml` calls it whole.
c. `terminal_cut`: an opener is closed only by its structural close (`close_at` / `xml_close_at`, no fallback); the
   cut starts at the first unclosed opener whose bytes to the end of the reply are a call prefix: hermes:
   whitespace, then nothing, or `cj::prefix` of an object (ended), or a whole object, whitespace and a proper
   prefix of the close tag; xml: the walk of b in prefix mode. An unclosed opener that fails this is prose and is
   passed over. The "a later opener closes" reset goes (a whole call quoted inside a string of the cut call must
   not move the start). The parser loop keeps its fallback, for the label of a closed malformed call only.
d. The invariant's second half: "`terminal_cut(bytes) != npos` iff the reply ends inside a byte sequence that is a
   proper prefix of a call the parser accepts structurally (name and schema validity not required)".
e. Tests: the every-prefix property gains an XML call whose value is `a </tool_call> b </function> c
   </parameter> d` (the three texts never adjacent in the closing order, or `xml_close_at` closes the whole call
   early, as it does today) and a hermes call whose string holds `</tool_call>`: every proper prefix is a cut at the
   outer opener, the full call is a tool_use. Note-vs-raw equality of the served text for whole prose with a full
   opener mid-sentence and at a line start followed by prose, both families; an opener that ends the reply stays a
   cut.

**The invariant, second half:** `terminal_cut(bytes) != npos` iff the reply ends inside a byte sequence that is
a proper prefix of a call the parser accepts structurally (name and schema validity not required).

The rule's four consequences, accepted (coordinator, 2026-11-20) as stated limits. Each has the count that
would measure it, read from the row records later (none measured here):
- xml: inside a parameter value every byte is a valid prefix, so the rule constrains the header only. A call the
  model closed without `</parameter></function>` (`... value\n</tool_call>` at the limit, `malformed_call` text
  today) becomes a cut: its bytes are those of finding 1.
  Count: length-finished XML replies whose last call ends with `</tool_call>` and has no structural close,
  among all cut replies (kept files of `--truncated-call-dir` whose text ends with the close tag).
- hermes: a call that was already invalid JSON when the limit cut it (a raw newline in a string, a single quote)
  is not a prefix: raw text and no note, though the limit did cut it. Whole, it would be `malformed_json`.
  Count: length-finished hermes replies with rejection reason `unterminated` and no cut (`cut` false in the
  record), among all length-finished replies that hold an opener.
- hermes: "prefix of a JSON object" includes a whole object followed by a cut close tag (built so). A whole
  object followed by anything else is prose. Count: the same records as the line above, split by whether the
  object parses whole.
- The partial-opener rule (2 or more characters) is the same definition (a prefix of the opener): prose that
  ends with `<t` or `<to` at the limit is a cut. Count: cut replies whose kept text is shorter than the opener.

## Code review round 4 (Codex, 2026-11-20): four findings; 2, 3, 4 confirmed and fixed, 1 outside the invariant
Written under the edit-only rule, then built and run with no fix needed: 496 passed, 1 skipped on the three server test files [measured].
1. P1, outside the invariant, pinned. Inside an unclosed thinking block `ThinkSplit` reads a call only from its
   `<tool_call>` tag (N5 G521); a complete bare `<function=` call there is reasoning, not a call. So a bare
   prefix there is not "a proper prefix of a call the parser accepts". Test:
   `test_truncated_a_bare_call_inside_an_unclosed_thinking_block_is_reasoning_whole_or_cut` (whole at eos, whole
   at the limit, cut: reasoning under note, end and raw, no cut). Whether the split should read bare calls is
   issue 34.
2. P1, confirmed, fixed. `open_call()` took the tag and one byte of a call's line as a call; note / end moved
   `<tool_call>\n{]` into the answer and raw reported a cut. `ThinkSplit::finish` now gets the parser and
   `open_call` accepts a tag only when `Parser::terminal_cut` of its bytes puts the cut at the tag: one
   classification, the same under raw, note and end. Three such inputs added to the reasoning list of
   `test_truncated_a_call_cut_inside_an_unclosed_thinking_block`, now compared across the three modes.
3. P2, confirmed, fixed. `cj::prefix` on a string that the text ends inside reported `ended` whatever its bytes.
   Now `ended` only when the string's bytes are valid UTF-8, or valid up to a last character the end cut
   (`utf8_start`); before a cut escape they must be valid whole. `cj::parse` keeps its messages (the flag is
   changed on the way out of the same exception). Five checks in native/test_json.cpp.
4. P2, confirmed, fixed. `keep_cut` takes the next number when the name exists, at most 1000 times (a stated
   bound). Test: `test_truncated_a_name_that_exists_in_the_directory_is_not_written_over`.
Issue 31 is now in the every-prefix property (`hermes_opener_in_a_string`).

## To run (steps 1 and 2 ran on 2026-11-20 before round 4, see the report; 3 to 5 have not)
1. `make build/anthropic_map build/carthage-server`, then `ruff check` and `pyright --warnings` (`make lint-py`).
2. `python3 -m pytest -q tests/test_server_messages.py -k truncated`, then the affected files whole:
   tests/test_server_messages.py, tests/test_server_reply_repeat.py, tests/test_messages_loop.py,
   tests/test_server_repeat_turn.py; the startup test in tests/test_server_recurrent_reuse.py under
   `tools/measuring_lock.py` (GPU). Or one `tools/tier1.py <spec>` with these; timed A/B waived (no engine change).
3. Codex review of the diff, rounds until clean.
4. T1 (same-order reference): targets wordfreq and template (stack/e2e2_armB shape), weekdays (t2_free shape).
   Reference arm: `--truncated-call raw`, same binary, same queue. Both arms with `--truncated-call-dir`.
5. Then T2 (one row), T3, per the fast-validation tiers.

## Metric (offline, from row records)
Recovery rate = cut calls followed by a completed call of the same tool before the turn ends / cut calls. The
tool name is read from the kept file (`--truncated-call-dir`), matched to the transcript by the mark's ref.
Denominator cross-check: `carthage_truncated_calls_total`. Reported with tasks/hour.

## Cancel conditions
- Any difference from the raw arm on a conversation before its first cut reply (greedy decoding: must be equal).
- A nonzero counter on a reply that did not end inside a call.
- A guard that passes under raw and fails under note.
- Recovery rate under note not above the raw arm's on the T1 targets: default back to raw, row registered.

## Risks
- Complete + cut runs the complete calls. Under G640 this is a behaviour change for a reply of repeated complete
  calls stopped inside the next copy (before: all text; now: the calls, with G695 a dropping copies).
- The note says "length limit" also for a G640 stop.
- T4 / T5 end the turn: a task that needed a third attempt now stops with a sentence where raw would have gone
  on with unusable text. The T1 arm shows which is better.
- Existing server tests that cut a call at max_tokens under the default: by reading, the two G532 cut tests and
  the G640 `open_tool_call` case still hold; none was run.

## New issues found (to register in FIXES.md by the orchestrator; this worktree does not edit the register)
0. This change needs its register row (rule, prediction, tier byte_identical off the rule, gates above).
1. `--truncated-call-notes` default 2 is neither derived nor measured (H3). Measure with a T1 sweep (1, 2, 3).
2. A lone `<` after complete calls at the limit is still `text_after_call`: the whole reply is raw text and the
   complete calls do not run (as before the rule).
3. A reply of text that ends with `<t` (or any 2+ characters of an opener) at the limit gets a mark and a note
   although no call was begun [estimate: rare; `<tool_call>` is one token].
4. A mark the model imitates, or one in a forged history, costs one spurious note and one step of the bound.
5. (fixed, code review round 1) Under raw a call cut inside an unclosed thinking block is now recorded.
6. The startup line has no field for `--truncated-call-dir`; a row record cannot tell whether cuts were kept.
7. (fixed, code review round 1) A cut under tool_choice none is a cut call. Left open: the note then tells the
   model to "send the call again" although the request forbids calls; a wording for that case is not written.
8. A stop_sequence finish inside a call is unchanged (text, as before).
9. The cut call's tokens are still generated (up to 4,096); stopping earlier needs a size forecast, open.
10. `--truncated-call-dir` grows without bound (one file per cut); no rotation.
11. Under T5 the complete calls of the reply are discarded with the cut one; serving them and ending the turn
    after their results is an alternative not measured.
12. Doc drift: the second G532 cut test's docstring and comments that say a rejected call "stays its raw text"
    (`reply_message_json`) predate the mark.
13. The AI panel (`ai-chat` MCP) did not connect in this session; the plan was reviewed by Codex only.
14. Issues 2 and 3 stay open, both are one design choice: the opener threshold (2 characters, a stated bound from
    "`<tool_call>` is one token") is the same in every position. After complete calls a lone `<` can only begin a
    call or be stray text that already costs the calls (`text_after_call`), so a threshold of 1 there would rescue
    the calls at no new false positive for hermes; for xml `<function=` is several tokens, so `<` and `<f` are
    real cut points in every position. Lowering it at the end of plain text marks more prose (`a <`), raising it
    misses real cuts. Decide with a count of replies ending in `<` / `<t` at the limit in the row records.
15. A thinking block that ends with the bare tag at the limit is most likely a call cut at its first byte; it is
    served as reasoning and not counted (refused explicitly, to keep quoted tags out). Count them in the records.
16. Under raw, a reply whose only finding is a cut inside the thinking block now has reason `unterminated` in
    `carthage_tool_call_rejected_total` and the stderr line says "sent as text" (it is sent as reasoning).
17. The short-write fault covers the unlink after a short write; the failed-close branch has no test (no fault
    for it; it shares the unlink line).
18. With tool_choice none and a cut after whole calls, mark 1 is used (no call ran) and the whole calls stay text
    before it; `cut_run` counts it as a marked reply of shape 1.
19. (fixed, code review round 2) A cut call after a rejected call, and after a call and prose under tool_choice
    none, escaped the cut. One classification now, see the invariant.
20. `ThinkSplit::take()` still accepts a complete call inside a thinking block whose tag does not begin a line
    (only the undecided call at the end, `open_call()`, has the rule). One rule for both, with a test.
21. A partial opener at the limit need not begin a line: `call, prose <t` is a cut (same family as issue 3 and
    14: the threshold is a design choice to measure).
22. With a rejected call before a cut, `carthage_tool_call_rejected_total` counts `unterminated` only; the first
    reason (unknown tool, invalid JSON) is not counted for that reply.
23. Under note, a rejected or tool_choice-none call before the cut is served as text and then the mark of a call
    cut alone; the note of the next turn does not say that the earlier call did not run either.
24. `terminal_cut` scans from each unclosed opener to the end of the reply (hermes `close_at`): quadratic in the
    number of unclosed openers of one reply (bounded by max_tokens; not measured).
25. (fixed, code review round 3, P0) An XML call cut after a value holding `</tool_call>` escapes the cut; see
    round 3, a-c.
26. (fixed, code review round 3, P1) Prose with a literal unclosed opener at the limit is cut and gets a note; see
    round 3, c.
27. `xml_close_at` closes a whole XML call early when a value holds `</function>` then `</tool_call>` with only
    whitespace between (a complete, valid call is then `malformed_call`). Older than this change; the forward
    walk of round 3 b is where it would be decided.
28. (fixed by round 3 a) native/json.h reported no "input ended" class of error.
29. `call_prefix` reads from each unclosed opener to the end of the reply (a JSON parse or the XML walk): with
    issue 24, quadratic in the number of unclosed openers of one reply (bounded by max_tokens; not measured).
30. Wrong test assumption, fixed: the golden of `test_truncated_the_rendered_prompt_is_exactly_this` left out
    the tools section the template writes into the system turn; it now pins the turns from the first user turn.
32. Wrong test assumption, fixed: tests/test_server_reply_repeat.py wrote raw newlines inside the JSON string of
    its repeated call; under round 3's rule those bytes are not a call prefix (the second stated limit), the
    reply was text and `carthage_truncated_calls_total` stayed 0 [measured]. The fixture now escapes them. The
    case shows the limit is reachable: a model that writes a multi-line command with raw newlines and is cut
    gets no mark and no note.
33. tests/test_server_repeat_turn.py needs build/libcarthage_dense.so with its source stamp; not built in the
    review worktree, 5 tests error at setup there (not run for this change).
31. (test added in round 4, passes) A hermes call whose JSON string holds a whole `<tool_call>` opener was not
    in the every-prefix property (only the close tag was): how feed-time release (N5 G415) treats it.
34. Inside an unclosed thinking block a bare `<function=` call (no `<tool_call>` tag) is reasoning, whole or cut,
    while in an answer the XML family accepts it. Older than this change (N5 G521); round 4 #1 pins it.
35. A tag that ends an unclosed thinking block (`reason\n<tool_call>` and whitespace) is reasoning (round 1 #5),
    while the same bytes in an answer are a cut call (an opener with an empty body). The two rules differ on
    purpose; not unified here.
36. `keep_cut` gives up after 1000 existing names in a row; the count is a stated bound, not derived.
37. `cj::prefix` checks a cut string's UTF-8 by copying it up to three times (`utf8_start`): linear in the
    string, once per failed parse; not measured.
