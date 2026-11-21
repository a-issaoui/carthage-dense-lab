# Plan: one review pass before a voluntary stop (G723), draft 2026-11-20 23:10

## Evidence [measured, gate_t0/gate_t0.txt: 33 rows, 344 task runs, 116 failures]
- 71 of the 116 failures are voluntary stops after an edit ("stops confidently wrong"): 6.6 per row of 32
  (inventory 10, logstats 10, paginate 10, winner 9, wordfreq 9, grep 8, version 7, intervals 4, table 2, others 2).
- 66 of the 71 made one edit in one file; all 71 ran a command after the last edit and 70 of those were clean:
  the model's own tests pass, so re-running them finds nothing. The requirement text is what is not checked.
- Budget left at the stop: mean 310 s, median 336 s of 375 s; median 5 answers used.
- Rejected by the same replay: a commit gate after K turns without an edit. No K separates: K <= 8 touches more
  passing than failing runs (K = 6: 28 pass, 24 fail), K >= 11 reaches 5 or 6 of 116 failures. Not built.
- Earlier, failed [measured]: a self-check sentence in the system prompt and a pre-code checklist (the checklist
  lowered the score). Both were standing prompt text; neither acted at the moment of the stop.

## Mechanism (server side, general: no task, tool-name or language knowledge beyond --edit-tools)
When a finished answer has no tool call (stop_reason end_turn), the history holds a successful edit, and the
history holds no earlier review marker, the server does not return that answer. It decodes a second answer from:
history + the stopped answer as an assistant message + one user text R, and returns that second answer to the
client with a fixed first text block M (the marker, so the pass happens once per conversation: stateless, read from
the history on later requests). If the second answer has no tool call either, it is returned as the final answer.

R (draft; a harness instruction, not a note on a result):
"Before this turn ends, check the change against the requirement itself, not against your own tests. Read the
requirement text again (task statement, docstring, comments, existing tests). For each statement in it, run the
changed code on an input that statement is about and print the raw output exactly (quotes, order, line ends,
empty and boundary inputs, ties). Compare each printed output with the words of the requirement. If one differs,
fix the code. If all agree, reply with your final answer."
M: "Checking the change against the requirement before finishing."

Bounds: one review pass per conversation (M present -> never again); `--pre-stop-review off|on`; counter
carthage_pre_stop_reviews_total and how many led to a later successful edit.
Streaming: the first answer's text was streamed? The server must hold a no-tool-call answer's end until the
decision; text already streamed stays, M and the second answer follow as further blocks (same message).

## Predictions
- Tier: byte_identical for every answer that is not a voluntary stop after an edit, and with the flag off.
- Fires on 279 of 344 recorded runs' final answers (81%) [calc from the replay]; cost per fire: one extra prompt
  (about 60 tokens) and the review answers: +3 to +5 turns, +40 to +90 s per task [estimate]; row wall +20 to +40 min
  worst case, so correct tasks per hour falls unless at least 3 tasks are gained [calc].
- T1 (7 stable stop-wrong tasks: inventory, logstats, paginate, winner, wordfreq, grep, version + guards slugify,
  rle, defaults, base), run twice: at least 2 of the 7 pass in both runs [estimate]; no guard lost.
- Cancel: 0 or 1 of 7 gained; or a guard fails 2 of 2; or the review edits break a passing implementation
  (a guard's hidden tests fail after a review edit) in any run: then R is revised once (separate experiment).
- Recovery metric: reviews followed by an edit, and of those, tasks passing.

## Tests first
1. stop after an edit, no M: second pass decoded, answer = [text?, M, review calls]. 2. M in history: stop is
returned as is. 3. no successful edit in history: returned as is. 4. flag off: byte-identical. 5. second answer
without tool calls: returned as the final answer, end_turn. 6. streaming and non-streaming give the same blocks.
7. max_tokens / truncated first answer: no review (G706 owns it). 8. prefix: the review request's prompt extends
the first request's prompt (KV reuse) by the stopped answer and R. 9. counters. 10. usage: tokens of both passes.

## Order
Codex plan review -> tests -> implement on the merged G706 + G707 + G719 tree -> tier1 -> Codex code review ->
T1 twice -> if confirmed, one full row.

## Revision 1 (2026-11-20 23:35): Codex plan review (15 findings, scratchpad codex_g723_plan.txt): the design changes
Findings 1 to 7 (hidden turn lost on the next request, the marker as state, a streamed answer that cannot be
retracted, the outer stop reason, hooks and repeat accounting on a provisional answer, usage of two decodes,
timeouts of a second decode) all come from decoding a second answer behind a hidden user text. Replaced by:

**Forced continuation, one decode.** When the model emits its end-of-turn token and the conditions hold (flag on,
no tool call in this answer, a successful edit in the history as `am::edited` defines it, the sentence C not yet in
the history's assistant texts or in this answer, the stop is the model's own end of turn and nothing else), the
server does not stop: it feeds the tokens of one fixed sentence C as if the model had written them, streams them as
ordinary text of the same answer, and decoding goes on. Whatever follows (tool calls or a final text) is the answer.
- No hidden turn: C is visible assistant text, so the client sends it back and the next request carries the review
  objective in the history itself (1). No second request, no synthetic user message, the KV state is contiguous.
- Once per visible history: C in any assistant text of the request means no second continuation (2: the guarantee
  is stated as "once per history the client sends"; after compaction it may fire once more; tested).
- Streaming: nothing is held or retracted; the text before C stays, C follows it (3). One message, one stop reason,
  taken from where the decode finally ends (4). Hooks, the repeat rule and the usage see one answer (5, 6).
- No extra timeout class: it is one decode under the same max_tokens (7). If max_tokens is reached inside C or
  after it, G706's rules apply unchanged.
- (14) Eligible only on the model's end-of-turn token; max_tokens, the reply-repeat stop, a stop sequence, a
  cancelled request and a refused request never continue. One test per stop reason the server has.
C (8, 9: short, no "for each statement", the user's request first, report a contradiction instead of forcing a fix):
"Before finishing, I check the change against the request itself, not only against my own tests: I reread the
request, run the changed code on the inputs its wording is about (boundaries, empty input, ties, exact output
format) and compare the raw output with that wording. If they differ I fix the code; if the request contradicts
an existing test or comment I say so."
Accepted also: (10) the T1 guard set is every task of the last full row that passed with a voluntary stop after an
edit, as a paired comparison in the T2 row (the T1 keeps 6 guards, twice); cancelled on any pass-to-fail transition
that repeats in a rerun; the verdict is on correct tasks per hour as well as the score. (11) Default off; on only
by the T2 verdict. (12) The T1 itself is the unmodified client; its transcripts for a text-only end, a tool
continuation and a later request with C in the history are kept as goldens. (13) `am::edited` is the completed,
non-error result of an edit tool, as today. (15) Counters: continuations, continuations followed by a tool call,
by a later successful edit, by a second stop without a call; the read-out pairs them with pass / fail per task.
Tier unchanged: byte_identical with the flag off and for every answer where the conditions do not hold.
Risk recorded: the model may answer C with one more sentence and stop (no call). Then the cost is a few tokens and
the gain is nil: that is the cancel line (fewer than 2 of 7 gained).

## Implementation (2026-11-21)
- native/server_main.cpp, `generate`: when the first engine run ends on the model's end-of-turn token (finish 1; no
  stop string, repeat stop, cancel or full buffer), the answer's text holds no call tag, and the sentence plus one
  token fit under max_tokens, the sentence's tokens go through the same token callback as decoded ones (so the
  detokeniser, stop strings, the stream and the ids see them), and the engine runs again on prompt + answer +
  sentence with the remaining budget. Correction to Revision 1: this is one answer and two engine runs, not one
  decode; the second run's prompt extends the first by the answer, so with `--reuse` only the answer's and the
  sentence's rows are prefilled [calc: about 75 sentence tokens plus the answer; to be measured in the T1 as the gap
  between the two runs].
- Armed per request in `generation`: flag on, `am::edited`, one choice, no logprobs, a format with a call tag, and
  the sentence absent from the request's messages JSON (any role: a quoted sentence also disarms it; it then fires
  less, never more).
- Usage: output_tokens counts the answer, the sentence and the continuation; cache_read is the first run's reuse.
- Counter `carthage_pre_stop_reviews_total{then="any"|"call"|"stop"}`; one stderr line per continuation; the
  startup record field `pre_stop_review`.
- Tests: tests/test_server_pre_stop.py (continued once, streamed and not; a second stop ends the answer; eight
  cases served unchanged, each proving a single engine run; flag refusal and help).
- Limits recorded: with thinking on, an end of turn inside an open thinking block is continued there (not tested;
  thinking is off in every row); the sentence's leading and trailing newlines may not survive the template's
  rendering of the next request byte for byte, which costs prefix reuse on that one request, never correctness.

## Codex code review (2026-11-21, three rounds recorded here)
Round 1 (3 findings, all fixed with tests): a stop string inside the sentence charges only the tokens fed and is
never counted as `then="stop"`; cache_read equals the same request's value without the flag; the exact budget
boundary (answer + sentence + 1) ends at max_tokens with exact usage.
Round 2 (3 findings): (1) fixed: armed only when the reply starts as answer text (`Think::off`: no thinking block in
the template, or the prompt closed it); a reply that starts in, or may open, a thinking block is never continued.
(2) fixed: an answer that already holds the sentence is not continued. (3) recorded as a limit: the "once per
history" test is a byte search of the request's messages JSON, so a client that splits the sentence across two text
blocks, or rewrites it, gets one more continuation per such request. The server serves it in one text block and
the recorded client returns blocks unchanged; the cost of the limit is one extra continuation, never a wrong answer.
Round 3 (2 findings): (1) fixed: a request whose stop sequence occurs in the sentence is not continued (the cut
sentence would lose its marker and be fed again on later requests). A stop sequence spanning the answer's end and
the sentence's start still cuts there, with only the fed tokens counted (tested); that history is continued again
on a later request: a limit, one continuation per request. (2) not taken: a counter for "the continuation's call was
a successful edit" needs the next request's result; the read-out computes it from the recorded turns (G708).
