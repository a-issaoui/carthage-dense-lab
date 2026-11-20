# G640: stop a reply that repeats itself (plan, 2026-11-20)

Evidence: research/n5/results/n37/g640_t0/README.md (T0) and results/n37/t2_free/README.md (weekdays lost 3 of 3).

## Rule (general, no task or tool names)
While a reply is generated, on its decoded text: if the text ends with at least K = 4 copies of one block (period up
to P = 2,048 characters) and the copies cover at least C = 256 characters, generation stops.
- K = 4: the model itself ends replies with 2 and 3 copies of a call (T0); 4 is the first count it never ends at.
- C = 256: a correctness bound from T0, 14 times the largest harmless case (18) and a quarter of the smallest
  runaway at its fourth copy (1,076). P covers the largest block seen (1,384) with margin; a longer block is
  caught by the token cap as today.
- The three are flags with these defaults, recorded in the startup line and the row's server_cmd.

## Action at the stop
The reply is cut back to the end of the first copy (the point where the text first starts to repeat, plus one
period). Then:
- outside a tool call: the reply ends there (stop_reason end_turn if no call, tool_use if a complete call precedes);
- inside an open tool call: the call is closed by the server (the parser accepts the end of the reply as the close of
  the open parameter, function and call: the reference parsers' tolerant close, G686 / R7) and sent, so the client
  runs the first copy and the model sees a real result or a real error;
- a run of one character (period 1) inside a call: the call is dropped and the text before it is sent with a short
  notice block naming the stop, as the turn breaker does.
A counter `carthage_reply_repeat_stopped_total` and one stderr line per stop.

## Prediction [calc]
- Numerics: none. byte_identical on every reply where the rule does not fire: 0 fires on about 2,900 recorded
  replies the model ended itself; the standard-condition rows had no capped reply.
- Cost: one suffix comparison per period per token, at most 2,048 x 4,096 character compares per reply (about 8 MB
  of byte compares, under 10 ms per reply on this host [estimate]); no launch, no VRAM.
- Time: weekdays' two replies stop at about 4 x 1,380 chars, about 1,800 of 4,096 tokens: 281 s -> about 125 s; the
  template reply stops at 256 characters: 96 s -> about 8 s. Row: about -245 s of 3,206 s (-7.6%).
- Tasks: weekdays is the only live target. Whether it passes after the stop is not predictable from the record
  (the first copy is an unclosed `python3 -c "` and returns a shell error): prediction 1 of 2 runs [estimate].

## Tests first
Unit (CPU, the detector as a header-only function): the ten capped replies fire, each at its fourth copy; the
recorded 2- and 3-copy replies and the 18-character run do not; the cut point is the end of the first copy; period
at P and P + 1; C - 1 and C; a block that changes by one character does not fire. Mutants shown failing.
Server: a fake-model test for each of the three actions; byte-identical stream when the rule does not fire.

## Gates
tools/tier1.py (build, lint, affected tests, sanitizer smoke; the timed A/B is waived with the reason: no kernel
or dispatch change) -> Codex until clean -> T1 in the `free` condition: weekdays twice, template, plus guards
slugify, median, csvreport, ringbuffer (it writes a call three times) and base. Confirmed if no guard fails and no
reply reaches the cap; weekdays' result is reported either way. Then one T2 row with a loss term in its prediction.

## Revision 1 after the plan review (Codex, 2026-11-20): the action is replaced
Accepted: a call the server closes was never finished by the model and must not run (P0); text already streamed
cannot be cut back (P1); an ordinary end of turn would hide the interruption (P2).
Measured since [measured, reruns of weekdays]: the client already recovers from a reply that stops at the cap. It
keeps the unfinished reply as text and sends "Output token limit hit. Resume directly ... Break remaining work into
smaller pieces", and the model continues.

New action, replacing "Action at the stop" above: when the rule fires, generation stops and the reply ends with
`stop_reason: max_tokens`, exactly as a reply that reached the cap does today. Nothing is cut, closed, dropped or
added; the unfinished call stays unfinished and is not run. The only difference from today is when the reply stops:
at the fourth copy instead of at 4,096 tokens.

Rule, stated exactly: counting in bytes of the reply's decoded text, for a period p in 1..P let m be the largest
number of whole consecutive copies of the last p bytes that end the text. The rule fires when some p has m >= K and
m * p >= C. Checked after every token over the bytes it added, with one running match length per period
(P byte compares per byte: about 33 M for a 16 kB reply [calc]).
Flags: `--reply-repeat off|stop` (default stop), `--reply-repeat-copies K` (>= 2), `--reply-repeat-bytes C` (>= K),
`--reply-repeat-period P` (1..65,536); invalid values are refused at startup; all named in the startup line.
Counter `carthage_reply_repeat_stopped_total`; one stderr line per stop with p, m and the byte count, no text.
State is per request (a local of the generation call), so nothing survives into another request.

Tests added to the list: a brute-force reference for short strings (all strings over two letters up to length 14
and several K, C, P) that the incremental detector must match byte for byte at every prefix; primitive blocks at
C - 1 and C; multibyte text; flag validation; byte-identical stream with the rule on when it does not fire.
Not taken, with the reason: a shadow corpus and a false-stop rate (P1 5): the action is now the one a long reply
already gets, and the client's recovery is measured; a wrong stop costs one extra turn, not a wrong result. The
flag `off` is the kill switch.

Prediction, revised [calc]: weekdays' two replies stop at about 4 x 1,380 of 12,100 bytes, about 1,870 of 4,096
tokens: 281 s -> about 128 s; the template reply stops 256 bytes into its run: 96 s -> about 25 s. Row: about
-224 s of 3,206 s (-7%). History kept by the client per stop: 4 copies instead of 8. weekdays timed out at 375 s
with its eighth request cut: with about 150 s returned it gets about three more turns; pass in 1 of 2 runs
[estimate]. Gate change: the T1 also requires that the guards' tool sequences equal their recorded ones (no stop
fired on them), read from the counter and the records.

## Implementation record (2026-11-20)

- Rule: `carthage::text::RepeatTail` in native/textstream.h, one running match length per period; about 2,048 byte
  compares per reply byte, 33 M per 4,096-token reply [calc], against 128 s of decode: not measurable.
- Server: in `generate()` the rule is fed the detokenised bytes of each token after the stop strings; a stop string
  that hits on the same token wins. The engine's run ends with its callback finish, which the server already serves
  as `length` (`max_tokens` on /v1/messages), on all three endpoints. Such a reply is not warmed in idle time (the
  existing rule for a run the callback ended); prefix reuse on the next request is unchanged.
- Native rule replayed over every recorded reply (24 rows, held-out excluded) [measured]: fires on 10 of 10 capped
  replies, each at its fourth copy (periods 269, 1,353, 1,375, 1,384) or at 256 copies of one byte, and on 0 of 3,101
  replies the model ended. The record holds the client-side text (a call's arguments as JSON), not the model's raw
  bytes, so the T1 run is the first check on the raw stream.
- The fourth copy is of the reply's LAST p bytes: when the text before the first copy ends like the block does, the
  stop comes that many bytes sooner (tests name the case).
- Existing fake-engine fixtures whose canned reply repeats by construction (`"word " * 3000`) run with
  `--reply-repeat off` (the shared fixture of tests/test_server_messages.py, and the 12,000-digit reply of
  tests/test_server_repeat_turn.py test_e); those are the only changes to existing tests for this rule.

## Codex review, round 1 (2026-11-20)

| # | Finding | Verdict |
|---|---|---|
| 1 | The rule can become true on a byte inside a token; the whole token is served, so the reply may end a few bytes past the last whole copy | By design, now stated: tokens are the unit of generation, and a reply cut by max_tokens also ends on a whole token. The served reply is the one a server without the rule gives when capped at that token count (the test's comparison). |
| 2 | The flags accept bounds below 4 copies and 256 bytes and periods up to 65,536 | By design: 4, 256 and 2,048 are measured defaults (T0), not correctness bounds, and stay tunable per model (CLAUDE.md, dynamic, never imposed). The refusals are the stated bounds: at least 2 copies, at least one byte per copy. |
| 3 | No test with a stop string holding bytes back when the rule fires | Test added (`test_bytes_a_stop_string_holds_back_are_served_when_the_rule_fires`): 256 bytes served, not 255. The code already flushed them. |
| 4 | No test with the repetition inside thinking text | Open, in the G640 row. The rule reads the reply's bytes before the thinking and tool-call mapping, so thinking text is covered by construction and an unfinished thinking block takes the existing max_tokens path; the fake engine's template has no thinking block to test it with. |

Round 2: (1) a stream overflow or a cancel on the token that completes the rule was logged and counted as a repeat
stop: fixed, overflow and cancel are checked first; (2) the held-byte test's baseline ran on a server with the rule on:
it now runs on a `--reply-repeat off` server. Round 3: clean (no P0 or P1).

Tier 1 (research/n5/results/tier1/g640-reply-repeat/) [measured]: run 1 failed at lint (a suppressed fixture import,
replaced by the file's own fixture); run 2 failed 3 tests (the 12,000-digit reply of test_server_repeat_turn test_e,
now `--reply-repeat off`; the register row's cell count; and tests/test_messages_loop.py, red since G645, row G693);
run 3 on the committed tree: build, lint, 485 passed and 1 skipped (the GPU startup-line test, which the T1 server's
startup line covers). Timed A/B waived and sanitizer smoke not run, as planned: no kernel, dispatch or engine change.
