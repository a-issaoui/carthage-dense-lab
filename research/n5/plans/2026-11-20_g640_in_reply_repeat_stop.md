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
