# T1: the in-reply repeat stop (G640) in the `free` condition, written 2026-11-20 before the run

Register: FIXES G640. Plan: research/n5/plans/2026-11-20_g640_in_reply_repeat_stop.md (revision 1 and the
implementation record). One change against the T2 `free` row (results/n37/t2_free): the server binary, which now
stops a reply whose bytes end with 4 whole consecutive copies of their last p bytes (p up to 2,048) covering at least
256 bytes, and serves it as one that reached max_tokens (`--reply-repeat stop`, the default). Variant, breaker,
decoding and box are those of t2_free: `run,short,terse,validator,selfcheck,lessons,free`, `end`, greedy, thinking off.

Numerics tier: byte_identical for every reply the rule does not fire on (no kernel, dispatch or VRAM change; the
rule reads the detokenised bytes). No launch or sync is added.

Runs: `g640_a` = weekdays, template, slugify, median, csvreport, ringbuffer, base (7 tasks); `g640_b` = weekdays
alone. About 27 min [estimate from recorded walls: 375 + 276 + 70 + 34 + 30 + 80 + 360 s, plus 375 s].

| Task | Recorded in `free` [measured] | Prediction |
|---|---|---|
| weekdays | timeout 3 of 3 (row and 2 reruns); replies 4 and 6 run to 4,096 tokens in 135 s and 146 s | no reply reaches 4,096 tokens; each repeating reply stops at its fourth copy, about 1,860 tokens and 61 s [calc: 4,096 x 5,500 / 12,098 bytes at 30.5 tok/s]; passes in 1 of 2 runs [estimate; greedy runs have been identical, so 0 of 2 or 2 of 2 is the likely shape] |
| template | pass 2 of 2 (T1: 10 turns, 1,905 tokens; T2: 12 turns, 7,369 tokens with one reply of 7,613 `{`) | pass; if the `{` run appears, that reply stops within 256 bytes of its start, under 700 tokens [estimate] |
| slugify, median, csvreport, ringbuffer | pass; 8, 6, 4, 9 turns; 1,284, 554, 606, 1,687 tokens | pass; zero stops; the same turn counts and the same tool calls turn for turn as t2_free |
| base | pass at 360 s of the 375 s limit, 19 turns, 8,351 tokens, longest reply 1,018 tokens | zero stops and the same tool calls turn for turn; a timeout with an identical sequence up to the cut is wall-time jitter on a 15 s margin, not a regression |

Also predicted: `carthage_reply_repeat_stopped_total` counts only replies of weekdays and template; the stops' stderr
lines name periods near 1,375 to 1,384 bytes (weekdays). After a stop the client sends its "Output token limit hit"
text and the model continues (measured for a capped reply; first check of it after an early stop).

Decision rule, fixed now:
- Confirmed for T2 (one full `free` row with a loss term in its prediction): no reply in any task reaches the
  4,096-token cap, zero stops in the five guards, no guard fails with a tool sequence that differs from t2_free.
- Cancelled: a stop fires in a guard task, or a guard's tool sequence differs before any stop.
- Undecided, rerun once: a guard fails with an identical sequence (other than base's timeout margin above).
- Not claimed from this run: a score. weekdays passing is not needed for the confirmation; the claim is that the
  cap is no longer reached and nothing else moves. If weekdays still fails, its transcript is read for the next cause.
