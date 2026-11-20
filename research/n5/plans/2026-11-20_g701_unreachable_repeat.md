# G701: after a reminded repeat the previous answer is unreachable at decode (2026-11-20)

Register: FIXES G701 (with G695 b, G532). Evidence: research/n5/results/n37/g701_t0/replay.txt (replay.py beside it,
`python3 -I`, CPU only, held-out excluded by path). Status: plan and T0 only; nothing built, nothing run on the GPU.

## Evidence [measured unless marked]
Over the 17 E2E-2 row records under results/n37 (223 tasks, 2,018 answers; 3 rows ran `remind`):
- 44 answers repeat the answer before them: 4 in passing tasks (all first repeats, no edit before), 40 in failing
  ones. 19 are a repeat after a repeat: 16 served (weekdays, a row without the end rule, after an edit) and 3 ended
  by the server after the reminder (roman 2 of 2 runs, winner 1 of 2): the 3 are G701's targets.
- Every repeated-after-a-repeat answer, here and in the six n35 native rows (315 more, 7 shapes), has the same
  shape: no text, 2 or 3 Bash calls, first argument `command`, 113 to 525 tokens. The value starts `python3` (roman,
  winner, weekdays, ringbuffer, undo), `grep` (movefn) or `git` (logstats, config). None is text only.
- Armed answers (the two answers before are identical and served, no edit: the request on which the rule is
  active): 10 in n37. 3 repeat again (the targets). 7 escape without any ban: 4 in passing tasks (flatten, 2 per
  run, the reminder's recoveries), 3 in failing ones.

Where each candidate position falls on those 10 (a position "touches" an answer when the answer shares the
previous answer's prefix through it, so greedy would pick the banned token there):

| Position | Fires on the 3 repeats | Touches the 4 escaped, passing | Touches the 3 escaped, failing | Background: of 1,104 pairs of consecutive answers in passing tasks |
|---|---|---|---|---|
| P0, the answer's first token (the call opening) | 3 | **4** | 2 | 709 (64%) |
| Pname, the first call's tool name | 3 | **2** | 2 | 377 (34%) |
| Pval1, first token of the first call's first argument value | 3 | **0** | 2 | 202 (18%) |
| PvalL, the same in the last call | 3 | 0 | 0 | 59 (5%) |
| Pend, the stop after the last call | 3 | 0 | 0 | 4 (0.4%) |

The records hold text, not token ids: "first token" is the leading word. Counts are [measured] under that
approximation; a token-level position is an [estimate].

## Decision: Pval1, and only by a veto inside the value
- P0 and Pname are rejected: they would have changed 4 of 4 and 2 of 4 of the answers that recovered flatten.
  Both are also structural: the runner-up at P0 is text or the stop (an empty answer), at Pname a different tool
  name or a broken tag.
- Pend and PvalL are rejected although they touch nothing: at Pend the first calls are already written (the same
  commands run again and the model can only append); in roman, weekdays, ringbuffer and undo the last call equals
  the first (1 distinct call), so PvalL changes the second copy and the first identical call still runs.
- Pval1 is the earliest position that touched no passing answer (0 of 4, a small sample) and the only early one
  that is not structural: in the XML family a parameter value is free text up to `</parameter>`
  (native/anthropic_map.h:840-846), so any token there is a well-formed value. A malformed call cannot come from
  the banned position itself.
- Its cost is known: 18% of ordinary consecutive answers in passing tasks share the prefix through Pval1 (most
  start `python3`), and it touches 2 of the 3 failing escapes (weekdays, winner r2). So the rule can change an
  answer that would have differed by itself. T1 measures it; the fallback is the lazy variant below.

## Rule (server, /v1/messages; stateless: a function of the request and the tokens generated)
Armed = the conditions under which G695 adds its reminder today (native/server_main.cpp:2126-2127: mode `end`,
`--repeat-turn-unedited remind`, no successful edit, `am::assistant_tail_run >= --repeat-turn-after`, the last
message not an assistant message) and the last assistant message holds at least one tool call. Then, for this
request only:
1. P = that message's leading text, its first call's name, its first argument's key K and value V (from the
   request's history, never from server state).
2. While the generated text, whitespace ignored, equals P's text + `<tool_call><function=NAME><parameter=K>`
   (the shared tags, native/anthropic_map.h:72), the decoder is at the value's start. A candidate token whose
   piece is whitespace only is accepted and the position stays "at the start".
3. At the start, a candidate token whose piece, leading whitespace dropped, is a non-empty prefix of V (leading
   whitespace dropped), or of which V is a prefix, is vetoed: the engine masks it and takes the next best. At most
   8 vetoes [correctness bound: the loop must end; V has few prefixes that are single tokens], then the
   candidate is accepted.
4. After the first accepted non-whitespace token the rule is finished for the request. Nothing else changes.
The banned set is extended to the first values of every earlier run of at least N identical answers in the same
unedited history with the same text, name and key (stops a loop of period 2 between two commands).
Not armed for: a text-only repeat (the end rule keeps it), the hermes family (JSON arguments: the value start is
not found by tags; counted as `no_position`, a register row), an engine without the veto (the 7B engine, `Bpts`).

## Where the token is picked, and the hook
- The server never picks a token: `Server::generate` calls `eng->run(...)` (native/server_main.cpp:1311) and sees
  each token after the pick in `Backend::Cb` (native/server_main.cpp:1282-1300, `bool`: keep going or stop).
- Plain greedy picks on the device (`cdense_stream`, native/capi_dense.cpp:1007, `prepare(..., greedy, &cur)` at
  1027): no logits on the host, so no runner-up.
- `cdense_stream_ex` (native/capi_dense.cpp:1223) holds the host logits at every step and picks at line 1264
  (`carthage::sample_processed(*l, o, rng, d.sample_ws)`; greedy = the same argmax rule,
  native/sampling.h:18 and 262), then calls the callback at 1269.
- Hook: the callback's return gains a third value, veto (0 stop, 1 go, 2 veto). On 2 at capi_dense.cpp:1269 the
  token is not counted, `work[cur] = -inf` (the existing `work` copy at 1263) and the pick repeats. ABI version
  17 (native/capi_dense.cpp:541). `Backend::Cb` (native/server_main.cpp:358) returns an enum in place of `bool`;
  `Native::run` (399-409) passes it through; `Fake` (474) takes a test-only list of runner-ups.
- An armed request runs with `plain = false` (native/server_main.cpp:1279) so that it takes `cdense_stream_ex`.
  The value-start tracker is one small class in native/anthropic_map.h built on the shared tag constants, fed the
  same pieces as the stopper in the callback (1294). KAT's rows run with no draft and no lookup (the record's
  `server_startup`), so no speculation is lost.

## Flag, counters, startup field
- `--repeat-turn-ban value|off`, default `off` until T1 confirms, then `value`. Refused by name with
  `--repeat-turn` other than `end` or with `--repeat-turn-unedited end`.
- `carthage_repeat_ban_armed_total`, `carthage_repeat_ban_vetoed_total` (requests with at least one veto),
  `carthage_repeat_ban_no_position_total` (armed, no veto possible: hermes, text only, or the answer left the
  prefix before the value). One stderr line per veto request with the step and the vetoed and taken token ids.
- Startup line: `"repeat_ban": "value" | "off"`.

## Prediction
- Numerics tier: precision, on a request with a veto only. byte_identical for every request that is not armed
  [calc: no code on their path changes]. An armed request without a veto: byte_identical expected [calc: the
  same forward pass, the host argmax follows the device rule], to be proved by test 7 before T1.
- Bytes, FLOPs, VRAM: no kernel, dispatch or device allocation change. An armed request copies the logits to the
  host each step (the existing `decode_logits` path); decode speed on it [estimate]: within 5% of 33 tok/s
  [measured, the roman row]; a veto costs one host argmax, no forward pass.
- T0 [measured]: on the n37 records the rule is armed on 10 answers, vetoes on the 3 targets and on 2 failing
  escapes, on 0 of the 4 passing escapes.
- Outcome [estimate]: roman stops sending the 193-token answer (3 of 3 targets get a different first command by
  construction [calc]); whether the new command is useful is unknown: 0 to 1 of roman and winner pass. flatten
  unchanged (2 of 2).

## Tests first
tests/test_server_messages.py (fake engine with runner-ups), names `test_g701_*`:
1. `an_armed_repeat_gets_the_runner_up_at_the_value_start`: history as G695's reminded case; the scripted reply is
   the previous answer; the served call's value starts with the runner-up; vetoed metric 1.
2. `an_answer_that_leaves_the_prefix_is_untouched` (another tool, another key, text first): tokens equal the
   script; vetoed 0, armed 1. Mutant `ban_any_position` (CARTHAGE_TEST_FAULT): the veto at P0; tests 1 and 2 must
   then disagree.
3. `not_armed_without_the_reminder_conditions`: after an edit, run below N, mode `count` / `nudge` / `off`,
   `--repeat-turn-unedited end`, flag `off`: byte-equal replies, every ban counter 0.
4. `whitespace_before_the_value_does_not_spend_the_ban`: runner-up is a newline or a space, then the same word.
5. `a_resent_request_gets_the_same_answer`: the same request twice and on a fresh server: equal bytes (no state).
6. `streamed_equals_not_streamed`, `text_only_and_hermes_count_no_position`, `a_second_repeated_command_is_banned_too`
   (period 2), `the_veto_cap_ends_the_loop`, the startup field and the refused flag combinations.
tests/test_serve_gpu.py (under the measuring lock, with tier 1):
7. `greedy_through_stream_ex_equals_plain_greedy` on KAT, 256 tokens; and the C API: a veto returns the second
   argmax of the same logits, the prompt stays reusable afterwards (tests/test_q35_reuse.py style).

## Validation
Tier 1 (tools/tier1.py; the timed A/B covers an unarmed request, predicted equal), Codex until clean, then T1
with prediction.md written first, one queue, about 25 minutes [estimate]: targets roman, winner (standard
combined condition, 2 runs each, as t1_g695); guards flatten (2 runs: its two armed answers must show vetoed 0)
and weekdays, base, slugify from g695_a. References are the t1_g695 rows on 46caae7d (still valid: the same
binaries apart from this change).
Confirm: roman's third answer differs from its second in 2 of 2 runs, and no guard shows a veto.
Cancel: a veto in a passing guard; a call rejected by the parser on a vetoed answer; a target whose vetoed
answer repeats its previous command with another spelling in 2 of 2 runs.

## Risks
- Malformed call: none from the position (free text). The runner-up can still be `</parameter>` (an empty
  command) or a tag: the parser then rejects the call and serves it as text (the existing rejection counter).
- A spelling variant (a path prefix, `python` for `python3`, `cd dir &&` first) gives the same command again:
  the answer differs, the detector resets and the loop continues at three answers per cycle, bounded by the
  task timeout. T1's third cancel condition; the period-2 set covers only exact first words.
- An eager veto can change an answer that would have escaped (18% background; 2 of 3 failing escapes).
  Fallback, registered with this plan: the lazy variant, which lets the armed answer finish and, only if it is
  identical, decodes it again with the same veto (0 touches by construction; costs the repeated answer's decode,
  about 6 s at 193 tokens and 33 tok/s [calc], plus a prefill from the last snapshot; calls are held until the
  finish and all recorded targets have no text, so nothing streamed is taken back).
- Determinism: the armed state, P and the banned set come from the request's history; the veto from the logits.
  No counter, clock or server-wide previous answer is read (the `repeat_one_slot` mutant's lesson).
- Generality: the rule reads tags and the history, no task, tool or language name. Bash is not named.

## Not in this change
The hermes family's value start; the lazy variant; a ban after the first repeat (before the reminder), which
would reach the repeats that follow an edit (171 in the records, all failing) but needs its own T0.
