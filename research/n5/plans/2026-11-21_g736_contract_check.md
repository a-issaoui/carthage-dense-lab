# Plan: the opened check takes its inputs from the written contract (G736), 2026-11-21 05:55

## Evidence [measured, results/n37/t1_prestop_call/readout.md]
`--pre-stop-review call` (G734): after an answer the model ends itself with no tool call after a successful edit, the
server feeds one sentence and the format's call opening; the model filled a complete call 16 of 16 times. 1 of 5
stable failures then passes (paginate). In the 4 others the check ran inputs the model had already handled:
| task | failing hidden input | is the clause written where the model has read it? | what the check ran |
|---|---|---|---|
| wordfreq | n = -1 | yes: "n <= 0 gives an empty list" | n = 0 only |
| inventory | remove of an unknown item must raise KeyError | yes: "Raises KeyError for an unknown item" | known items only |
| version | newest(["1.9", "1.10", "1.2"]) | yes: "Parts compare as numbers"; newest has its own docstring; the model never touched newest | newest on one-digit parts |
| logstats | message with a doubled inner space | partly: "the rest of the line is its message ... without its surrounding whitespace" | single spaces |
T0 answer: 4 of 4 failing clauses are stated in text already in the conversation. G734 is cancelled by its rule and
its result is kept; this is a separate experiment with its own prediction.

## Change (general: no task, tool, command or language is named)
A third value, `--pre-stop-review contract`: the same machinery as `call` (same arming conditions, same opened call,
same counting, same stop-sequence guards), a different fed sentence, PRE_STOP_CONTRACT_TEXT:
"Before finishing, I check the changed file against its written contract, sentence by sentence (the request, and the
comments or docstrings of every function in the file): for each stated rule, each stated error and each stated limit
on both of its sides, I run one input and print the expected value next to the actual one:"
Any of the three sentences in the history or in the answer means done, under every mode (as decided for G734).
`off`, `on` and `call` are byte-identical to today for a conversation that holds none of the new sentence.

## Predictions
- Tier: byte_identical for off / on / call. No kernel, dispatch or VRAM change. About 70 fed tokens once per
  conversation [calc from the sentence length], plus the model's longer check.
- T1, same 10 tasks, two runs, flags `--stagnation-note on --pre-stop-review contract`, binary of this commit:
  - fires 7 to 9 per run; a complete call after at least 7 of 8 [from G734: 16 of 16];
  - targets passing in both runs: 3 of 5 (paginate as under call, wordfreq and inventory by their stated clauses;
    version and logstats not) [estimate, low confidence];
  - guards 4 of 4 in both runs; task wall up to +60% against pre_a (709 s) [estimate from call: +45%].
- Rule, fixed now (the one of t1_prestop): confirmed for T2 if no guard fails in both runs and at least 2 of the 5
  targets pass in both runs; cancelled if 0 or 1; undecided (one more run) if a guard fails once or a target passes
  in one run only. Reported besides: per target, whether the check contained the failing input, and whether the
  model edited after seeing it.
- Confirmed means a T2 row with the flag against the two t2_rec rows; the held-out set stays untouched.

## Tests first (tests/test_server_pre_stop.py)
1. contract: the fed text is the contract sentence plus the call opening; the filled call is served as tool_use
   (streamed and not); counter then=call.
2. contract: an unfinished or invalid call is served as text.
3. Each of the three sentences in the history, or in the answer, disarms each of the three modes (matrix).
4. contract: tool_choice none / no tools / stop sequence inside or across the fed text / no room: served as it is.
5. Flag refusal names the four values; the startup record prints `contract`.
6. off / on / call goldens unchanged.

## Order
Codex plan review -> tests -> implement -> tier1 -> Codex code review until clean -> commit -> T1 (about 40 min).

## Revision 1 (06:10): Codex plan review (9 findings, scratchpad/codex_g736_plan.txt)
Accepted:
- (2)(3) The sentence gives comments no blanket authority and names no docstring: "Before finishing, I check the change
  against what is written, sentence by sentence (the request, and the documented behaviour of the code I changed and
  of the code that calls it): for each stated rule, each stated error and each stated limit on both of its sides, I
  run one safe input and print the expected value next to the actual one:". The check stays one answer of the
  model, bounded by the request's max_tokens and the client's turn limit; "safe" is the model's instruction, the
  client's permission system is the control.
- (4) Paired control: call_a and call_b (binary e6c718b3, same flags, same tasks; 9 of 10 tasks identical between
  them under greedy) are the control; the new binary differs by the mode only (off / on / call pinned byte-identical
  by the existing tests). They are not re-run (a result still valid is not re-measured). The comparison is paired per
  task against them.
- (5) A target counts only when attributable: its check holds an input of the failing clause and the model edits
  after seeing the output (read from the transcript; paginate under call is the model case). A pass with no such
  trace is reported and not counted.
- (6) One decision table, in this order. G2 = guards failing in both runs, G1 = guards failing in exactly one,
  T = attributable targets passing in both runs, U = targets passing in at least one run.
  1. G2 >= 1: cancelled. 2. T >= 2 and G1 = 0: confirmed for T2. 3. U >= 2, or T >= 2 with G1 >= 1: one third run,
  then per task the majority of three: confirmed if at least 2 targets and all 4 guards pass by majority, else
  cancelled. 4. Otherwise cancelled.
- (7, part) A complete call after fewer than 75% of the feeds: not confirmed (the mechanism did not run).
- (9) The T1 is tuning evidence on tasks the sentence was written against; effectiveness is claimed from the T2 row
  and, once frozen, the held-out row only.
Declined, with the reason:
- (1) Per-conversation state: the server is stateless by design (every rule recomputes from the request); a sentence
  quoted by the user disarms the continuation, which fails safe (today's behaviour). Pinned by a 3 x 3 x 2 test.
- (7, part) A wall or token cap at T1: speed and quality are separate claims; the T2 row reports score and
  tasks per hour side by side, and the user's stated target is the score (32 of 32) with tasks per hour reported.
- (8) tool_choice any / tool: the server refuses both (no constrained decoding), so only auto and none reach the rule.

## Code review (2026-11-21 06:35)
Codex is at its usage limit until 2026-11-25 (G737), so an independent reviewer agent read the staged diff and every
use of the mode in the file: no functional finding; 2 low ones. Fixed: the help text names `contract`. Open, as a
limit: the startup record is checked on the GPU server for `contract` only (the `call` string is no longer pinned).
tier1 g736-pre-stop-contract: pass (build, lint, tests).
