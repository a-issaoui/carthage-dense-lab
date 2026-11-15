# G378: the output-token diet and the dead turns (plan draft, 2026-11-14)

## Evidence (queue n32k, `run,terse`, 1,087 s, 10 of 12; transcript review 2026-11-14)
- Decode 797 s (73%), TTFT 281.5 s (26%), outside requests 8.9 s [measured].
- Of 17,747 output tokens [measured]: new code 16%, prose 21%, the absolute work-dir prefix 16% (64 tokens x 47 uses),
  Edit old_string 13%, new_string lines that already existed 12%, tool-call wrapper 12%.
- Failed or redundant turns: 12 of 80, 183 s (17%) [measured]: no-op Edits, multi-line `python3 -c` refused by the
  permission rule, no pytest, `find -exec` denied, re-reads.
- No turn carries more than one tool call. One roman attempt died at 8,241 tokens against the 8,192 limit.

## Batched rows against decoded rows: the crossover (Codex plan r1, finding 12)
A batched piece costs the 2.15 s expert-stream floor (G366 d) plus ~2 ms per row; a decoded token costs 42 ms. Crossover
[calc]: 2.15 / (0.042 - 0.002) = ~54 contiguous tokens. Wrapper runs (10-30 tokens) are below it: fast-forwarding
forced tokens does not pay. Whole-function copies (old_string of 985 and 1,139 tokens seen) are far above it: exact
copy drafts (G374, after G356 c) stay in the order, priced on the spans left after step c. The two-lane prefill lowers
the floor and so the crossover.

## Steps (harness and prompt only; no engine change, numerics byte_identical)
a. Short work dir: the sandbox binds the task repo at `/w` and runs the agent there. Prediction [calc]: 47 x 56 tokens
   = -2,630 tokens = -115 s (-11%). A real user's path is short, so this removes a harness artifact rather than
   inventing a gain; the control is re-read with it.
b. Dead turns: inside the box the agent gets `--dangerously-skip-permissions`-equivalent Bash (the box is the guard:
   no network, host read-only), and the TERSE text says `python3 -m unittest`, never pytest, and scripts in files
   rather than multi-line `-c`. Prediction [estimate]: -100 to -150 s of the 183 s.
c. Edit hints in TERSE: "old_string is the shortest unique snippet, never a whole function"; "several independent
   tool calls go in one message". Prediction [estimate]: -1,500 to -3,000 tokens (-65 to -135 s), fewer no-op Edits;
   compliance is the unknown the row measures.
d. Finish rule in TERSE: "before the final answer, run a check of every requirement in the docstring". Target: roman
   and intervals (+0 to +2 tasks); cost +1 turn per task (~+60 s).
e. Context limit 8,192 -> the next size the VRAM model admits with the cache held at 750 blocks (calc before the run).

Rows (one queue, Carthage 30B, ~15-20 min each, context limit frozen at 8,192 in all of them): `run,terse` + a
(re-based control; the long-path control on the same binaries is queue k's row and is not re-measured), a+b, a+b+c,
a+b+c+d. Step e is its own later row. Before the queue: a dry run from /w (interpreter, unittest, Claude Code launch)
and a probe that two tool calls in one assistant message are parsed, executed and returned (else that hint is dropped).
Two seeds are impossible under exact greedy, so the variance check is the task set itself: report per-task deltas and
count tasks that move against the prediction.

## Decision rule
Hard gates: the sandbox tests pass, and passes >= 10 of 12 (the re-based control). Among qualifying rows the default
is the one with the most passes, ties broken by wall. Timeouts and API errors count as failures; both attempted and
passed tasks per hour are reported with per-task turns, tokens and wall. Total prediction [calc/estimate] for
a+b+c: 1,087 s -> 700-800 s at >= 10 of 12 (45-51 tasks/hour).

## Engine work this evidence orders next (separate plans)
1. TTFT: stop re-prefilling the previous answer (median 600 rows prefilled, 105 new) - needs G355 c; then the two-lane
   prefill (many-row experts over PCIe, 1-2-row experts on the CPU, resident from the cache). Offline pricing first:
   replay qc/route_py.bin as 25-200-row pieces; CPU expert microbench at 1-16 rows.
2. Elastic KV / expert-cache boundary (exact): adaptive() at 750/850/950/1,050 blocks on qg/route_adapt.bin.
3. G373 cache-aware routing: unchanged plan.
4. Compact line-range Edit translated by the server: only if (c) fails to cut the copied tokens.

## Codex plan r1: taken / declined
Taken: 6 (a+b row added), 9, 10, 11, 12, 13, 16. Already true in the harness (the reviewer did not see the code): 1-4
(the whole agent and the hidden tests run inside the box; the repo is a per-run copy; /home /run /tmp /var are tmpfs).
Declined: 7 (the long-path control is valid on the same binaries: not re-measured); 8 (exact greedy on a fixed host
gives the same tokens; a repeat would measure wall noise only, known from the queue stamps); 5 (the task timeout and
--die-with-parent bound a runaway; the `run` variant already executes model-written python).
