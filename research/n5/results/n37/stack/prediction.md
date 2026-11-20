# Stack fixes G635 / G636 / G533: prediction, written 2026-11-19 before either arm [estimate]

Tasks (16): the 13 that failed in at least one stage 7 row (config, inventory, logstats, movefn, paginate, ringbuffer,
table, template, undo, version, weekdays, winner, wordfreq), and 3 harm guards chosen by a stated rule before the run:
the three tasks that passed both stage 7 rows with the longest r1 wall, the ones most exposed to extra checking turns
(duration 152 s, wrap 117 s, defaults 96 s).

Command (both arms): `e2e1.py run --engine kat --suite e2e2 --thinking off --task-timeout 375`, the stage 7 server
binary (sha256 02a43bbb...), under `tools/measuring_lock.py run`. The permission fix (read-only git with -C, the
writing-flag deny rules) is in both arms.
- arm A: `--variant run,short,terse` (stage 7's).
- arm B: `--variant run,short,terse,validator,selfcheck,lessons`.

Basis: failures.md's per-task diagnosis and its lever estimates.
- Arm A against stage 7 (same prompt, new permission policy): config and logstats r2's denied-history loops cannot
  recur; config may pass (it passed r1), logstats at best becomes r1's wrong answer. The other 11 follow stage 7
  (greedy, deterministic engine; the client's environment noise moves movefn and config either way).
  Predicted: 0 to 2 of 13 solved (central 1: config). Guards 3 of 3.
- Arm B against arm A: +2 to +4 of the 13 (failures.md: lessons L1-L5 +2 to +3 of the 7 spec-reading tasks,
  paginate, inventory and wordfreq the likeliest; validator rule on template +1, medium; L4's "same result twice"
  may end some of the 3 correct-tree loops, low confidence without the breaker). version, winner, logstats: likely
  model limits, 0.
- Cost in arm B: the self-check adds turns. G378 g: an unbounded check sentence cost +63 turns on 32 tasks; this one
  is bounded by the stated rules: +1 to +3 turns per completed task, wall +10% to +30% on the guards. Harm risk: a
  guard turning into a timeout (duration is the closest, 152 s of 375 s): predicted 3 of 3 kept, a loss of 1 possible.
- Prompt tokens: arm B's appended text is ~360 tokens more per request [estimate, ~4 characters per token over
  ~1,450 characters]; with the prefix reuse its TTFT cost is paid once per task.

What would falsify: arm B <= arm A on the 13 (the levers do not work at greedy decoding), or a guard lost to a new
timeout or a wrong answer caused by an edit made during the self-check.
