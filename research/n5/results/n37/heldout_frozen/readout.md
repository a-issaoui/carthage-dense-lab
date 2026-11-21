# Read-out: the held-out row on the frozen configuration (2026-11-21, run once, 08:32 to 10:46)

Only the result lines of `heldout_frozen.log` were read. No transcript was opened, nothing is diagnosed on this set.

| | predicted (prediction.md) | measured |
|---|---|---|
| Score | 9 of 34 [calc], range 8 to 11 | **5 of 34** |
| Timeouts | not predicted (combined: 5) | 10 |
| Task wall | 5,000 to 6,000 s [estimate] | 7,883 s (sum of the result lines) |
| Infrastructure | no failure | the record was not written (below) |

Reference rows on this set [measured, ../combined]: baseline 5 of 34 (12 timeouts, 7,706 s); combined 8 of 34
(5 timeouts, 5,510 s).

## Reading, by the rule fixed before the run
6 or fewer: **a regression on untuned tasks.** The frozen configuration scores what the baseline scored and three
tasks under `combined`, with twice its timeouts. The E2E-2 gain (26 and 25 of 32 against 21.7 for `combined`) is not
confirmed outside the 32 tasks it was developed on. The row is not rerun and the configuration is not changed
because of it. The merge text says this.

One row each: on E2E-2 the spread of one configuration is about 1.6 tasks of 32 [measured, 8 llama.cpp rows], so
5 against 8 is not a settled difference either; what is settled is that no gain shows.

## The prediction missed by more than 15%: the model was wrong
The prediction scaled `combined`'s 8 by the E2E-2 ratio of the two configurations (25.5 / 21.7). That assumes a gain
measured on the development tasks transfers in proportion. It did not. Recalibrated rule: a change developed on
E2E-2 predicts no gain on other tasks until a second set of tasks, never used for development, shows one (G744).
On E2E-2 itself the frozen configuration is faster, not slower: 237 and 257 turns and 2,716 and 2,892 s against 265
to 296 turns and 3,000 to 3,292 s for `combined` [measured, summaries of the five rows]. The longer wall here is
therefore not a general slowdown of the server's rules.

## Infrastructure
- The harness refused to write the record at the end ("it still contains" the scratch directory above the work
  directory: a tool result named it and the substitutions did not cover it). The score lines are complete (34 of 34
  tasks), but the per-turn record, peak VRAM, tok/s and the row script's own checks (proxy failures, non-200,
  sandbox) are lost for this row. Fixed for later rows: G743.
- Host: load 1.60 at the start, 4.51 at the end, as in the earlier rows (4.4 to 5.1). Two research agents (network),
  one review and short CPU unit tests ran during the row, against the quiet-host rule (G745); with the record lost,
  the row's decode rate cannot be checked.
