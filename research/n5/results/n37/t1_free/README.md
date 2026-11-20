# T1 read-out: the combined arm with the client's permission prompts answered yes (`free`), 2026-11-20

Prediction and rule: prediction.md (written before the run). Server carthage-server-fbe6db2c, breaker `end`, greedy,
thinking off, variant `free,lessons,run,selfcheck,short,terse,validator`, 15 tasks, one run. All [measured].

| Group | Result | Frozen combined rows, same tasks | Predicted |
|---|---|---|---|
| Targets | 6 of 8: roman, flatten, duration, winner, getpath, template pass; undo times out, logstats fails 1 of 4 hidden tests | 1.7 of 8 expected (2, 0, 2, 0, 0, 1, 0, 0 of 3) | at least 4 |
| Could be harmed | 4 of 4: grep, defaults, config, rle | 3/3 each | 4 of 4 |
| Guards | 3 of 3: slugify, median, csvreport | 3/3 each | 3 of 3 |
| All 15 | 13 | 9, 8, 9 | - |
| Refusals (tools/t0_replay.py) | 0 | about 45 on these tasks | 0 |
| Output tokens | 36,560 | 40,783, 47,136, 43,752 (mean 43,890): -16.7% | at least -15% |
| Wall | 1,619 s | 1,802, 2,103, 1,994 s | about 1,960 s |
| Tool turns | 135 | 153, 169, 180 | - |
| Peak VRAM | 3,588 MiB | same | - |

**Verdict by the rule: confirmed for T2** (6 targets against at least 4; no harmed task or guard fails).

Reading, limited to what one run of 15 tasks supports: with no refused commands, four tasks that failed in all
three combined rows pass (roman, flatten, winner, getpath). Refusals are a cause of failure, not only a cost.
Not shown: a score (the full row decides), the same effect on llama.cpp (its 26 was measured with refusals; a row
in this condition is needed before any comparison in it), or that the standard condition can recover the same
tasks through rejection handling (G684 R1).
