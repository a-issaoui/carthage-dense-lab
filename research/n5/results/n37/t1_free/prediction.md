# T1: the combined arm with the client's permission prompts answered yes (`free`), written 2026-11-20 before the run

Register: FIXES G690 (finding), G689 (the T0 read-out behind it), G685 (rejections are absent from the model's
training). One change against the frozen combined arm (server binary carthage-server-fbe6db2c, breaker `end`):
the variant gains `free` -> `run,short,terse,validator,selfcheck,lessons,free`, which starts the client with
`--permission-mode bypassPermissions` inside the same box (bubblewrap, loopback only, throwaway HOME).

What it measures: how much of the distance to 32 comes from commands refused because no one can answer the
client's approval question in a headless row. It is a separate harness condition: its result is never mixed into
the headline rows, and llama.cpp's 26 was measured under the same refusals.

Evidence (T0, tools/t0_replay.py on the three combined rows [measured]): 62, 50, 60 refusals per row, 11 to 14% of
tool turns; a refused call is followed by another refusal in 24, 18, 22 cases. The four always-failing tasks with
zero refusals (paginate, inventory, wordfreq, version) cannot be touched by this arm and are left out.

15 tasks, about 33 min [estimate from recorded wall times, 1,960 s].

| Group | Tasks | Frozen combined rows (of 3) | Prediction [estimate] |
|---|---|---|---|
| Targets (failing, with refusals) | template, getpath, duration, winner, flatten, undo, roman, logstats | 2, 0, 2, 0, 0, 1, 0, 0: expectation 1.7 of 8 | at least 4 of 8 pass |
| Could be harmed (passing, many refusals) | grep, defaults, config, rle | 3/3 each | 4 of 4 pass |
| Guards (no refusals) | slugify, median, csvreport | 3/3 each | 3 of 3 pass |

Also predicted [estimate]: 0 refusals of the six classes by construction (a non-zero count is a harness finding);
output tokens over the 15 tasks at least 15% below the frozen mean of the same tasks.

Decision rule, fixed now:
- Confirmed for T2 (one full row in this condition): at least 4 of the 8 targets pass, at most 1 of the 4
  could-be-harmed tasks fails, no guard fails. A single failing harmed task or guard is rerun alone twice first.
- Cancelled: 2 or fewer targets pass (inside the frozen expectation), or 2 or more could-be-harmed tasks fail.
- 3 targets: undecided; the 8 targets are rerun once and the two runs are read together (at least 7 of 16).
- Not claimed from this run: a score, or a default. If confirmed, the reading is that rejection handling (G684 R1)
  is worth that many tasks in the standard condition, and R1 is built to recover them there.
