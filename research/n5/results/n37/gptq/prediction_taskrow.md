# The task row of the group-64 file (G742) at the 32,768 window (G626 a), written 2026-11-21 21:00 before the run

One row of E2E-2 (32 tasks), variant run,short,terse,validator,selfcheck,lessons,free, `--stagnation-note on`, greedy,
thinking off: the reference configuration of t2_rec (26 of 32) and t2_rec2 (25 of 32) on kat-dev.cbin.
Changed against them: the model file (kat-dev-g64s.cbin), the window (32,768 against 24,576; the GPU check showed
identical tokens and equal decode at equal context [measured]) and the server binary (today's build, sha256
bdd3c995..., with G731 and G735 off by default; the references ran dce3c56f). Three changes in one row: it can show
harm, it cannot attribute a gain.

Predicted [estimate]: 24 to 27 of 32; wall 45 to 52 min; peak VRAM at or under 3,590 MiB; no infra failure.
Two identical reference rows differ by one task and 12 of 32 tasks take different paths, so one row decides only this:
- 24 or more, rc 0, no infra failure: the group-64 file and the 32,768 window are the final configuration.
- 22 or 23: one more row; final if the two rows' mean is 24 or more.
- 21 or fewer, or an infra failure tied to the file or the window: kat-dev.cbin and 24,576 stay; the result is kept.
A gain is not claimed from this row whatever it scores.

## Read-out 2026-11-21 21:50 (row g64s_w32, rc 0, no infra failure) [measured]
| | g64s_w32 | t2_rec | t2_rec2 | predicted |
|---|---|---|---|---|
| passed of 32 | 25 | 26 | 25 | 24 to 27 |
| timeouts | 0 | 0 | 1 | none written |
| wall s | 2,012 | 2,716 | 2,892 | 2,700 to 3,120 |
| turns | 187 | 237 | 257 | none written |
| output tokens | 44,850 | 60,777 | 64,297 | none written |
| peak VRAM MiB | 3,586 | 3,586 | 3,588 | at or under 3,590 |

Rule: 24 or more, rc 0, no infra failure: kat-dev-g64s.cbin and the 32,768 window are the final configuration.
No gain is claimed: the score is inside the two references.
- Fail here: getpath, grep, logstats, paginate, table, version, winner. logstats, paginate and version fail in all
  three rows. getpath, grep, table and winner pass in both references and fail here; inventory, undo and wordfreq
  fail in both references and pass here. One row cannot separate file, window and binary, nor path from cause.
- Wall prediction missed by 25% (2,012 s against 2,700 at the low end): the model was "same paths as the references";
  the row took 187 turns and 44,850 output tokens, 21 to 30% fewer than the references, and wall follows tokens. The
  different file generates different text, so paths differ; a wall prediction for a new model file has no basis in
  the old file's rows. Not a speed claim: tokens per second were not compared here.
- Wall per output token [calc from the measured rows]: 44.87 ms here, 44.69 and 44.97 ms in the references: equal
  within 0.6%. End to end (prompt processing and tool time included), so it supports "fewer tokens, not faster
  inference" and nothing finer; it is not a same-token decode comparison.
