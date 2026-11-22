# Held-out row with the rig's own requirement lists (G790, `run --self-list`)

Run 2026-11-22 20:17:03 to 22:50:17, git 8c089a31, rc 0, no infra failure [measured, queue.log].
Configuration: kat-dev-g64s.cbin, window 32,768, carthage-server-dddba0b6 with `--stagnation-note on
--repeat-turn-results same`, variant run,short,terse,validator,selfcheck,lessons,free, task timeout 375 s, thinking
off, lists written by the rig's unit writer (34 of 34 used, 0 skipped). Preflight on two development tasks passed.
Only result lines and counts were read; no transcript, task or record content.

| | this row | baseline | combined | frozen |
|---|---|---|---|---|
| passed of 34 | **6** | 5 | 8 | 5 |
| timeouts | 14 | 12 | 5 | 10 |
| wall s (task sum) | 8,523 | 7,706 | 5,510 | 7,883 |

[measured; the reference rows are from ../combined and ../heldout_frozen, other configurations]

- List writer: 421 s of the wall over 34 tasks (12 s per task on average) [measured].
- Turns 427; peak VRAM 3,588 MiB (includes the list requests).
- Load average 3.78 at start, 4.75 at the end: research and implementation agents (CPU-light, no builds or tests) ran
  on the host during the row. The row measures task outcomes, not speed; a timeout can still be affected by host
  load, so the timeout count is reported with that caveat.

Rule fixed before the run: 9 or more = a gain shows outside the development tasks (then the same configuration
without lists once); 6 to 8 = no claim; 5 or fewer = no gain shows.
**Result: 6 of 34, no claim.** The development gain of the lists (29 and 28 against 25, 26, 25) is not shown on the
held-out set. 14 of the 28 failures are timeouts: on these tasks most failures are sessions that do not finish in
375 s, which a requirement list cannot fix. Nothing here is tuned on the held-out set and the row is not rerun.
