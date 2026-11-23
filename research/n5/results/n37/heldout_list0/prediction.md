# Held-out row with the server's own list in the turn's first user message (G804 configuration)

Written 2026-11-23 before the run. Configuration: kat-dev-g64s.cbin, window 32,768,
carthage-server-list0-ec5525b4 (git 2ce016b4) with `--stagnation-note on --repeat-turn-results same --ledger server`,
variant run,short,terse,validator,selfcheck,lessons,free, task timeout 375 s, thinking off, no rig list.
Preflight: binsearch and intervals (development tasks); the row starts only if both lists are placed.
Only the counts line is read (passed, timeouts, lists placed / not placed); no transcript, task or record content.

References [measured, other configurations]: rig lists 6 of 34 (heldout_units), baseline 5, combined 8, frozen 5.

Rule fixed before the run: 9 or more = the server list's gain shows outside the development tasks; 6 to 8 = no claim;
5 or fewer = no gain shows. The row runs once and is not rerun or tuned on.
Prediction [estimate]: no score forecast (short-reports rule); timeouts expected to stay the main failure class (G792).

## Read-out (run 2026-11-23 07:22:44 to 09:47:27, git 333b4307, server ec5525b4dab9, rc 0) [measured, queue.log]
| | this row | rig lists | baseline | combined | frozen |
|---|---|---|---|---|---|
| passed of 34 | **7** | 6 | 5 | 8 | 5 |
| timeouts | 12 | 14 | 12 | 5 | 10 |

- Lists placed 326 times (every turn's first message across 34 sessions), none unplaced. Preflight: binsearch and
  intervals passed, 8 lists placed.
- Load 3.3 at the start, 6.0 at the end (cause not identified; no build or test of mine ran): timeouts carry that caveat.
- **Result by the rule fixed before the run: 7 of 34, no claim.** The development gain of the server's list (30 and 28
  against 25, 26, 25) does not show on the held-out set; 12 of 27 failures are timeouts. The row is not rerun or tuned on.
