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
