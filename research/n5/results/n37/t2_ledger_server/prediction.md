# T2-B: the server's own requirement list alone, full row (G790 stage 1 part 1b, G801)

Written 2026-11-23 01:45 before the run, commit of this file. Arm B: server 5620d7e0 (binary 6f5158e0),
`--stagnation-note on --repeat-turn-results same --ledger server` (gate off), no rig list; kat-dev-g64s.cbin, window
32,768; variant run,short,terse,validator,selfcheck,lessons,free; 32 e2e2 tasks; task limit 375 s; thinking off.
References (g64s only, G798): g64s_w32 25 of 32; the rig-list rows t2_units 29 and t2_units2 28 (same lists, written
by the rig before the session from every comment and docstring). The server's list differs: it is written inside the
session from the request and the files the model reads before its first edit, and it arrives as a note on a result.

Prediction [estimate, FINAL_SPEC 3.5]: 27 to 29 of 32; wall per task +5 to 15 s against g64s_w32 (one list per read
message before the first edit, 80 s for 11 lists in T1 [measured]); peak VRAM unchanged (<= 3,590 MiB).

Rule (fixed):
- run 1 >= 28: candidate; the repeat runs; both runs >= 28: the server's list reproduces the rig-list gain and becomes
  the product form of G790 (flag default still off until the languages and held-out);
- run 1 = 27: no claim; the repeat runs once and the pair is read as above (both >= 28) or as no claim;
- run 1 <= 26: the server's list does not show the rig-list gain; the cause is read (which tasks lost their list,
  what the list held) before anything else;
- an infra failure voids the run (registered, rerun once). Timeouts are reported with the files' own score (G794 a).

## Read-out 2026-11-23 02:45 (run 1, rc 0, no infra failure) [measured]
| | server list (this row) | rig list t2_units | rig list t2_units2 | g64s_w32 (no list) | predicted |
|---|---|---|---|---|---|
| passed of 32 | **25** | 29 | 28 | 25 | 27 to 29 |
| wall s | 3,102 | | | 2,012 | +5 to 15 s per task |

- Fail here: paginate, grep, movefn, table (timeout), version, logstats, template (timeout).
- Against g64s_w32 (no list): getpath and winner pass here and fail there; movefn and template fail here and pass
  there. Paginate, table, version and logstats fail in both, and the rig's lists made all four pass.
- Lists: 33 written, 250 s in all, none failed or cut [measured, server counters].
- Wall +54% against g64s_w32 (3,102 s against 2,012): far over the prediction (+5 to 15 s per task, i.e. +8 to 24%);
  two timeouts (table, template) take 750 s of it. The wall model for the list writer is wrong; registered.
- **Rule: 25 is at or under 26: the server's list does not show the rig-list gain.** No repeat. Per the rule the
  cause is read first: which requirements the rig's lists held for paginate, table, version and logstats that the
  server's did not, and whether the same lines were in the server's list but placed mid-session (a note on a tool
  result, which T1 found the model does not act on, G801).
