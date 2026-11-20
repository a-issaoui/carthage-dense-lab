# G532 breaker arms: prediction, written before the GPU run (2026-11-19)

Command: stage 7's (`e2e1.py run --engine kat --suite e2e2 --variant run,short,terse --task-timeout 375`, thinking
off) restricted to `--tasks ringbuffer,weekdays,movefn,undo,template,slugify,getpath`, one row per arm in ABC order
(`count`, `end`, `nudge`), the arm passed as `E2E1_SERVER_ARGS="--repeat-turn ARM"` (tools/arms.sh).

## Basis
- Stage 7 rows r1 / r2 [measured, n35/stage7/analysis.json]: ringbuffer T/T (longest identical run 25/24), weekdays
  T/T (18/18), movefn T/P (48/1), undo T/T (18/10), template T/T (no repeat), slugify P/P, getpath P/P (runs of 1).
- What the loops repeat [measured, /var/tmp/carthage-e2e/stage7 transcripts]: an assistant turn of only tool calls,
  no text: 2 or 3 identical parallel Bash calls (ringbuffer 3, weekdays 2, undo 2) or two different greps (movefn),
  every result identical (movefn's two results come back in either order). The commands are verification runs
  (ringbuffer prints `2 4 3 / [2, 3, 4]`; weekdays and undo end in the ValueError the task asks for).
- The timed-out trees scored by the current hidden tests (copies, e2e1.check_hidden) [measured]: ringbuffer 2/2
  pass, weekdays 2/2, undo 2/2, movefn 1/2 (r1's tree fails), template 0/2. The model stops editing once it loops, so
  the tree at the loop's start is the tree at the timeout.

## Per arm [estimate]
| arm | loop tasks flipped (of 5) | why | guards | solved of 7 | wall s |
|---|---|---|---|---|---|
| count | 0 (movefn may pass by client noise, as r2) | stage 7's behaviour; the engine is deterministic | 2/2 | 2-3 | ~2,000 |
| end | ringbuffer, weekdays, undo (+3); movefn only if its loop starts on a passing tree | the 2nd identical answer becomes end_turn, Claude Code finishes, and the tree already passes | 2/2 (no repeat in stage 7) | 5-6 | ~800-1,000 |
| nudge | 2-3 of ringbuffer, weekdays, undo; movefn as end | the reminder before the 3rd identical attempt; the model must act on it (finish or change), which is not certain | 2/2 | 4-6 | ~900-1,400 |

Over the 32 tasks this is +3 to +4 (the G532 row's up to +4) for `end`, +2 to +4 for `nudge`; template (long
exploration, no repeat) cannot flip under any arm.

Repeats detected per loop task: count about stage 7's 9-46; end exactly 1 (the run stops at the first); nudge one
nudge per request from the 3rd identical attempt on, 1-3 if the model reacts.

Reuse [calc]: the reminder (~25 tokens) sits after the last tool result, so a nudged request restores what the count
arm restores, and the request after a nudged one loses at most the snapshot block that held the reminder (R = 512):
the restored share stays within a few points of stage 7's 87%.
