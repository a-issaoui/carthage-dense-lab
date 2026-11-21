# Plan: two identical runs see the same text (G740, group 5), with the edit signal (G735, group 4) and the
# end after an edit (G731). Draft 2026-11-21 09:00.

## T0 [measured]: where t2_rec and t2_rec2 (same binary, flags, tasks, order) first differ
Full requests from raw_turns.jsonl, call ids and the client's billing suffix and metadata normalised (the server
drops the billing line and renders neither metadata nor ids):
- 20 of 32 tasks: every request byte-identical, so every answer identical. No case of an identical request with a
  different answer: the engine is deterministic; the divergence is all in the client's text.
- 12 of 32 diverge, first at:
  - the time of `..` in `ls -la` (5: config, duration, ringbuffer, validate, template). `..` of /tmp/w is the box's
    /tmp, a fresh tmpfs: its mtime is the box's start time. template is the one task whose outcome changed (pass,
    then a timeout).
  - the order of parallel tool results (6: slugify, movefn, weekdays, extract, base, defaults): Claude Code returns
    them in completion order, and `--tool-result-order client` (the default since G700 a) keeps it.
  - a test duration (1: version, "Ran 2 tests in 0.000s" against "0.001s").
- The client writes no "file was modified" reminder in any recorded request (0 hits): after a shell edit, the server
  sees nothing but the command text and its output.

## Changes
1. Harness (instrument, no server change): inside the box, TMPDIR points at a subdirectory made before the start,
   then /tmp gets REPO_TIME last (`touch -h -d @REPO_TIME /tmp`), so the client's per-command files no longer move it.
   Removes the first divergence of 5 tasks [calc]; edited files keep real mtimes (the frozen-clock half, below).
2. Frozen clock for the Bash tool only (planned, not in this change): libfaketime is not packaged here; built from
   source and preloaded through a SHELL wrapper, so `ls -l` after an edit and test durations are fixed while the
   client's own timers are untouched. Removes the duration divergence and the post-edit mtimes [to be measured].
3. Result order: a deterministic order is `--tool-result-order call`; G700 a measured grep 7 of 7 failing in call
   order under the old reference prompt. Decided by a T1 under the current configuration (6 order tasks + grep),
   after the held-out row. Not changed before.
4. Edit signal (G735): the server cannot hash files (it sees requests only, and in deployment runs elsewhere). The
   harness hashes the editable files after every tool result: the ground truth per turn. Server-side candidates are
   scored against it at T0 (precision and recall of "an edit happened"), e.g. a successful non-read-only call after a
   failed edit call. Regression cases fixed now: a shell-only rewrite counts, a failed Edit does not, an identical
   rewrite does not.
5. G731: after an edit, the first identical answer gets the reminder and the turn continues; the second identical
   one ends it (same shape as G719, bounded by count: the server does not know the client's time limit).

## Order
Held-out row first on the current instrument (it is the one that measured 26 and 25). Changes 1, 4 (harness part)
and 5 in a worktree while it runs; their T1 after it, with a new reference row on the new instrument.
