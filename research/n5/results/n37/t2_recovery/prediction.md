# T2: one full row with G706 + G707 + G719 (written 2026-11-21 before the run)

Confirmed for T2 by results/n37/t1_recovery/readout.md. Reference rows in the same `free` condition [measured]:
t2_free 24, t2_free2 24, t2_free3 23 of 32 (mean 23.7, sd 0.6); t2_free3: 2,636 s, 31.4 successful tasks/hour.
Change against them: the server binary of this commit (defaults `--truncated-call note`, `--repeat-turn-unedited
hold`, `--tool-result-order client`; `--pre-stop-review` exists and is off) plus `--stagnation-note on`. Variant,
breaker, decoding and box as t2_free3. Row `t2_rec`, 32 tasks, about 45 to 55 min [estimate: 2,636 s plus held turns].

Numerics tier: byte_identical where no rule fires; no kernel, dispatch or VRAM change.

Predicted [estimate, from the T1's two runs on 11 tasks]:
- grep passes (2 of 2 in the T1; 7 of 7 fails before); winner passes (2 of 2 in the T1, cause not isolated);
  template passes with probability one half; undo fails.
- Score 25 of 32, range 24 to 26. Successful tasks per hour 30 to 33 (a held template run costs up to 300 s).
- No turn ends on an untouched tree below the cap. Truncated calls 0 to 1. Stagnation notes on 3 to 5% of requests.
- The 21 tasks outside the T1 set: unchanged outcome, except where the result order `client` changes a prompt
  (unknown share; every changed outcome is listed in the read-out with the rule lines of its task).

Read-out: score, per-task paired comparison with each of the three reference rows, failure classes of every failing
task (voluntary stop after an edit, timeout, ended by a rule), each rule's counters per task, recovery rate,
successful tasks per hour.

Decision rule, fixed now:
- A task that passed in all three reference rows and fails here is rerun alone twice; failing 2 of 2 with a rule's
  line in its log puts that rule back behind its flag.
- Gain claimed only at 26 or more with no repeated loss; 25 is "consistent with a gain", needs a second row before
  any claim; 24 or less is no gain on the score (the mechanisms' own counters are still reported).
- The row also selects the targets of G723's T1: every task that fails here by a voluntary stop after an edit.
