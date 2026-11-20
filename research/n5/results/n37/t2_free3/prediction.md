# T2: the server changes alone (40db3e8c) on the reference prompt, written 2026-11-20 before the run

Why: t2_free2 changed two things against t2_free (the server binary and the prompt without the validator sentence)
and is not confirmed: 24 of 32, intervals and grep fail 3 of 3. Six short runs of those two tasks on the 40db3e8c
binary [measured, research/n5/results/n37/t2_free2/reruns]:

| Prompt | Tool results | intervals | grep |
|---|---|---|---|
| with the validator sentence | client order | pass | pass |
| with the validator sentence | call order (default) | pass | fail |
| without | client order | fail | fail |
| without | call order (default) | fail 3 of 3 | fail 3 of 3 |

So intervals follows the sentence and grep needs both. This row is the one-change arm that should have come first:
variant `run,short,terse,validator,selfcheck,lessons,free` (t2_free's), binary 40db3e8c with its defaults
(`--dup-calls drop`, `--tool-result-order call`, `--repeat-turn-unedited remind`), greedy, thinking off.

Numerics tier: byte_identical (no kernel, dispatch or VRAM change against t2_free2's binary: the same file).

Prediction [estimate from t2_free = 24, the reruns above and t1_batch]:
- 25 of 32, range 24 to 26: t2_free's 24, plus weekdays (2 of 2 at T1 with this prompt and binary), plus undo
  (3 of 3 without the sentence; not yet run with it: counted as half), minus grep (1 of 1 fail in this cell).
- intervals passes. No answer reaches the 4,096-token cap. Wall under 2,700 s; 32 to 36 correct tasks per hour.
- First difference from t2_free at turn 2 or later for every task (same prompt; only result order and the drop differ).

Rule, fixed now: confirmed if 25 or more and no t2_free-passing task other than grep fails in both solo reruns.
grep failing here and in two reruns is recorded as the cost of call-order mapping and decides G700 (a) by a
follow-up pair of grep runs per order, not by this row. 24 or fewer after reruns: the server changes are not a net
gain on this set and stay behind their flags. Flips are rerun alone twice.
