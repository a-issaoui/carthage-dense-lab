# Stage 7: every E2E-2 task native KAT failed, diagnosed task by task (2026-11-19)

Read-only, CPU-only diagnosis of the 13 tasks that failed in at least one of the two native rows
(`e2e2_native_kat_r1.json`, `r2.json`; transcripts in `/var/tmp/carthage-e2e/stage7/r{1,2}.a1/raw_turns.jsonl`).
The fixes proposed here are general mechanisms. None is tuned to these tasks, and no lesson names a task, file or
function from the 32.

Method [measured]:
- Hidden tests rerun on a scratch copy of each final tree. The copy is built as `check_hidden` builds it
  (`regular_copy`, then `restored`) and run with e2e1's `STRICT_RUNNER` in `python3 -I -B`, boxed by bwrap without
  network. On every completed task it gives the same verdict as the scorer. Timeouts are never scored by the harness;
  their trees were scored here.
- Each reference solution was run the same way on the shipped files: 13 of 13 pass.
- Every row's turns were rendered from the raw request and response frames. Runs of identical consecutive turns were
  found by comparing the tool calls.
- Native r1 was compared with the llama.cpp kat_off row (`n34/qa/e2e2_kat_off.json`) turn by turn.

Key facts:
1. **3 timeouts are already-correct trees.** The final trees of ringbuffer (r1, r2), weekdays (r1, r2) and undo
   (r1, r2) pass every hidden test. The model wrote a correct solution in turns 2-6, then reran the same check until
   the 375 s cut. Ending the run there would have scored a pass.
2. **Our client's permission filter causes 2 loops.**
   - `ALLOWED` in e2e1.py has no `git log` or `git show` and does not match `git -C <dir> ...`.
   - config r2 and logstats r2 start by searching the git history for an earlier implementation. They get "This
     command requires approval" and resend the same denied calls 36 and 43 times without editing anything.
3. **Claude Code's Bash validator costs turns.**
   - It rejects any `python3 -c` with a newline followed by `#` ("Newline followed by # inside a quoted argument"), and
     heredocs that contain `{` next to a quote.
   - Turns lost: 8 of template's 30, 5 of undo's 33, 4 of winner's 16.
   - These rows ran with the variant `run,short,terse`, so the G390 `hint` sentence that states this rule was not
     included.
4. **6 wrong answers have the same shape.** The model stops once the visible tests, or its own one-example check,
   pass. A docstring clause that no visible test covers is left unimplemented.
5. **The llama.cpp row takes another path from turn 0** on 12 of the 13 tasks (on version, from the edit at turn 2).
   No single early decision explains the gap. The difference is behaviour after a correct edit: llama.cpp ends the
   turn after one check, while native repeats the check (see G627, numerics amplified by greedy decoding).

## Per-task table

Outcome: wall s / turns. "run N" = longest run of identical consecutive turns.

| task | r1 | r2 | failure point | cause (general category) | lever (general) | llama.cpp /8; where kat_off differs | conf. |
|---|---|---|---|---|---|---|---|
| ringbuffer | timeout 375 / 31 (run 25) | timeout 375 / 30 (run 24) | Final tree passes 4/4 hidden tests. Correct edit at turn 3; from turn 6 the same `python3 -c` check (3 identical parallel calls per turn) gets the same passing output and the model never ends the turn. | Loop on an unchanged command result, after a correct solution. | Repeat-turn breaker, **end** action (a nudge also works). | 8. kat_off edits at turn 1 and ends after one check (4 turns). | high |
| weekdays | timeout 375 / 22 (run 18) | timeout 375 / 22 (run 18) | Final tree passes 3/3. From turn 3 it reruns a check whose last call deliberately raises the expected ValueError, so the command exits 1; it treats exit 1 as a failure and repeats. | Loop on an unchanged command result: its own deliberate exception read as a failure. | Breaker **end**. General lesson L4. | 8. kat_off: one check, then the end. | high |
| undo | timeout 375 / 33 (run 18) | timeout 375 / 23 (run 10) | Final tree passes 4/4. r1: its own assert script carries a wrong expectation (it asserts the text after undoing a delete is the text from two steps earlier). Unable to reconcile that with the correct output, it reruns the same debug command whose last call is a deliberate `delete(-1)` that exits 1. r2: the same heredoc debug script 10 times. | Loop on an unchanged command result, after a correct solution; the self-check itself is wrong. | Breaker **end**. Lesson L4. | 4. kat_off: 14 turns, then the end. | high |
| movefn | timeout 375 / 53 (run 48) | pass 60 / 8 | Tree unchanged: nothing moved. From turn 4 the same two `grep` calls get the same output, 48 times. r2 reads the files and edits at turn 3. The rows part at turn 2 through client noise (`cat` against `ls` plus Read). | Loop on an unchanged command result, without acting (gathering information forever). | Breaker **nudge** (end would score a fail). Seeded sampling also breaks the fixed point. | 8. kat_off reads all four files, then edits. | high |
| config | pass 100 / 12 | timeout 375 / 44 (run 36) | Tree unchanged (stub). r2 searches the git history: `git -C ... log/show/diff` and `git fsck` are denied ("requires approval"), and from turn 8 the same three calls (`git fsck --unreachable`, `git reflog`, `git show <tree>`) repeat. | Loop on an unchanged (denied) command result. | Stack fix: an explicit permission or denial policy (allow read-only git including `-C`, or a denial that says it is final). Plus breaker **nudge**. | 5. kat_off times out too; r1 survives the denials and implements. | high |
| logstats | wrong 154 / 16 | timeout 375 / 47 (run 43) | r1: `test_counts` gets `'disk full'` where `'disk  full'` is expected. The spec says "the rest of the line is its message" and the first error is that message "without its surrounding whitespace"; the edit does `" ".join(parts[3:])`. r2: the same git-history denial loop as config, never edits. | r1: misread the specification (normalised text the spec says to keep). r2: loop on a denied command. | r1: lesson L2. r2: the stack fix and the breaker nudge, which can only bring it to r1's wrong answer. | 0 (0 of 18 rows of both models). kat_off makes the same whitespace collapse. | medium (r1), high (r2) |
| template | timeout 375 / 30 (run 1) | timeout 375 / 30 (run 1) | Final tree fails `test_stray_braces`: `"{}"` gives `}` instead of ValueError, because the turn-1 edit added a branch that maps `{}` to `}`. The model found that at turn 26 and was sending the corrected edit at turn 29 when it was cut. 8 of 30 turns were rejected by the Bash validator. | Timeout while still progressing (a wrong first edit, slow character-level debugging, turns lost to validator rejections). | Stack fix: the validator rule stated, or multi-line checks written to a file. Larger budget only as a second choice. | 6. kat_off writes a regex-free scanner that passes in 10 turns. | medium |
| table | wrong 223 / 19 | wrong 223 / 19 | `test_alignment`: an all-integer first column is left-aligned. The edit hard-codes `if c == 0: col_right.append(False)`. The rule line was then tuned to the example (`'+'.join('-' * (w + 1))`, not the spec's `'-+-'.join('-' * w)`); it matches only for 2 columns. | Wrong edit despite a correct plan (an invented special case, and constants tuned to the example). | Lesson L3. Seeded sampling or the search loop only with tests derived from the spec (the example alone passes). | 6. kat_off applies the integer rule to every column. | medium |
| version | wrong 40 / 5 | wrong 39 / 5 | r1: `test_invalid` (`'-1'` accepted, because `int()` takes a sign and spaces) and `test_newest` (`max()` on strings is left in place). r2 also `test_compare` (`'1.0'` against `'1'` falls back to string comparison when the lengths differ). | Misread the specification: one function fixed, the second function's docstring and the validation clause unchecked; it stopped when the visible tests passed. | Lessons L1 and L5. | 2. kat_off is the same up to the edit (turn 2), which covers more clauses. | low |
| winner | wrong 141 / 16 | wrong 141 / 16 | `test_draw_and_unfinished` (an empty board gives 'draw': `"." not in board` tests the list, not the cells) and `test_invalid` (no validation; IndexError). Only the anti-diagonal was fixed. | Misread the specification: stopped after the first bug of several. | Lesson L1. Breaker n/a. | 1. | low |
| paginate | wrong 23 / 4 | wrong 23 / 4 | `test_count`: `page_count(0, 3)` gives 1, not 0. Only `paginate`'s offset was fixed. The second function's bug is invisible to the visible test (10 items at 3 a page passes by coincidence). | Misread the specification: stopped when the visible tests passed; the other function's docstring unchecked. | Lesson L1 (edge values L5). | 1. | medium |
| inventory | wrong 36 / 6 | wrong 38 / 6 | `test_errors_leave_stock`: removing an unknown item raises ValueError, where the docstring says KeyError (the edit uses `.get(name, 0) < qty`). | Misread the specification (one stated exception folded into another). | Lesson L1. | 1. kat_off makes the same mistake. | medium |
| wordfreq | wrong 33 / 5 | wrong 33 / 5 | `t("a b c", -1)` gives 2 pairs, not `[]`: the slice `[:n]` with a negative n. It checked n=0 only. | Misread the specification (an edge clause, "n <= 0", tested at one point only). | Lesson L5. | 3. | medium |

### Fairness check (logstats first)
- **logstats is fair but under-signposted.** The requirement follows from two phrases: "the rest of the line is its
  message", and the message is returned "without its surrounding whitespace" (only surrounding whitespace is
  stripped). The only example has single spaces, so nothing shows that inner runs of whitespace are kept. The
  reference (`split(None, 3)`, then `.strip()`) passes on the stated rule, not by luck. It fails in 18 of 18 rows of
  both models, so it measures one reading of one phrase. Recommendation: keep the task, but count it as a known
  0-of-n task when rows are compared, or add an example with inner double spaces in a new suite version (that
  changes `SUITE_SHA256`).
- **The other 12 tasks are fair.** Every failing assertion checks a clause written in the prompt's docstring: KeyError
  for an unknown item, `n <= 0`, 0 pages for 0 items, `"{}"` listed among the errors, "either diagonal" and "full",
  the integer-column rule, and `'-1'` listed as invalid. Each reference passes by the stated rule.
- **The visible tests are weak on 4 tasks:** paginate, version, winner, inventory. That is intended (the suite's
  "a bug no visible test shows" design), so a search loop judged only by the shipped tests cannot separate a right
  candidate from a wrong one on these tasks.

### General lessons (lessons file, G533). None names a task.
- L1: When asked to make code match its docstrings, check every function and every clause (each return case, each
  exception type) against the code after the visible tests pass. Visible tests cover only part of the contract, and
  one function can have several bugs.
- L2: Keep the text the specification says to keep. Strip or normalise only what it says to strip; collapsing inner
  whitespace with `split()` and a join changes the data.
- L3: Implement each rule as written. When your output differs from an example, find the clause you broke instead of
  adjusting constants until that one example matches, and never add a special case the specification does not name.
- L4: A check that deliberately triggers an exception exits non-zero. Catch it in the check and print the outcome. If
  the same command gives the same result twice, the next step is an edit or the final answer, never the same command.
- L5: Test boundary inputs for every stated range: zero, negative values, empty input, exact multiples.

## Summary

### Per-category count
| category | failures (task x row) | tasks | general mechanism |
|---|---|---|---|
| Loop on an unchanged command result, with a correct tree already written | 6 (ringbuffer x2, weekdays x2, undo x2) | 3 | Repeat-turn breaker, end action (G532) |
| Loop on an unchanged or denied result, nothing done | 3 (movefn r1, config r2, logstats r2) | 3 | Breaker, nudge action; for the denied calls, a stack fix to the permission and denial policy |
| Misread the specification / stopped when the visible tests passed | 11 (paginate x2, inventory x2, wordfreq x2, version x2, winner x2, logstats r1) | 6 | General lessons L1, L2, L5 (G533); a stack-side self-check prompt (G378 'verify') |
| Wrong edit despite a correct plan | 2 (table x2) | 1 | Lesson L3; seeded sampling with spec-derived checks |
| Timeout while still progressing (turns lost to the tool validator) | 2 (template x2) | 1 | Stack fix: state the Bash validator rule (G390 'hint') or write checks to a file; budget second |
| Tool-call format / knowledge gap | 0 | 0 | none |

24 task-row failures: 12 in r1 and 12 in r2.

### What each lever plausibly recovers (tasks of 32, estimates)
- **Repeat-turn breaker, end:** +3 (ringbuffer, weekdays, undo). High confidence: the trees already pass.
- **Breaker, nudge** (it covers end's 3 too): +2 more (movefn, config each failed one row). logstats r2 can only
  become r1's wrong answer.
- **Stack fix to the permission and denial policy, and the validator rule stated:** config and logstats r2 overlap
  with the nudge; template +1 (medium).
- **General lessons L1-L5:** +2 to +3 of the 7 spec-reading and wrong-edit tasks (paginate, inventory and wordfreq are
  one missed clause each; table is medium; version, winner and logstats are low).
- **Seeded sampling:** no separate gain on its own. As a loop breaker it overlaps with the breaker, and on
  table/version it helps only with spec-derived checks.
- **Search loop judged by the shipped tests:** about 0. On every wrong-answer task the shipped tests or the docstring
  example already pass.
- **Larger time budget:** template at most. Every other timeout was a loop, not progress.

Breaker plus stack fix: 20 -> about 25-26 [estimate], llama.cpp's level. Adding the lessons: 27-29 [estimate].

### Likely model limits at greedy decoding
- **version** (llama.cpp 2/8), **winner** (1/8) and **logstats** (0/18 of both models) need several unstated-by-test
  clauses, or one fine reading, which neither model gets reliably. Lessons may move them, but this is the least
  certain group.
- **paginate** and **inventory** (llama.cpp 1/8 each) are one clause each, so they are better lesson candidates.
