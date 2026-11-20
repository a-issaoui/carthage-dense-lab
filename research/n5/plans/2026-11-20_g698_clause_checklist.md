# G698 (a): a clause list before the first edit, prompt variant `clauses` (2026-11-20)

Register: FIXES G698 (a). Literature: research/n5/plans/2026-11-20_literature_pass_2.md, section F4.
Status: **written, not built, not tested** (a timed GPU queue held the host; no pytest, no tier1.py, no run).
Tier: none (prompt text only: no kernel, dispatch, VRAM or server change).

## 1. T0: which clause each task breaks [measured]

Source: the recorded rows under research/n5/results/n37 (combined r1-r3, t2_free, t1_free, stack arms A and B;
held-out records not opened). Method: the Edit calls of each record replayed on the task's starting files, then the
task's hidden tests run on the result (the six targets end identically in every greedy row unless noted; the one
record whose file was rewritten through Bash was read from the command itself).

| Task | Clause broken, as the text has it | Where the text is | Hidden assertion that fails | What the final code does | Own sentence in the text? |
|---|---|---|---|---|---|
| paginate | "(0 when there are no items)" and "Pages needed for `total` items" | docstring of a second function; its visible test passes | `page_count(n, 3)` for 0, 1, 3, 4, 9, 10: got 1, 1, 2, 2, 4, 4, wanted 0, 1, 1, 2, 3, 4 | only the function named by the failing visible test is edited (6 of 6 rows, 4 turns) | yes for zero; the exact-multiple case follows from "pages needed" and has no words of its own |
| inventory | "Raises KeyError for an unknown item" | docstring of the edited method | removing an unknown item: ValueError raised, KeyError wanted | one test `name not in ... or stock < qty` raises ValueError for both (6 of 6) | yes |
| wordfreq | "n <= 0 gives an empty list" | docstring, and the function is the task | `("a b c", -1)`: got 2 pairs, wanted `[]` | slices with `[:n]`; the model's own probe used n = 0 only, and its last message claims the rule holds (4 of 4) | yes |
| version | "among equally new ones, the first"; "missing parts count as 0"; "newest" itself | docstrings of both functions; the second one's visible test passes | `newest(["1.9", "1.10", "1.2"])`: '1.9'; in two rows `compare("1.0", "1")` not 0 | r1, r2: the second function is untouched (string max). r3, t2_free, arm B: both rewritten, but lengths are compared instead of padding with 0. Arm A: the tie returns the last, not the first | yes, all three |
| winner | "either diagonal"; "None otherwise"; "Raises ValueError when the board is not 3 rows of 3 such characters" | docstring; the visible tests pass before any edit | r1, r3: the empty board gives 'draw'. t2_free: the second diagonal gives None and a short board raises IndexError. r2: no edit at all | three defects, one or two fixed per row; probes print the code's output with no expected value beside it. Passes alone (t1_free, 2 reruns) and in arm B | yes, all three |
| logstats | "the rest of the line is its message", returned "without its surrounding whitespace" | docstring | `first_error`: 'disk full', wanted 'disk  full' | splits on whitespace and joins with one space (7 of 7) | **no**: keeping the inner whitespace is implied by "rest of the line" and "surrounding", never said. Lesson L2 says it outright, is in every one of these prompts, and did not help |

Read-out:
- **No clause is absent from the text.** 5 of 6 are stated in a sentence of their own; logstats is implied only.
  So re-reading can in principle recover 5, and logstats needs the model to choose an input with inner spacing.
- In 5 of 6 the text is a **docstring**, and in 3 (paginate, version, winner) the broken rule sits behind visible
  tests that already pass. The list therefore has to come after the files are read, and cover every documented
  function, not the failing one.
- `selfcheck` was in the prompt of every one of these records and did nothing visible: the five short tasks end
  1 to 3 turns after their first edit, and no reply before the end holds a list of rules (0 of 4 rows for
  paginate, inventory, version, logstats, winner; wordfreq's only list is its closing message).
- wordfreq and winner show the second weakness of a check after the code: the probe's input is chosen by the same
  reading that wrote the code (n = 0 but not n = -1; a "second diagonal" board that is in fact the first), and
  its output is read with no expected value to compare with.

## 2. Design: variant `clauses`

One sentence group appended to the system prompt, like every other text variant (`--variant ...,clauses`):

> Before you edit any file, list every rule that the task statement and the documentation in the code state, for
> every function and not only the one a visible test fails on, each as `input -> result` with one boundary input
> (nothing in it, zero, negative numbers, a tie, exact multiples, each exception type). This list is exempt from
> every limit on text. Each result is the one the specification says, never the one the code gives. After that,
> edit until the code gives every result of the list.

89 words. General: no task, file or function name, no language, no test runner, nothing taken from a hidden test
(the boundary kinds are those of `selfcheck` and lesson L5, both written before this diagnosis, plus "a tie").

Why it is not `selfcheck` again:

| | `selfcheck` (G636) | `clauses` |
|---|---|---|
| When | "Before you finish": after the code, when the visible tests pass and the model is done | before the first edit, after the read |
| Expected value | none: "check each rule with a quick test", so the code's own output is accepted | written first, from the wording, one boundary input per rule |
| Scope | unstated | every documented function, not the one a visible test fails on |
| Asks for execution | yes (the over-testing of G636's rows) | no verb asks for a command or a test file |
| Fit with `terse` | conflicts silently (one short sentence between calls) | says it is the exception |

Literature (pass 2, [reported]): pre-code alignment is the supported side (REA-Coder, Specine, muFiX; PGS: a
property predicted without the code is valid 87% of the time against 63% for the code); tests written after the
code are negative (2501.12793). The earlier design note lists "requirement checklists" under "not supported": that
entry is the post-hoc form (`selfcheck`, 2602.07900) and stays true.

**Replace, do not add.** The T1 arm is the current arm with `selfcheck` swapped for `clauses`
(`clauses,free,lessons,run,short,terse,validator`). Reasons: two "list every rule" instructions at two moments
double the text for one idea; `selfcheck` is inert on all six targets [measured above]; the literature is negative
on its half. Known risk, stated before the run: the one run without `selfcheck` (t1_noselfcheck) lost table and
template, so `selfcheck` may carry something there; template is a guard here for that reason.

Known weak point: it is an instruction, and instruction-only guards are often ignored (pass 2, B). So compliance
is measured, not assumed (section 4), and a run where no list appears says nothing about the mechanism.

## 3. Prediction [estimate unless marked]

Per task, odds that the hidden tests pass in the T1 run:

| Task | Odds | Why not higher |
|---|---|---|
| inventory | 60% | the row "unknown item -> KeyError" is a restatement; the fix is one line |
| winner | 50% | three clauses listed makes "fix one, stop" less likely; already passes alone, and depends on what ran before (G629) |
| paginate | 40% | zero is listed easily; the fix must also be right at exact multiples (a patch for zero alone still fails) |
| version | 40% | three clauses across two functions; in 3 of 5 rows the model already saw both functions and still broke one |
| wordfreq | 35% | the model must pick the negative input, not zero, and the list is not executed |
| logstats | 15% | implied clause; L2 already says it and fails |

Sum 2.4: **2 of 6, range 1 to 3.** Guards: 6 of 6 expected, with a loss term of one flaky guard (template: fail,
pass, pass, pass, pass, fail over six records; base ran 360 s of its 375 s limit in t2_free).

Cost [calc from t2_free]: the 12 tasks took 1,129 s and 25,465 output tokens there, so the run is about 20 min.
The list is about 6 to 10 rows of about 15 tokens: +90 to +150 output tokens per task, +4% to +6% on a
74,636-token row if nothing else moves; the prompt grows by about 130 tokens once, inside the shared prefix.
Whether dropping `selfcheck` gives any of it back is unknown (it is inert on the short tasks). A row above +10%
output with no target fixed is a second reason to cancel.

## 4. T1

One run, greedy, thinking off, the server binary and breaker of the arm it is compared with, same task order:
- Targets: paginate, inventory, wordfreq, version, winner, logstats.
- Guards: slugify, median, csvreport, ringbuffer, base, template.
- Variant: the current arm with `selfcheck` replaced by `clauses`.

Read-out, in this order:
1. Compliance: tasks whose replies before the first Edit hold a list of at least three `->` rows, out of 12
   (from the record's per-turn `text`; the read-out script is not written yet).
2. Targets fixed, each with the clause of section 1 that the new code now meets or still breaks (same replay).
3. Guards, turns and output tokens against the same tasks in t2_free.

Rule, fixed now:
- **Cancel** if no target is fixed in the run, or if a guard regresses twice (a failing guard is rerun alone
  once; two failures count, one does not).
- Confirmed for T2 (one full row) with at least 2 targets fixed and no guard lost twice.
- 1 target fixed: not cancelled, not confirmed; compliance decides (low compliance: the wording is the problem;
  high compliance: go to G698 (b), expected values run by the harness).
- Compliance under 6 of 12 with no target fixed: the result is "ignored", recorded as such, and G698 (a) is
  closed in favour of (b), where the harness, not the prompt, holds the step.

## 5. Tests first, then the code (both written, neither run)

tests/test_e2e1_harness.py:
- `test_g698_clauses_is_a_task_blind_variant_that_adds_only_its_text`: the variant adds one
  `--append-system-prompt` text and no flag, permission or environment change; in the arm only the text differs
  from the `selfcheck` arm; the arm passes the name check on both task sets.
- `test_g698_clauses_text_is_before_the_edit_general_and_asks_for_no_execution`: the properties of section 2
  (before the edit, `input -> result`, the stated exemption from `terse`, no run / check / write / execute /
  verify / assert, no language or runner word, at most 100 words).
- `clauses` joins `TASK_BLIND`, so the existing parametrised hygiene tests (E2E-2 and held-out words, refusal of a
  text that names a task) cover it with no new code.
- One existing assertion narrowed: the real-client test checked every `TASK_BLIND` text in a prompt built from
  its fixed variant list; it now checks those of that list.

research/n5/results/claude_backend/e2e1/e2e1.py: the `CLAUSES` text, its `VARIANTS` entry, its `TASK_BLIND` entry.

## 6. Not verified

- No test was run. The text was checked against the E2E-2 task words with a copy of the harness's matcher
  (0 hits). **Against the held-out words it was not checked** (those files were not opened): seven of its words
  appear in no text that already passes that check (any, documentation, exempt, limit, on, this, tie). The
  hygiene tests decide; a hit means rewording, never an exemption.
- The replay of section 1 covers Edit calls; one version record was read from its Bash rewrite by eye.
- Every number of section 3 is an estimate except the t2_free totals.
