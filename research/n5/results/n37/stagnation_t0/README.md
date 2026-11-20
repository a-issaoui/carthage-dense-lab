# T0 replay: state-aware stagnation against "the whole answer repeats", 2026-11-20

Offline, CPU only. Script `stagnation.py` (stdlib, run from the repository root), full output `stagnation.txt`.
Every number below is **[measured]** on the row records unless labelled otherwise. Held-out paths were never opened.

## Data

17 E2E-2 row records under `research/n5/results/n37/` (the fake-engine dry run `stack/dryrun_fake_e2e2_16` is skipped;
no `t1_batch` directory exists on this tree): 223 task runs (74 failing, 149 passing), 2,018 answers, 3,380 tool calls
with a recorded result (Bash 2,838, Read 275, Edit 267).

| Row | Tasks | Pass | Stagnant calls | Runs with one (fail/pass) |
|---|---|---|---|---|
| combined/e2e2_combined_r1, r2, r3 | 32 each | 22, 21, 22 | 15, 22, 81 | 4/3, 4/5, 4/5 |
| combined/preflight_slugify | 1 | 1 | 1 | 0/1 |
| stack/e2e2_armA, armB | 16 each | 7, 9 | 50, 16 | 3/2, 2/2 |
| t1_free | 15 | 13 | 13 | 1/2 |
| t1_g640/g640_a, g640_b | 7, 1 | 5, 0 | 10, 4 | 2/1, 1/0 |
| t1_g695/g695_a, g695_end, g695_remind, g695_remind_r2 | 7, 3, 3, 3 | 6, 0, 1, 1 | 13, 2, 17, 14 | 1/1, 1/0, 2/1, 2/1 |
| t1_noselfcheck | 13 | 9 | 9 | 3/2 |
| t2_free, reruns/rerun1, rerun2 | 32, 5, 5 | 24, 4, 4 | 4, 0, 0 | 1/2, 0/0, 0/0 |

What a record holds per result: `is_error` and `content` only. `content` is the first 300 characters plus
`...(+N chars)`, so the length is known and the text past 300 is not. No call id, no hash.

## Definitions (the script's docstring is the reference)

- **Call key**: tool + arguments as sorted JSON, minus Bash's `description` (a label, never executed).
- **State change**: a successful Edit/Write/MultiEdit/NotebookEdit, or a Bash command the client did not reject that
  matches the write rule: any `>` left after removing `2>&1` and `/dev/null` redirections, `tee`, `sed -i`,
  `rm mv cp mkdir touch chmod ln dd patch tar pip npm make`, the writing git subcommands, `open(..., 'w'/'a'/'x')`,
  `.write(`, `os.remove/rename/...`, `shutil.`. Conservative: a `>` inside Python code counts as a write, so
  stagnation is under-called, never over-called. 401 state changes (Edit 253, Bash 148).
- **Stagnant call**: same call key, same normalised result, same state epoch as an earlier call of the conversation.
  `n` = occurrence number by calls; `na` = by answers (one answer holding a call four times is `na` 1, `n` 4).
  Thresholds use `na`: the model reacts once per answer, and `--dup-calls drop` now serves one copy.
- **Normalisation**: durations, hex addresses, temp paths, clock times, dates. The rules altered 264 results and
  changed **0** verdicts (271 stagnant calls with and without them): on these tasks raw equality is enough. They stay
  as a guard for test runners that print timings past the 300-character cut, which the records cannot show.
- **Result class** (exclusive): rejected by the client > failing (`is_error`, "Exit code", traceback, `FAILED (`) >
  read > run.
- **Pairing a result with its call**: the client does not send results in call order (G700 a). A call and a result
  are paired by co-occurrence over all rows; the rest by position. 117 messages come out in another order than
  recorded; 7 of the 271 stagnant calls remain paired by position only.

## 1. Counts

271 of 3,380 calls are stagnant (8.0%): 212 in failing runs, 59 in passing runs. Runs with at least one: 31 of 74
failing (42%), 28 of 149 passing (19%).

| Occurrence n | 2 | 3 | 4 | 5 | 6 | 7 | 8 to 37 |
|---|---|---|---|---|---|---|---|
| failing runs | 70 | 27 | 14 | 11 | 6 | 5 | 79 |
| passing runs | 47 | 4 | 3 | 3 | 1 | 1 | 0 |

Streaks by final length: 86 stop at 2 (43 failing, 43 passing), 14 at 3, 13 between 4 and 9, 4 reach 17 to 37 (undo and
weekdays, all failing).

| Where the previous occurrence is | Calls |
|---|---|
| the same answer (a duplicated call, G695 a) | 80 |
| the next answer, adjacent | 53 |
| the next answer, other calls in between | 57 |
| a later answer | 81 |

| Class | Failing runs | Passing runs |
|---|---|---|
| read | 14 | 16 |
| test / run command | 101 | 24 |
| failing command | 91 | 5 |
| client-rejected (approval 9, multiple operations 9, brace quote 2) | 6 | 14 |

Passing tasks with stagnation in most runs: slugify 9 of 9 runs and rle 5 of 5 (the model reads the same file again
in its second answer, then edits), grep 3 of 5 (three rejected calls resent once).

## 2. Detectors on the same data

| Detector | Fires, failing runs | Fires, passing runs | Failing runs covered (of 74) | Passing runs touched (of 149) |
|---|---|---|---|---|
| (a) whole answer equals the previous one (G695) | 39 answers | 4 answers | 20 | 2 |
| (b) tool + arguments seen before | 293 calls | 174 calls | 55 | 81 |
| (c) state-aware, first repeat (na >= 2) | 212 calls | 59 calls | 31 | 27 (28 with in-answer copies) |
| (c) at na >= 3 | | | 13 | 4 |

- (a) is the most precise: its 2 passing runs are flatten in the two reminder rows, where the reminder was followed by
  an edit. All 26 repeated answers whose calls are recorded are also stagnant under (c).
- (b) is unusable alone: it touches 54% of passing runs. 115 of its 174 passing-run fires are not stagnant: 114 come
  after a state change (verification the run used), 1 has a new result.
- (c) adds 15 failing runs that (a) never sees, and 26 passing runs. 4 failing runs are seen by (a) only (the
  repeated answer's results are not in the record: the run ended there).
- 39 of 74 failing runs trigger no detector (inventory 6, paginate 6, version 6, wordfreq 6, winner 4, ...): they are
  not loops and no loop rule helps them.

Harm proxy for (c) in passing runs, the 59 fires read one by one (list in `stagnation.txt`):
- 0 of 59 carried information the run still needed: by definition the same text was already in the prompt and
  nothing had changed; 14 were client rejections that never executed. Serving the earlier result in place of the call
  would have changed nothing the model saw.
- Ending the run at that point is another matter: 23 of the 27 passing runs make a state change after their first
  na = 2 point. A stop at the first repeat would probably have broken them.

## 3. Trigger point k (the k-th answer holding the same stagnant call)

| k | Runs reaching it, failing / passing | Output tokens after it in failing runs | Server wall after it | Passing runs with a later state change |
|---|---|---|---|---|
| 2 | 31 / 27 | 69,608 (28.8% of all failing-run tokens) | 3,467 s (31.8%) | 23 |
| 3 | 13 / 4 | 31,975 (13.2%) | 1,682 s (15.4%) | 4 |
| 4 | 4 / 1 | 10,619 (4.4%) | 609 s | 1 |
| 5 | 2 / 1 | 7,219 | 438 s | 1 |
| 6 | 2 / 1 | 6,685 | 410 s | 1 |
| 8 | 2 / 0 | 5,617 (2.3%) | 349 s | 0 |

Reference: the 74 failing runs spent 241,583 output tokens and 10,892 s of server wall. The "after" columns are a
ceiling, not a saving: they assume the run ends at that point.

By consecutive fully stagnant answers (every call of the answer stagnant), r in a row:

| r | Failing / passing runs | Passing runs with a later state change | Tokens after it in failing runs |
|---|---|---|---|
| 1 | 21 / 6 | 2 | 48,605 |
| 2 | 10 / 2 | 2 (flatten, both reminder rows) | 27,996 |
| 3 | 2 / 0 | 0 | 8,010 (3.3%) |

What the model does next with **no note**, by the highest na in the request:

| na | Failing runs: same answer again / total | Passing runs: same answer again / total |
|---|---|---|
| 2 | 12 / 51 | 2 / 34 (16 edit, 14 different calls) |
| 3 | 6 / 16 | 0 / 4 |
| 4 or more | 16 / 46 | 0 / 4 |

Reading:
- **First note.** k = 2 and k = 3 are not separable on harm: the records show exposure (27 against 4 passing runs),
  not what a note does to a passing run. At k = 2 the model already moves on unaided in 76% of failing-run requests
  and 94% of passing-run ones, so a note there mostly lands where it is not needed; from k = 3 the same-answer rate
  is 35 to 38%. The ceiling halves between 2 and 3 (28.8% to 13.2% of failing-run tokens).
- **Hard stop.** Not supported by the data. By na, a passing run (defaults, stack/armB) reaches 7 and changes state
  afterwards; only k = 8 touches no passing run, with 2 failing runs and 2.3% of the tokens. By r, r = 3 touches no
  passing run but rests on 2 failing runs. The rows are also censored: 14 of 17 ran the G695 `end` rule, which cut
  every whole-answer loop at its second answer (17 end notices), so long loops are missing from the data by
  construction.

## 4. After the server's reminder (the only intervention in the data)

The reminder is appended to the prompt by the server and is **not in the record**. Reconstructed as: rows of server
46caae7d without `--repeat-turn-unedited end`, an answer equal to the previous one, served, no earlier successful
edit. The kept stderr tails agree (1 + 4 + 4 "spared" lines), and so does `t1_g695/README.md`.

9 reminders in 3 rows. The next answer:

| Next answer | Count | Where |
|---|---|---|
| edit | 2 | flatten, both rows (pass) |
| different calls | 3 | flatten, both rows (pass); weekdays (fail) |
| calls, some the same | 1 | winner (fail) |
| the same answer a third time, ended by the server | 3 | roman twice, winner once (fail) |

6 of 9 changed the answer, 3 of 9 did not. Honest size: 4 tasks; the two reminder rows are one greedy configuration
run twice, so flatten's 4 followed reminders are 2 trajectories seen twice. There is no unreminded control at the same
point (the `end` rows stop there). The reminder text is also not the proposed note: it is a block at the tail of the
prompt, not text inside the repeated result. This says a text intervention can redirect one task (flatten) and fails
on another (roman, G701); it does not size the effect.

## 5. Recovery rate

Failed operation: a call whose result is a client rejection or a failure. Every one of the 753 is recoverable in the
sense that an answer follows it (a call with no recorded result is not a call event). Three readings:
- next try: the first later call of the same intent succeeds (intent = tool + first program for Bash, file for Read/Edit);
- strict: any later call of the same intent succeeds;
- loose: strict, or a successful edit follows and the task passes.

| Class | Failed | Next try | Strict | Loose | Stagnant repeats among them |
|---|---|---|---|---|---|
| all | 753 | 318 (42%) | 522 (69%) | 541 (72%) | 116 |
| exit code / failing | 439 | 181 (41%) | 299 (68%) | 303 (69%) | 96 |
| tool-use error | 14 | 2 (14%) | 2 (14%) | 2 (14%) | 0 |
| rejected: newline in quotes | 164 | 103 (63%) | 149 (91%) | 149 (91%) | 0 |
| rejected: multiple operations | 44 | 6 (14%) | 25 (57%) | 30 (68%) | 9 |
| rejected: approval | 42 | 14 (33%) | 29 (69%) | 32 (76%) | 9 |
| rejected: brace quote | 36 | 6 (17%) | 8 (22%) | 15 (42%) | 2 |
| rejected: redirection | 12 | 6 (50%) | 10 (83%) | 10 (83%) | 0 |
| rejected: blocked path | 2 | 0 | 0 | 0 | 0 |

Per row (strict): combined r1 81%, r2 70%, r3 76%; stack armA 58%, armB 68%; t1_free 87%; g640_a 33%; g640_b 0%;
g695_a 24%; g695_end 71%; g695_remind 62% (loose 100%); g695_remind_r2 81% (loose 100%); t1_noselfcheck 72%;
t2_free 80%; reruns 43% each.

Limits of the definition:
- "Same intent" is the first program: any later successful `python3` counts as recovering a failed `python3`. Strict
  is therefore an upper reading, next try a lower one.
- A test run that exits 1 because the code is still wrong is counted as a failed operation; that is a diagnosis, not
  an operation that failed.
- Failures printed past the 300-character cut with exit 0 are missed.
- Rows of 1 to 7 tasks give rates on 7 to 21 failures.

## 6. Data gaps (G705)

- **The cut.** 719 of 3,380 results are cut at 300 characters (21%). 70 of the 271 stagnant verdicts (26%; 64 in
  failing runs, 6 in passing) rest on equal first 300 characters and equal length only: 57 failing commands (traceback
  tails) and 13 reads.
- **No call id.** 2,505 of 3,380 calls sit in a message of several different results. Co-occurrence pairs 825 of them;
  1,680 stay paired by position. For the stagnant set only 7 are by position; 5 "new result without a state change"
  cases are visible mispairings.
- Ambiguous for either reason: 75 of 271; certain: 196.
- **Server-side prompt additions are not recorded**: the G695 reminder had to be reconstructed. A note inside a tool
  result would be invisible in the same way.
- 12 conversations end on calls with no result.

What the harness must record before a T1 of this rule: per tool result the `tool_use_id` and a sha256 of the full
content (G705 items 1 and 2), and per request the list of server interventions (kind, target call, level).

## 7. Delivery: a note inside the repeated result

With the note attached from the first repeat (na >= 2), on these records:
- 155 of 2,018 requests carry a note (7.7%): 113 in failing runs, 42 in passing runs; 191 results annotated.
- By highest level in the request: na 2: 85, 3: 20, 4: 6, 5: 4, 6 or more: 40.
- 58 task runs: 31 failing (undo 3 runs / 39 requests, weekdays 4 / 23, getpath 4 / 15, winner 4 / 12, template 4 / 10,
  roman 6 / 8, logstats 5 / 5, flatten 1 / 1) and 27 passing (slugify 9, rle 5, grep 3, flatten 2, template 2, and one
  each of defaults, ringbuffer, undo, validate, weekdays, winner).
- 13 further requests hold only in-answer copies: `--dup-calls drop` removes those, no note needed.

Attached from na >= 3: 70 requests, 13 failing and 4 passing runs (defaults, winner, flatten twice).

## Conclusion

1. State-aware stagnation is a real signal the answer-equality rule misses: it reaches 31 failing runs against 20,
   and 28.8% of failing-run tokens lie after its first fire. It is not selective at the first repeat: 27 passing runs
   show it too, mostly a harmless second read before an edit.
2. It is fit for a note, not for a stop. No stop threshold separates passing from failing runs on this data.
3. Whether a note changes behaviour is not known. The only evidence is 9 reminders on 4 tasks, 6 followed.
4. Request-only fingerprints must not be used: 54% of passing runs repeat a call legitimately.

## Decision proposal (for a plan review, then a T1)

Prediction for the T1, [calc] from this replay: a note on 7.7% of requests (na >= 2) or 3.5% (na >= 3); no kernel,
VRAM or dispatch change; tokens differ only in conversations that receive a note.

Ladder, keyed on na of the stagnation key (tool + arguments + result + state epoch):

| Level | Trigger | Action |
|---|---|---|
| 0 | in-answer copy | nothing (`--dup-calls drop`) |
| 1 | na = 2 | fact only, appended to the result: "same result as the earlier identical call; nothing has changed since" |
| 2 | na = 3 | level 1 plus the directive: "do not repeat it: edit the file, run a different check, or report the blocker" |
| 3 | na >= 4 | level 2 plus the count |
| stop | unchanged | the existing G695 rule only (identical answer after its reminder); no new stop |

Level 1 carries no instruction because 27 passing runs would see it and 94% of them already move on. If the T1 can
afford one arm only, start at na = 3 (4 passing runs exposed) and keep na = 2 as the second arm.

T1 tasks: targets roman, getpath, template, weekdays, undo, winner, logstats; guards slugify, rle, grep, defaults,
flatten (every guard receives a note in the replay).

Cancel conditions:
- a guard that passed in the reference fails in 2 of 2 runs;
- after an annotated result the same-answer rate is not below the unannotated one measured here (na 2: 24%, na 3: 38%
  in failing runs);
- no target task gains a pass over 2 runs;
- the share of requests with a note is off the prediction by more than 15% (a model bug of this replay: explain first).

Preconditions: the harness records call ids, full-result hashes and server interventions (section 6); the server
compares full results, not snippets, so the 26% snippet ambiguity does not exist at run time.

A hard stop is revisited only with rows served without the `end` rule; record r (consecutive fully stagnant answers)
in the T1 for that.

## Addendum 1: the pairing table is now built per row

Found by the coordinator: `stack/e2e2_armA` gave 50 or 49 stagnant calls depending on which rows were loaded.
Cause: the co-occurrence table that pairs a result with its call (no call id in the records) was built over every
loaded row, so a row's pairing depended on the other rows. It also imported wrong evidence: the same command returns
another result in a row whose model edited the file differently (winner: `draw` in one run, `X` in another).

Fix: the table is built from the row alone (`--pairing row`, the default). `--pairing all` reproduces the numbers of
sections 1 to 7 above exactly (checked by diff; they are kept as first written). `stagnation.txt` is now the per-row
output. What moves under D1:

| Count | Pairing over all rows (sections 1 to 7) | Per row (`stagnation.txt`) |
|---|---|---|
| stagnant calls | 271 (212 failing-run, 59 passing-run) | 276 (216, 60) |
| runs with one, failing / passing | 31 / 28 | 31 / 28 |
| runs at k = 2, 3, 4, 8 | 31/27, 13/4, 4/1, 2/0 | the same |
| tokens after k = 2 in failing runs | 69,608 | 70,345 |
| requests with a note from k = 2 | 155 (7.7%) | 160 (7.9%) |
| "new result with no state change" (visible mispairings) | 5 | 0 |
| verdicts resting on a snippet | 70 | 72 |
| stagnant calls paired by position | 7 | 9 |
| stack/e2e2_armA, combined r3, g695_remind_r2, t1_noselfcheck | 50, 81, 14, 9 | 51, 82, 16, 10 |

No conclusion changes. The per-row table has less evidence (390 calls matched against 825, the rest by position), but
it removes all five visible mispairings.

## Addendum 2: D2, a definition with no list of writing commands

D2: call j is stagnant if an earlier call i of the conversation has the same tool, arguments and result, and between
them there is no successful edit-tool call and no call outside {Read, Glob, Grep} whose (tool, arguments) appears for
the first time after i. Any new Bash command makes the repeat legitimate. Run with `--definition d2`; output
`stagnation_d2.txt` (sections 0 to 7 in the same form, section 8 = D1 against D2). Per-row pairing, all [measured].

| | D1 | D2 |
|---|---|---|
| stagnant calls (failing-run / passing-run) | 276 (216 / 60) | 192 (172 / 20) |
| runs with one, failing / passing | 31 / 28 | 24 / 7 |
| runs at k = 2 | 31 / 27 | 23 / 6 |
| runs at k = 3 | 13 / 4 | 10 / 0 |
| runs at k = 4 | 4 / 1 | 2 / 0 |
| runs at k = 8 | 2 / 0 | 2 / 0 |
| tokens after k = 2 in failing runs | 70,345 (29.1%) | 55,312 (22.9%) |
| tokens after k = 3 in failing runs | 31,975 (13.2%) | 26,982 (11.2%) |
| requests with a note from k = 2 | 160 of 2,018 (7.9%) | 93 (4.6%): 85 failing-run, 8 passing-run |
| requests with a note from k = 3 | 70 (3.5%) | 54 (2.7%), all in failing runs |
| verdicts resting on a snippet | 72 | 56 of 192 (all failing-run) |
| paired by position | 9 | 3 |

Harm proxy for D2: 20 fires in 7 passing runs. A state change follows 11 of them, in 4 runs: flatten (both reminder
rows), base (combined r2), undo (stack armA). The 3 others are grep in the three combined rows (rejected calls resent
once, no later change). At k = 3 no passing run is touched; in the hard-stop proxy no run of either kind changes state
after its first k = 3 point (10 runs).

Failing runs: D1 catches 8 that D2 misses: logstats 5 (combined r1, r2, r3, stack armB, t2_free) and t1_noselfcheck
flatten, getpath, template. D2 catches 1 that D1 misses (stack armB template).

| Task (failing runs) | Runs D1 / D2 | Stagnant calls D1 / D2 | Highest k D1 / D2 |
|---|---|---|---|
| undo | 3 / 3 | 82 / 72 | 17 / 17 |
| weekdays | 4 / 4 | 56 / 56 | 19 / 19 |
| winner | 4 / 4 | 24 / 13 | 4 / 3 |
| roman | 6 / 6 | 16 / 16 | 3 / 3 |

Call by call: 189 stagnant under both, 87 under D1 only (46 failing-run, 41 passing-run), 3 under D2 only. Examples:
- D1 only, getpath (fail): `ls -la /tmp/w/` [read] -> `python3 -c 'import sys; sys.path.insert(` [failing] -> `ls -la /tmp/w/`
  [read]. A new command ran in between; D1 knows it writes nothing, D2 does not.
- D1 only, template (pass): `git -C /tmp/w ls-files` [rejected: approval] -> `git -C /tmp/w show HEAD --stat` [read] ->
  `git -C /tmp/w ls-files` [rejected: approval].
- D1 only, undo (fail): `python3 -m pytest -xvs 2>/dev/null || py` [run] -> `cat > /tmp/test_editor.py << 'PYEOF'`
  [rejected: redirection] -> the same pytest [run]. The new command was refused by the client and never ran; D2 still
  counts it as new.
- D2 only, template (fail, stack armB): `python3 -c 'import re def render(templat` [failing] sent twice in a row with the
  same result. D1's write rule sees a `>` inside the Python code and calls the first one a state change.
- D2 only, base (pass): `python3 -c " from base import from_base` [run] twice in one answer, same cause.

Reading:
- D2 is the stricter detector and loses little of the target: the four loop tasks keep every failing run, and the long
  streaks (undo 17, weekdays 19) are intact. It gives up 8 of 31 failing runs, 5 of them logstats.
- It removes most of the exposure of passing runs: 27 to 6 at k = 2, 4 to 0 at k = 3. The slugify and rle second reads
  disappear, because a new command stands between the two reads.
- It needs no command classifier, and it repairs the over-conservative `>` rule in passing (the 3 D2-only calls).
- Its blind spot: a rejected or failed new command also resets the count (third example). Counting only new calls
  that were executed would close it; not measured here.
- Same limits as D1: 56 of 192 verdicts rest on a 300-character snippet, the reminder evidence is unchanged, and 14 of
  17 rows ran the `end` rule.

Revised proposal: use D2 as the key of the ladder. Level 1 (fact) at k = 2: 4.6% of requests, 6 passing runs exposed.
Level 2 (directive) at k = 3: 2.7% of requests, 0 passing runs exposed on this data. A hard stop is still not proposed:
k = 3 under D2 touches 10 failing runs and no passing one, which is the first separating threshold found, but it rests
on 10 runs from rows censored by the `end` rule. Record it in the T1 and decide there. The T1 note-share prediction
becomes 4.6% (k = 2) or 2.7% (k = 3) [calc].
