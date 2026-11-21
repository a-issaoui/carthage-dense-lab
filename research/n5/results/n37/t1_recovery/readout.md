# T1 read-out: G706 + G707 + G719 against t2_free3 (2026-11-21, runs rec_a and rec_b)

Server 0f6a589e (sha256 1eb73d18ac65...), `--stagnation-note on`, the 11 tasks of prediction.md, both runs complete
(rc 0, no infra line). All numbers [measured] unless marked. This is a T1 on 11 tasks: no score on the 32 is claimed.

| Task | t2_free3 | rec_a | rec_b | Predicted | Verdict |
|---|---|---|---|---|---|
| grep | fail | pass, 35 s | pass, 36 s | pass 2 of 2 | hit (result order `client`, G700 a) |
| template | fail, ended untouched at turn 10 | timeout, 33 turns | pass, 18 turns, 250 s | 1 of 2, no end on an untouched tree | hit |
| undo | timeout | timeout, 20 turns, same tool sequence as the reference | fail (1 of 4 hidden), 22 turns, 294 s | 1 of 2 | miss: 0 of 2 |
| winner | fail | pass, 6 turns | pass, 6 turns | fail 2 of 2 | miss in our favour. Cause found afterwards (G733): at turn 1 the client sent the three results in another order than the calls; the reference server re-sorted them, this one keeps the client's order (G700 a). Not claimed until the T2 row |
| weekdays, roman | pass | pass | pass | pass | hit |
| flatten | pass, 6 turns | pass, 8 turns | pass, 8 turns | pass | hit (sequence differs from turn 3: the client's result order, G733) |
| slugify, rle, intervals | pass | pass, same tools turn for turn | same | pass, zero counters | hit |
| defaults | pass, 8 turns | pass, 9 turns | pass, 9 turns | same calls turn for turn | pass, but the sequence differs with no rule fired: one result's bytes differ at turn 1 (an `ls -l` listing, clock bytes, G724) |

Totals on the 11: reference 7 (18.5 successful tasks/hour), rec_a 9 (1,718 s, 18.9 /h), rec_b 10 (1,492 s, 24.1 /h).
The two runs agree on 10 of 11 tasks (template differs).

## Per mechanism (server stderr, attributed by request order and by the turns' token counts)
- **G719 hold:** 0 turns ended on an untouched tree (reference: 1). template: one reminder in each run, a different
  answer followed both times (2 of 2 held repeats recovered; rec_b edited and passed, rec_a ran on to the task limit
  with 23 more turns and never edited). weekdays: one repeat spared before any edit in each run, no reminder needed.
  No second reminder was sent in either run, so the cap H = 5 is still unmeasured (G725).
- **G707 note:** 8 notes in 237 requests (3.4%); 7 at level 1, 1 at level 2. Predicted 4.6% from the 17-row replay:
  off by 26%, but that share is an average over 32 tasks and these 11 are not that mix, so the prediction was the
  wrong quantity for a subset [the model bug: predict per task from the replay next time]. Effect: undo got 4 level 1
  notes in rec_a and kept the reference's tool sequence to the timeout: no behaviour change measured. In rec_b the
  notes reached level 2 and the sequence changed, without a pass. The note has no measured gain here and no
  measured harm (no guard touched).
- **G706 truncated call:** 0 fired (predicted 0 to 2). Not exercised by this T1; its evidence stays its tests.
- **G532 end after an edit (unchanged rule):** undo, rec_b: the turn was ended at turn 22 on a repeated 148-token
  answer after an edit, with one hidden test failing and 80 s left. New finding, registered (G731).
- **G640 reply repeat:** weekdays, once per run (1,375 bytes x 4), as in the reference.
- Recovery rate (failed operations followed by a successful recovery / recoverable failed operations): held
  repeats 2 of 2 changed answer, 1 of 2 ended in a pass; stagnation notes 0 of 2 tasks recovered.

## Decision (rule fixed in prediction.md)
No guard failed in either run; no turn ended on an untouched tree; the targets template, undo, grep gained 3 passes
over the two runs against 0. **Confirmed for T2: one full row**, with `--stagnation-note on` kept as its own
question: the row is run with the note on (the tested configuration) and the note's default stays off until a row
shows a gain from it.
