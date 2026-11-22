# G771 T0: the recorded ends of turn by the repeat breaker, split by whether the repeated answers' results were the
# same. Written 2026-11-22 01:30, before the replay. CPU only.

Change under test: the breaker counts identical answers whose results are identical too (am::repeat_run); an
identical answer after a different result starts a new run.

Data: every raw_turns.jsonl kept under the E2E work directories, held-out excluded by path. An end is an answer
that carries one of the server's two end texts. For each: T = the run of identical tool turns at the history's
tail; "same" when the results of those T turns are all identical, "differs" otherwise (the new count would not
have ended there).

Prediction [estimate, no model]: 85% or more of the recorded ends are "same".
Rule, fixed now:
- 90% or more "same": the change touches few recorded ends; build it behind a flag, T1 with the cycles session.
- under 90%: read every "differs" end. Where the difference is noise (a duration, a time, an address) the
  breaker was right to end and the plain design would lose it: the design then needs a statement of what counts
  as the same result, decided from those cases, before anything is built.
Reported too: the task outcome of each end's run where the row record is found (no claim is drawn from it: an end
is not the cause of a failure).

## Read-out 2026-11-22 01:40 [measured] (replay.json: 61 conversation files, held-out excluded)
31 recorded ends, 31 "same" (27 Bash, 4 Edit). By the rule: build behind a flag, T1 with the cycles session.
What the count does not show, read from the same file:
- 21 of the 31 ended at the first repetition (one identical turn before the ended answer: the mode after an edit
  ends there, G731). With one turn there is nothing to compare, so "same" is true by construction. Only the 10
  ends with 2 or 3 identical turns before them test the claim, and all 10 had identical results.
- So the design `count = min(identical answers, identical answers with identical results)` changes none of the 31
  recorded ends, and it cannot help a loop that follows an edit: there the turn ends at the first repetition,
  before a second result exists. Making that case result-aware means serving the first repetition and ending at
  the second with the same result: it moves 21 of the 31 recorded ends one answer later. Not in this change;
  registered in G771 as its second step with its own T1.

## The change, predicted before the code (2026-11-22 01:55) [calc]
`--repeat-turn-results ignore|same` (default ignore: today's server, byte-identical). same, mode end only: the
breaker's count and the reminder's count are min(identical answers at the tail, identical tool turns with
identical results at the tail: am::repeat_run, the nudge's key, no second implementation); a tail whose last
answer is no complete tool turn keeps today's count. The cap's text under same says "and each gave the same
result" in place of "no file was changed".
- Tier: server behaviour, no numerics; no kernel, no device allocation, no dispatch entry.
- Cost under same: one tokenizer pass over the history's calls and results per request (repeat_run), at most the
  prompt's own length; the prompt is already tokenized once per request, so at most 2 times that host time,
  against a prefill that is seconds on the GPU [estimate: under 1% of a request; not measured apart].
- Replay: 0 of the 31 recorded ends change (all identical results). Cycles session: predicted to run to its
  100 steps or the client's turn limit, 0 ends by the breaker, 0 reminders, in 2 of 2 sessions.
- Not covered: after an edit the turn still ends at the first repetition (no second result exists yet). G771,
  second step.

## After the review (2026-11-22 02:20)
The reviewer's first finding: with the count 1 a stepper would still end where the turn ends at 2 (after an edit,
`--repeat-turn-unedited end`). Changed before any run: an answer whose last two identical predecessors got
different results is no repeat (count 0). A first repetition is counted as before (one result: nothing to
compare), so the 31 recorded ends still do not move. The "not covered" line above is now only that first
repetition. Clock note: the stamps in this file before this section are about 20 minutes ahead of the host clock.
