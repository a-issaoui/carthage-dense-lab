# T0 of the fresh-context contract check (G768): prediction and rule, written 2026-11-22 before any generation
Question: can the model, in a context that holds only the request and the files as shipped (no transcript, no edit,
no earlier check), write assertions that catch the wrong products it stopped on (../t0_stops)?
Method: gen.py, one greedy generation per E2E-2 task (32, thinking off, the final configuration, max 3,000 tokens);
score.py runs each check boxed against (1) the task's reference solution, (2) the files as shipped, (3) the rebuilt
final products of the recorded runs of the 8 tasks of ../t0_stops (failing and passing). The check is the same for
every run of a task (greedy, the transcript is not an input), so 32 generations cover all of them. The hidden tests
are never shown to the model. The preflight (score.py on a hand-written check for paginate) is done: 19 of 19 failing
products fail it, 2 of 2 passing ones pass it.

Prediction [estimate, no model for this yet]:
- a usable check (one python block that runs) in 30 to 32 of 32 tasks;
- the check passes on the reference solution in 22 to 28 of 32 (a check that fails a correct product is wrong:
  the model misreads the text in about a quarter of the failing products, t0_stops);
- it fails the failing products of 4 to 6 of the 8 tasks (task-runs: 60 to 90 of the 113 voluntary stops);
- GPU: about 10 minutes (32 x about 1,000 output tokens at 45 ms).

Rule (fixed before the run):
- eligible to build (behind a flag, default off; then its T1): the check is wrong on the reference solution in at
  most 4 of 32 tasks AND it fails at least half of the failing unique products of the 8 tasks AND it fails at most
  1 of the 14 passing unique products;
- wrong on 5 to 8 solutions with the recall met: not built as it is; one revision of the request text is allowed,
  scored on the 24 tasks outside the 8 for its false alarms (the 8 are then the test), and that result is final;
- otherwise cancelled, with the per-task table recorded; next lever G748 (the thinking arm).
Reported besides: per task solution / shipped / products; assertions per check; tokens and wall per generation.
Not a score claim: a T0 on recorded products says what the check would have flagged, not what the model does next.
