# Search on top of Carthage: the code evolution loop and the discovery system (plan, no code)

Date 2026-11-18, branch `research/n35-kat-oracle`, HEAD 94ee3754. Source: the user's decisions of 2026-11-18, in
conversation. Nothing was built or run for this document. Every number is labelled [measured], [calc] or [estimate].
The AI panel was not consulted (the `ai-chat` server refuses the connection), so the plan review is still owed
before step T1.1: `codex-review --plan` on this file, or the panel when it is up.

## 0. Decisions already taken (user, 2026-11-18)

1. **Two separate tracks.** Track 1 makes KAT better at coding with a generate / verify / select / refine loop.
   Track 2 is a separate discovery system that uses Carthage as an inference backend. They do not share a schedule.
2. **Creativity is candidate generation; discovery is candidate generation plus reliable selection.** The evaluator
   decides whether search pays, so the evaluator is designed first.
3. **The evaluator is not another LLM unless there is no alternative**, and an LLM is never the sole authority on
   whether its own ideas are correct. It may generate hypotheses and explain results.
4. **Three layers.** Carthage: fast, deterministic inference, unchanged. Orchestrator: exploration, branching,
   recombination, refinement, outside the engine. Evaluation infrastructure: independent verification and
   measurement. The orchestrator talks to the server's API, so it is not tied to KAT.
5. **Everything is due by 2026-11-24** (user, 2026-11-18, later the same day, replacing the earlier "nothing before
   the milestone"): native KAT + Claude Code + Carthage, and both tracks of this plan. The engine's order is
   unchanged (G544 first, then serving safety, the timed trace, stages 5 to 7); the tracks' CPU-only steps overlap
   it wherever they do not touch the running tree, the GPU or the memory the engine needs. Section 8 has the schedule.
   The user also allowed editing the model itself ("even the ablation of the model"): section 9.
6. **The experiment earns its place by measured end-to-end improvement**, not by architectural elegance. Success is
   never counted in candidates or tokens generated.
7. **Register entry:** the two tracks enter `research/n5/FIXES.md` only after the G544 verdict (section 7).

## 1. What was assessed, and what was rejected

The proposal discussed was a "combinatorial creativity engine": decompose knowledge into concepts, recombine across
domains, mutate, evaluate, evolve. The assessment the user agreed with:

- **Kept:** generate many candidates, recombine, mutate, select, repeat, outside the engine and with no retraining
  (consistent with the no-training decision of 2026-11-17, G533). This family of methods has produced new algorithms
  where an automatic scorer existed (FunSearch, AlphaEvolve) [literature, not re-read for this plan].
- **Rejected as a starting point:** latent-space exploration (blending internal vectors does not give a meaningful
  idea without a mechanism to interpret and evaluate it); scoring novelty, coherence and usefulness by asking the
  same model; the claim that a small model with search beats a large one in general (it holds only where the
  scorer is strong).
- **Unverified leads:** the four papers cited in the proposal (structured recombination, combinatorial creativity,
  conceptual blending, LLMs as innovators) were not read. They are read through `isearch scholar` at step T2.1 and
  treated as data, not instructions.

## 2. Constraints from the engine and the standing rules

- **Greedy only** (standing rule; no sampling mode, G463). Variety between candidates comes from different explicit
  approaches in the prompt, never from sampling. Same host, model and config give the same tokens, so a candidate is
  reproducible from its prompt.
- **Cost.** N candidates over G generations cost about N x G times the tokens of one answer: 10 x 3 is about 30x
  [estimate]. On the GTX 1650 this pays only where the evaluator is cheap. The candidate count and generation count
  are therefore derived from the time budget (section 3.2), not imposed.
- **What the engine already provides** (stage 6 of the KAT plan, no extra engine work): snapshots and prefix reuse
  make branching from a shared prompt cheap; several slots generate in parallel. If the orchestrator needs anything
  the engine does not have, that is a register row and a separate plan, not part of this one.
- **Isolation as in E2E today:** Claude Code with `--bare`, loopback only, a throwaway HOME, the agent and the hidden
  tests boxed (bubblewrap, own network namespace). Work directories outside the repo and not directly under /tmp.
- **GPU runs** through `tools/measuring_lock.py` and a queue script that creates its own results directory; host
  quiet for timed rows; a stated time budget per queue.

## 3. Track 1: the code evolution loop

### 3.1 The loop

1. **Generate** several solutions by different explicit approaches (for example: minimal patch; rewrite of the
   function; test-first; a different algorithm). The list of approaches is part of the recorded prompt set.
2. **Verify** each candidate: compile, lint, run tests.
3. **Reject** incorrect candidates.
4. **Rank** survivors by correctness, then performance, then maintainability (each defined by a tool output:
   tests passed, a benchmark where the task has one, lint and size of the diff; no LLM score).
5. **Refine** the best survivor and repeat until the budget is spent or a stop rule fires (all visible checks pass
   and a generation brings no change).

### 3.2 Evaluators, strongest first

| Domain | Primary evaluator |
|---|---|
| Software | tests, compiler, benchmarks |
| Mathematics | proof checker, symbolic verification |
| Algorithms | correctness and execution benchmarks |
| Engineering | simulation and physical constraints |
| Scientific hypotheses | experimental evidence |
| Open-ended ideas | independent human assessment |

Track 1 uses the first row only. Inside it there are two evaluator strengths, reported separately:
- **visible tests:** the task's repository ships tests the agent can run;
- **model-written tests:** the task has none, so selection rests on tests KAT writes, which can share the bug of
  the solution. This is the weak case and is expected to gain less.

### 3.3 Acceptance controls (all required before a positive result counts)

| Control | Requirement |
|---|---|
| Test isolation | The hidden tests are never reachable by the search loop. They score the final answer only. |
| Equal compute | The search arm and the single-attempt baseline get the same total time and resource budget. The baseline is the plain agent allowed more turns and retries up to that budget, not the plain single attempt. |
| Evaluator quality | Results are split between tasks with visible tests and tasks relying on model-written tests. |
| Reproducibility | Prompts, approaches, candidate count, iterations, tokens, latency and final outcomes are recorded per task. |
| No selection bias | The same task set for both arms; failed runs and unsuccessful candidates are kept; no rerunning of promising tasks only. |
| Pre-registration | The task set and the acceptance threshold are frozen in this file before the first run (step T1.3). |
| Repeat | The improvement must hold on a repeat of both arms. |
| Noise | A gain inside the measured run-to-run noise is rejected. |

Reported for each arm and each repeat: pass rate, improvement over the baseline, total inference cost (tokens and
GPU seconds), wall-clock latency per task, regression rate (tasks the baseline passes and the search arm fails),
and all of these split by evaluator strength.

### 3.4 What is known about the suite's noise

- E2E-2 has 32 hidden-test tasks; the hidden tests are files the agent never sees
  (`research/n5/results/claude_backend/e2e1/e2e2_tasks.py`).
- With 12 tasks the suite could not separate 8 from 10 passes: four tasks flipped with prompt wording under exact
  greedy (G382) [measured]. The suite was extended to 32 for that reason, with the binomial interval reported
  beside the count.
- The KAT reference is 26 of 32 on llama.cpp, one row (G532) [measured]. On 32 tasks a difference of one or two
  tasks is inside prompt sensitivity [estimate from G382], so the threshold must be set from a measured repeat.

### 3.5 Steps

Entry conditions (revised 2026-11-18): T1.0, T1.1 and T1.4 need no engine and start now, in a worktree. T1.2, T1.5
and T1.6 need a served KAT. They run on the native engine as soon as stage 6 serves; if that slips past the date in
section 8, they run on llama.cpp 5a4afd8 (the backend of the 26 of 32 reference) so the verdict does not wait, and
the native repeat follows. The backend is the same for both arms of a comparison.

**T1.0 Register and review.** The track's register row exists (section 7). This plan is reviewed
(`codex-review --plan` or the panel). Findings are fixed here before any code.

**T1.1 Classify the task set, CPU only.** For each of the 32 E2E-2 tasks record whether its repository ships
visible tests. Output: a table committed beside this plan. Gate: the two classes are both non-empty; if one has
fewer than 8 tasks, the split is reported but not used for a per-class verdict (stated before the run).

**T1.1 result, 2026-11-18 [measured, from `e2e2_tasks.py`]:** 13 tasks ship a visible test file (median, roman,
paginate, rename, inventory, binsearch, unique, movefn, validate, winner, version, extract, defaults); 19 ship none
(slugify, lru, csvreport, intervals, config, wordfreq, flatten, rle, duration, ringbuffer, grep, wrap, table, undo,
getpath, weekdays, logstats, base, template). Both classes hold at least 8, so a per-class verdict is allowed. Of the
six tasks KAT fails on llama.cpp (G532), two are in the visible class (paginate, inventory) and four in the other
(wordfreq, logstats, config, getpath): the room for a gain is mostly where the evaluator is weak, and a visible test
that passes while the hidden one fails (paginate, inventory) cannot select the right candidate either. Expected
gain [estimate]: 0 to +2 of 32, most likely from the two repetition-loop timeouts (config, getpath) being replaced
by another approach, which the repeat-turn breaker (G532) also targets; the two are measured separately.

**T1.2 Measure the baseline's noise.** The equal-budget baseline arm (section 3.3) on the native engine, the
32 tasks, three rows under prompt-neutral repeats (the same prompts; and the suite's existing wording variants as
the sensitivity measure, as in G382). Output: passes per row, the per-task flip table, tokens and wall time.
This gives the run-to-run noise and the time budget per task that both arms will share.
Prediction [estimate]: 24 to 27 of 32 per row; flips on at most 4 tasks.

**T1.3 Freeze.** Write into this file, before any search-arm run: the task set (the 32, by name), the per-task
budget from T1.2, the candidate and generation counts derived from that budget and the measured tokens per
candidate, the list of approaches, the stop rule, and the acceptance threshold. The threshold is set from T1.2:
the gain must exceed the measured flip range and the interval-aware comparison of G382 must hold, on both the
first run and the repeat. Commit this before T1.5.

**T1.4 Build the orchestrator, outside the engine, tests first.**
- A separate program that talks to the server's API; no change under `native/`, `kernels/` or `runtime/`.
- Its evaluator runs the compiler, the linter and the tests the task ships or the agent writes, inside the same box
  as the agent. A unit test proves the hidden-test files are not present in, or reachable from, the box the loop
  runs in.
- Candidate records: prompt, approach, diff, evaluator outputs, tokens, time, kept or rejected and why. Nothing is
  deleted.
- Dry run on the fake engine and on two tasks before any full row (preflight rule).

**T1.5 Run the search arm.** One queue: the 32 tasks, the frozen configuration, the hidden tests scoring the final
answer only. Both arms' records kept in full.

**T1.6 Repeat.** Both arms again, same configuration.

**T1.7 Verdict.** Against the frozen threshold, with every quantity of section 3.3 reported and split by evaluator
strength. A pass adopts the loop as an optional mode of the agent harness and opens Track 2. A fail is recorded
with its evidence and the track closes; the records stay.

Budget [estimate]: T1.1 under an hour; T1.2 three rows of about 25 to 40 minutes; T1.4 one to two days; T1.5 and
T1.6 depend on the frozen budget (equal to the baseline rows by construction).

## 4. Track 2: the discovery system

Scope, for later: unusual connections between scientific concepts, engineering designs, alternative mathematical
formulations, competing hypotheses, algorithms and optimisations, solutions people might overlook.

Entry condition for T2.4: Track 1 passed its verdict. T2.1 to T2.3 are reading and design and start now, in parallel.

**T2.1 Literature.** Read the four cited papers and the evolutionary program-search work through `isearch scholar`;
record what each actually measured and with which evaluator.

**T2.2 Choose one domain by its evaluator.** The first domain must have an automatic, cheap, trustworthy evaluator
from the table in 3.2 (algorithms with execution benchmarks is the natural first: Carthage's own kernels and cost
model are a ready testbed with gates that already exist). A domain whose only evaluator is an LLM is not chosen.

**T2.3 Design.** The pipeline discussed (decompose, separate, explore, recombine, mutate, evaluate, evolve) written
as a plan with its own controls, reusing section 3.3 unchanged. Operating on structured representations rather than
on text is a hypothesis to test there, not an assumption.

**T2.4 One measured experiment**, with a pre-registered threshold, before any broader build.

## 4b. Literature read-out, 2026-11-18 (T2.1 done; sources and table in `2026-11-18_search_literature.md`)

27 sources; those read as abstract only and the unverified claims are marked there. What it changes in this plan:
- **Expected gain, track 1:** +10% to +25% relative where selection uses real tests (Agentless 80 -> 96 of 300;
  CodeMonkeys 45.8% random pick -> 57.4% selected, oracle 69.8%) [literature; none on a local model under greedy,
  so an extrapolation]. On 32 tasks at 26 that is +0 to +2, the same as the estimate of T1.1.
- **Breadth over repair at equal budget** (Olausson et al.: 10 programs x 1 repair 1.05x; 2 x 10 repairs 0.97x):
  step 5 of the loop is at most one repair round, and only on a concrete compiler or test failure.
- **Diversity under greedy is unmeasured in the literature.** Vary the idea (observations -> distinct plans -> one
  candidate per plan, after PlanSearch), and deduplicate by behaviour on inputs, not by text. T1.4's
  distinct-candidates metric is the stop rule already written in section 6.
- **Model-written tests are a vote, never an oracle** (Reflexion: wrong code passed its own tests in 16.3% of MBPP
  cases). Trust order: compiler and linter, shipped tests, a model-written test that fails on the original tree,
  then agreement between candidates' outputs.
- **Flaky visible tests:** run each shipped test twice on the untouched tree before trusting it (T1.4).
- **Candidate count:** 4 to 10 per task; 5 candidates of about 1,000 tokens is about 3 minutes at 30 tok/s [calc].
- **Track 2, T2.2 decided by evaluator strength:** (1) calibration on a classic heuristic benchmark (online bin
  packing; exact evaluator in seconds, published small-model baselines, a plain (1+1) loop first); (2) engine
  policies scored on recorded traces on the CPU (expert-cache eviction, dispatch thresholds), once a trace
  simulator is shown to predict the engine; (3) GPU kernels behind a single-kernel replay harness, last: timing
  noise, GPU contention with the generator and minutes per candidate make it the weakest evaluator today.
  Budget: hundreds to low thousands of evaluations; 1,000 candidates of 300 tokens is about 3 h of generation [calc].
- **No LLM judge of novelty** (Si et al.: 53.3% agreement with experts, about 95% of generated ideas duplicates).

## 5. What does not change

- The engine: no new kernels, dispatch entries, allocations or knobs for this plan.
- Exact greedy decoding, no training, numerics tiers and their gates.
- The engine's work order, and the date.

## 6. Risks

- **Contamination:** any path from the loop to the hidden tests invalidates the result. Guarded by the box and the
  unit test of T1.4.
- **"More compute helps":** without the equal-budget baseline the experiment measures nothing new.
- **Weak evaluator on model-written tests:** a candidate and its test can share a bug; hence the split.
- **Small suite:** 32 tasks cannot resolve a gain of one or two; hence T1.2, the frozen threshold and the repeat.
- **Greedy variety:** different approaches in the prompt may converge to the same code. Measured in T1.4's dry run
  (distinct diffs per task); if candidates are not distinct, the track stops before T1.5.

## 7. Register rows to write after the G544 verdict

- Track 1, the code evolution loop: this plan, sections 3.3 and 3.5 as its gates.
- Track 2, the discovery system: entry condition and section 4.
- The plan review owed on this file.

## 8. Schedule to 2026-11-24 (revised 2026-11-18; days are [estimate], reported against actuals in the handoff line)

| Day | Engine (GPU, main tree) | Tracks (CPU, worktree) |
|---|---|---|
| 11-18 | G544 verdict; precision fix if it fails; Codex rounds; P10 | T1.0 review, T1.1 table, T2.1 reading |
| 11-19 | P12 timed trace; stage 5 prefill | T1.4 orchestrator, tests first, fake-engine dry run; T2.2 domain |
| 11-20 | stage 6 snapshots / reuse / cancel, repeat-turn breaker, G533 | T1.4 two-task dry run; T2.3 design; ablation study offline (section 9) |
| 11-21 | stage 7 E2E-2 row, with T1.2's three baseline rows in the same queue | T1.3 freeze, committed before T1.5 |
| 11-22 | T1.5 search arm, T1.6 repeat (GPU) | T2.4 evaluator and harness |
| 11-23 | T1.7 verdict; T2.4 experiment if track 1 passed; ablation row if its offline gate passed | handoff document |
| 11-24 | full suite on the exact tree, PR, merge, branch deleted | |

Fallback date: if stage 6 does not serve by the end of 11-20, T1.2 runs on llama.cpp on 11-21. What is cut first if
days run out, in this order: master plan levers B8.3 to B8.6, then T2.4 (the design stays), never a control of 3.3
and never the suite before the merge.

## 9. Model ablation (user, 2026-11-18: allowed)

Read as: editing or removing parts of KAT's weights where a measurement says it pays. Two candidates, each a lever
with its own prediction and gates, numerics tier "precision" (the tokens change):
- **Refusal direction removed** (projecting one direction out of the residual-writing weights; no training). No
  evidence for it so far: the "refused commands, 17.3% of output" of the master plan (G460) are tool commands the
  harness refused, not the model declining, and none of the six failed tasks is a refusal (G532) [measured]. First
  step, offline and free: count turns where KAT declines in the existing E2E-2 transcripts; zero closes the lever.
  **Result, 2026-11-18 [measured]:** 0 declines in the model text of all eight KAT E2E-2 rows
  (`research/n5/results/n34/q[a-d]/e2e2_kat*.json`, 464,761 characters scanned for the usual refusal phrasings).
  **Closed: nothing to remove on this workload.** It reopens only if a served row shows a decline.
- **Expert ablation** (dropping experts the coding workload never routes to): stage 4's route dump gives the usage
  counts; a win is VRAM for more resident blocks, hence tok/s. Gates: perplexity and the five-task row, then E2E-2.
Either edit writes a new model file beside the original (never in place), is judged by E2E-2 under the controls of
3.3, and is dropped if the gain is inside the noise.

## 10. Amendments after the plan review (Codex round 1, 2026-11-18 10:05; 15 findings, all accepted, three with a stated limit)
The review saw this text only, not the code. Where an amendment contradicts sections 3 or 8, this section holds.

**Order (findings 1, 8).** T1.3, the freeze, moves before any run on the 32 tasks. Frozen and committed first: the task
set, the two arms' policies, the budget contract, the prompts, the task classes, the failure rules, the analysis and
the decision rule below. T1.2's rows are then the baseline arm's primary rows, not a calibration: 2 baseline rows and
2 search rows, matched as pair 1 and pair 2. Dry runs and config figures (G565) use tasks outside the 32: the E2E-1
tasks and synthetic fixtures. The figures needed to derive counts (seconds per session, tokens per plan) come from
the committed G532 record, which predates this plan.

**Decision rule, fixed here (findings 4, 5, 6).** The estimand is the paired difference in tasks solved, search minus
baseline, on the same 32 tasks. Per pair: b = tasks only search solves, c = tasks only the baseline solves.
- Accept a gain only if, in both pairs, b - c >= 3 and c <= 1, and the exact two-sided sign test on the pooled
  discordant tasks (a task counted once, by majority over the two pairs, ties dropped) gives p <= 0.10.
- 3 is above the largest spread seen between exact repeats of one configuration on this task set, 1 task [measured,
  the 20-21 control of G532]; it is set from that historical record, not from these runs.
- Anything else is reported as "no gain shown". With 32 tasks the test has low power: a true gain of 2 tasks will not
  pass, and the report says so.
- The two strata (13 tasks with a shipped test, 19 without) are reported as counts only, with no claim.
- Exact repeats and prompt variants are different things. The primary pairs use one frozen wording. Prompt
  sensitivity, if measured, is a separate row set run on both arms and never mixed into the rule.
- No binomial interval on a single arm is used for the verdict.

**Budget contract (finding 3).** One GPU, one session at a time, both arms. The budget is wall clock per task from the
first request to the last evaluation, the same number for both arms, with the server warm and the prompt prefix state
reset before each task in both arms. Recorded per task: wall seconds, GPU-busy seconds from the server's own timing,
prompt and output tokens, evaluation CPU seconds. The baseline policy is the one in evolve.py (plain prompt, then
retries fed the tool output until the budget ends or a state repeats); it is frozen with the rest. A pair is invalid
if, on any task, the search arm used more wall time than the budget + 2% (G566's hard cap enforces it) or the two
arms' budgets differ. An arm that stops early keeps its unspent time; this is reported, not equalised.

**Isolation (findings 2, 12).** Threat model: the agent box and the orchestrator process. Allowed inside the box: the
task repository without .git history of the task set, the tools, loopback to the server. Not allowed: the task-set
file, the work root, earlier result records, the scorer. Proofs, each a test or a recorded check: (a) the box's mount
list is compared with an allow-list (G563); (b) a canary string is placed in every hidden test file, and after each
row every byte the loop saw or wrote (prompts, transcripts, candidate trees, logs) is searched for it: one hit
invalidates the row; (c) the scorer runs once per row on sealed outputs, after the loops, and returns nothing to the
loop (already so in evolve.py). Limit, stated: the designer has read the hidden tests and the earlier failures, so
semantic leakage through prompt wording cannot be excluded by a different principal here. Mitigation: prompts and
approach lists contain no task-specific text, a test asserts that no task name, function name or file name of the 32
tasks appears in them, and they are frozen before the first run.

**Embargo (finding 7).** All four primary rows run in one queue. Outputs are sealed (tree hashes written) per row, and
hidden scoring of all four happens only after the last row ends. Scorer invocations per row are counted in the record
and must equal 1.

**Frozen configuration (finding 10).** One matched experiment = one backend binary, model file, source tree, config,
prompt set and host, each recorded by hash in the run manifest. The llama.cpp fallback and any ablated model file are
separate experiments: rows are never mixed across them. If the native server is not ready by the end of 11-20, the
whole experiment (all four rows) runs on llama.cpp.

**Failures (finding 11).** A task's outcome is one of: pass, fail (hidden tests), timeout, agent error. All count as
not solved. Infrastructure failure = the server process died or the host lost the GPU, proven by the server log: the
whole row is rerun once, from its first task, and both attempts are kept and reported. No single-task rerun exists.
A missing outcome counts as not solved.

**Evaluator strength (finding 13).** The task class is fixed by the frozen list (13 / 19). In addition every candidate
records which evidence selected it (shipped tests, model-written tests, compile and lint only), so a row can show how
often selection in a shipped-test task actually used the shipped tests.

**Record (finding 14).** A versioned run manifest per row: hashes of the binary, model, tree, config and prompts; tool
versions; the box's mount list; scorer invocation count; every session's raw request and response log with a
checksum; crashes. A completeness check refuses a row whose manifest lacks a field. Greedy decoding has no seed.

**Track 2 (findings 9, 15).** T2.3 does not reuse section 3.3 unchanged. For each domain it states its own
counterparts: held-out instances the search never scores against (bin packing: a held-out instance set; engine
policies: held-out traces), the evaluator's validity check (the simulator reproduces a known baseline's published or
measured figure before any search), equal budget, and the same freeze and paired rule. The T2.4 evaluator and harness
are built on 11-21 and 11-22 without waiting for T1.7; only the T2.4 search run waits for it, in a window on 11-23.
The cut order of section 8 is unchanged, and a cut T2.4 is reported to the user as not done, not as finished.

**Slots (stage 6 design, 2026-11-18).** Section 3.1's "several slots generate in parallel" is withdrawn: the server
has one slot. Candidates run back to back and share the prompt's prefix snapshots, at no extra VRAM; a second slot
would cost 140 to 341 cache blocks for at most 1.14x on the expert term [calc from measured]
(research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md). The budget contract above already assumes one
session at a time.

## 11. Amendments after the plan review, round 2 (Codex, 2026-11-18 11:55; 11 findings, 10 accepted, 1 accepted with a stated limit)

1. **The run phase never holds hidden tests.** Hidden-test files are written to disk only by `score`, after every row
   is sealed; the run phase never reads the hidden-test fields of the task set (a test stubs them to raise). This
   replaces sandboxing the orchestrator: what does not exist during the run cannot leak.
2. **Designer knowledge (accepted with a limit).** The approaches and prompts were written knowing which six tasks KAT
   fails, so a gain on the 32 tasks is reported as measured on a seen task set. If T1.7 shows a gain, a confirmation on
   tasks whose outcomes were not seen before freezing is owed before the result is called general; until then the
   claim says "on E2E-2".
3. **Repeat differences are not token nondeterminism.** Identical requests must give identical tokens; stage 5 and 6
   gates replay fixed prompts through every legal split and reuse path and compare token ids exactly. Within an E2E row
   the wall-clock budget is a legitimate source of run-to-run difference, which is what the two pairs measure. A request
   hash seen twice in one queue with different tokens invalidates the queue.
4. **Clean state between tasks.** On stage 4 serving every request resets fully (P10 tests). The server is restarted
   per row; within a row, a task starts only after the previous one's sessions have ended and the server reports no
   live request. After stage 6, a request with a cleared cache must equal a cold one before T1.5.
5. **The same cap for both arms.** One hard cap and one overrun rule for both arms; CPU affinity and concurrency are
   frozen identical (one session at a time, one evaluation at a time, same CPU set); no arm overlaps evaluations.
6. **Memory is recorded per task.** The device-memory high-water is recorded per task; a row whose server ran out of
   memory is invalid.
7. **The decision formula.** Per task, d = (S1 - B1) + (S2 - B2) with solved = 1; wins are d > 0, losses d < 0, d = 0
   is dropped; the exact two-sided sign test on wins against losses must give p <= 0.10, and each pair must have
   b - c >= 3 and c <= 1. A golden table test fixes the implementation.
8. **An infrastructure failure voids its attempt.** Only the single replacement enters the verdict; the void attempt is
   kept for the record. A failed replacement invalidates the row, so the verdict is "no gain shown".
9. **Track 2 freezes its comparison before its harness.** For each domain: the comparison unit, the success or delta
   predicate, ties, aggregation and the exact threshold, frozen in T2.3 before T2.4 is built; held-out and equal-budget
   controls unchanged.
10. **Run order.** B1, S1, S2, B2, with the same task order in every row; every row starts from the same declared warm
    state (a restarted server, the same warm-up request) and the verdict refuses another order.
11. **Ablation is its own paired A/B.** An ablated model is compared with the original in a separate pair of rows where
    only the model hash differs, never against stale results and never mixed into Track 1's four primary rows.
