# The code evolution loop and its baseline arm (plan step T1.4)

An orchestrator outside the inference engine. It drives the existing E2E harness's boxed agent several times per task
and picks one working tree per task with tools only. That tree is scored by E2E-2's hidden tests exactly as the plain
agent row is. A second arm, the baseline, gives the plain agent the same budget per task.

Files: `evolve.py` (the orchestrator), `config.json` (every count and constant, each with its reason),
`dry_tasks.py` (the dry-run task set), `tests/test_evolve_loop.py` (the controls, with mutants).

A queue is four rows, run one at a time in the order B1, S1, S2, B2 (baseline, search, search, baseline), then one
scoring step, then the verdict (plan 2026-11-18, section 10):

    E=research/n5/results/n36/evolve
    python3 tools/measuring_lock.py run -- python3 $E/evolve.py run --arm baseline --engine llama30b --set eval \
        --config $E/config.json --work /var/tmp/carthage-e2e/base1 --out SEALED_base1.json
    ... run --arm evolve ... --work /var/tmp/carthage-e2e/search1;  then search2, then base2, the same way
    python3 $E/evolve.py score --row /var/tmp/carthage-e2e/base1 base1.json --row /var/tmp/carthage-e2e/search1 search1.json \
        --row /var/tmp/carthage-e2e/base2 base2.json --row /var/tmp/carthage-e2e/search2 search2.json
    python3 $E/evolve.py verdict --pair base1.json search1.json --pair base2.json search2.json --out verdict.json

- `run` runs the loops and seals the row. It scores nothing: its `--out` record has `"scored": false` and no outcome
  for a sealed task. It reads no hidden-test field of the task set and writes no hidden test anywhere (plan rule A):
  its prompt and dry-set checks cover the public files, and the scorer's side holds only the row's canary.
- `score` runs the hidden tests on the sealed trees, once per row, after the last row of the queue. An evaluation
  queue is scored only whole: exactly four distinct rows, two baseline and two search (`queue_problems`, checked
  before any seal is read), so no hidden outcome is seen while a row is still to run. A row counts as an evaluation
  row unless it says `dry` and none of its task names is one of the 32; a dry-run queue may have any number of rows,
  and the two kinds are never mixed. An evaluation queue must also pass the verdict's own row and matching checks
  before anything is scored: every row whole and valid, one matched experiment on the whole suite, run as B1, S1, S2,
  B2 (`experiment_problems`). In any queue a task without one of the four outcomes (skipped, not reached) stops it.
  If one row is not sealed, or was scored before, no row is scored. The step then checks the hidden tests' words
  against the prompts and the dry-run set, searches the loop's directories for hidden material, copies and hashes
  the trees, and only then writes the scoring set.
- `verdict` applies the decision rule to the four scored records. It exits 2 if it refuses them. The four must be
  four runs (distinct canary hashes) in the order B1, S1, S2, B2 with no overlap (`started_ns`, `ended_ns`), every
  task must have an outcome, and evaluation rows must hold the whole suite, in its order, under its hash. A row
  whose replacement attempt failed as well makes the verdict "no gain shown" (plan rule C).
- `compare` (two records) prints the solved counts and checks that both arms had the same plan.

`--set dry` (the default) runs the dry-run set of `dry_tasks.py`, with any engine. `--set eval` runs the 32 evaluation
tasks; with a real model it is refused until `config.json` has `"frozen": true`, and `--tasks` is refused with it
(a subset is not an evaluation row). `E2E1_SERVER` and `E2E1_TOKDIR`
override the server binary and the tokenizer directory, so the fake engine's dry run works from a worktree (N5 G568).

## The hardened row (plan section 10)

| Rule | How | Test |
|---|---|---|
| deadline (G566) | `Budget.left` is checked before each session (`Deadline`) and each evaluation (`timed_evaluate`); a running evaluation is cut at what is left. Each task records `budget` (`wall_s`, `overrun_s`, `over`) and `not_started`. `over` is true past budget x 1.02 (`budget.overrun_tolerance`); the seal lists such tasks in `over_budget` and the row is invalid | `test_g566_*` (4 tests; mutant: `timed_evaluate` without its check) |
| one bring-up (G564) | the server, proxy and session come from `e2e1.stack` and `Stack.session(scored=False)`; `evolve.py` assembles nothing itself | `test_g564_*` in `tests/test_e2e1_harness.py` |
| mount allow-list (G563) | `e2e1.box` refuses a bind that shows a path in `e2e1.PROTECTED` (the task set, the dry-run set, the scorer's directory); every box is logged in `e2e1.MOUNT_LOG` and the row's manifest keeps the list | `test_g563_no_box_shows_the_task_set`, the canary test below |
| canary | `make_canary` writes a marker unique to the row into `<work>.scorer/canary.json` (beside the work directory, protected from every box) before the first session; the score step's `write_scoring_set` writes the hidden tests there, each ending with it. `seal` searches every file name and byte under the work directory for it. A hit: nothing is sealed or scored, every task is an agent error, the row is invalid. The record holds the marker's hash only | `test_every_hidden_file_of_the_scoring_set_carries_a_canary_no_box_and_no_record_holds`, `test_a_canary_in_anything_the_loop_saw_or_wrote_invalidates_the_row` (4 mutants) |
| prompt hygiene | `prompt_hygiene`: no task name, file name (with or without its suffix), function or class name of the 32 tasks is a word of an approach or a prompt of the config. `run` refuses a config that fails it | `test_the_loops_prompts_and_approaches_name_nothing_of_the_32_tasks` |
| embargo, scorer once | `seal` copies each final tree to `<work>/sealed/<task>` and writes its hash to `seal.json`. `score_sealed` re-hashes every tree, refuses a second run, and logs each start in `<work>.scorer/invocations.jsonl`. It searches the loop's directories for hidden test names and contents (a task with one is an agent error), copies every tree to `<work>/score/<task>` and hashes each copy against the seal before the first hidden test runs, and again just before its own; a copy that differs stops the row with nothing executed. A hidden-test run that times out is `timeout`, not `fail`. A row whose count is not 1 is invalid | `test_a_row_is_sealed_by_tree_hash_and_not_scored_until_the_scorer_runs_once`, `test_the_score_step_scores_a_queue_only_when_every_row_is_sealed`, `test_the_scoring_copy_is_hashed_against_the_seal_before_it_is_executed`, `test_an_evaluation_queue_is_scored_only_as_four_distinct_rows_two_per_arm`, `test_the_score_step_scores_only_one_matched_experiment_on_the_whole_suite_in_its_order`, `test_run_writes_no_hidden_test_and_never_reads_one`, `test_a_hidden_test_that_hangs_is_a_timeout_not_a_fail` |
| outcomes | each task ends as `pass`, `fail`, `timeout` or `agent error`. `solved()` is true for a recorded `pass` only; a task without one of the four (skipped, not reached) is refused by `score` and by `verdict`. Only an evaluated attempt can be the final tree; with none, the task is a timeout | `test_every_task_ends_in_one_of_four_outcomes_and_only_a_pass_is_solved`, `test_a_task_without_one_of_the_four_outcomes_is_refused_at_score_and_at_verdict`, `test_only_an_evaluated_attempt_can_be_the_final_tree` |
| infrastructure failure | the server process exiting by itself (`ClaudeSessions.failure`: its code and its log's tail). The row stops there and `with_rerun` runs it once more from its first task, in `<work>/a2`. The first attempt stays in the record (`earlier_attempts`). A server found dead at teardown, after the last task's poll, is the same failure (`late_failure`, from `Stack.server_rc`, looked for again just before the server is stopped), and so is a server that dies in its bring-up (`e2e1.ServerStartFailure`, `startup_failure`). The void attempt is kept for the record only; the replacement is the row (plan rule C). A second failure makes the row invalid. A server log line saying it ran out of device memory (`server_oom`) makes the row invalid too; each task records the device's memory high-water (`peak_vram_mib`, nvidia-smi every 2 s, the whole device) | `test_an_infrastructure_failure_ends_the_row_and_reruns_it_once_with_both_attempts_kept`, `test_the_proof_of_an_infrastructure_failure_is_the_servers_exit_and_its_log`, `test_a_server_that_exits_after_the_last_poll_is_an_infrastructure_failure`, `test_a_server_that_dies_at_start_up_is_an_infrastructure_failure_and_the_row_is_rerun`, `test_a_void_attempt_stays_out_of_the_verdict_and_a_failed_replacement_is_no_gain_shown`, `test_the_device_memory_high_water_is_recorded_per_task_and_an_out_of_memory_row_is_invalid`, and in `tests/test_e2e1_harness.py` the teardown and bring-up tests |
| manifest | `manifest`: hashes of the server binary, the config, the prompt set and the source files; the model file's name, size, mtime and hash; the commit; tool versions; a host hash; every box's mount list; each raw log with its size and hash. `check_complete` names any missing field and `write_row` refuses the record | `test_the_manifest_is_complete_and_a_record_missing_a_field_is_refused` |
| evidence | each candidate has `evidence`: `shipped tests`, `model-written tests` or `compile and lint only`; the task row counts them and names the final's | `test_every_candidate_records_the_evidence_that_selected_it` |
| decision rule | `decide`, a pure function. Per pair, b = tasks only search solves, c = tasks only the baseline solves. Accept only if b - c >= 3 and c <= 1 in both pairs, and the exact two-sided sign test gives p <= 0.10 on the pooled discordant tasks. Pooling (plan rule B): d_t = (S1_t - B1_t) + (S2_t - B2_t); wins are the tasks with d_t > 0, losses those with d_t < 0, d_t = 0 is dropped. `verdict_of` refuses rows that are incomplete, invalid, unscored or not matched (same set, suite, config, engine, binary, model, sources, host, and the versions of claude, python, bwrap, strace and ruff), that are not four distinct runs, or that are evaluation rows without the whole suite | `test_the_sign_test_is_exact`, `test_the_decision_rule_on_every_small_case` (every case at 1, 2, 3 and 5 tasks against a reference written from the plan's text), `test_the_decision_rule_at_its_boundaries`, `test_the_verdict_is_given_over_four_complete_scored_matched_rows_only`, `test_the_verdict_needs_four_distinct_rows`, `test_a_partial_evaluation_suite_is_refused_at_run_and_at_verdict`, `test_rows_made_with_different_tool_versions_are_not_one_experiment`, `test_the_decision_formula_is_the_plans_on_a_golden_table`, `test_the_queue_runs_baseline_search_search_baseline_one_row_at_a_time`, `test_both_arms_have_the_same_cap_and_the_same_overrun_rule` |
| dry runs outside the 32 | `config.json` names `dry_run.file` and `dry_run.tasks`; `overlap` finds no shared task name, file name, prompt or text | `test_the_dry_run_set_is_disjoint_from_the_32_evaluation_tasks`, `test_the_dry_run_tasks_fail_as_given_and_pass_with_their_solution`, `test_real_rows_on_the_32_tasks_are_refused_until_the_config_is_frozen` |

Token counts: each task records `tokens.output` and `tokens.prompt`. On a llama.cpp row the prompt count comes from
`message_start`'s usage, since that server has no `carthage_*` counters (N5 G567). `request_s` is the sum of the
turns' wall time and `eval_cpu_s` the evaluator's CPU time; the server's GPU-busy time is not recorded.

A work directory after `run` and `score`:

    WORK/row.json            the private record (with local paths)
    WORK/a1/                 attempt 1: cand/ eval/ home/ rows/ sealed/ seal.json, the raw logs, then score/
    WORK/a1.scorer/          canary.json; after score: scoring_set.json (the canaried hidden tests), invocations.jsonl
    WORK/a2/, WORK/a2.scorer/   only after an infrastructure failure

## What is reused from the existing harness

Nothing of `e2e1.py` is copied; `evolve.py` loads it by path and calls it.

| Step | From `e2e1.py` |
|---|---|
| the box of the evaluator, and its refusal of a protected path | `box`, `PROTECTED`, `MOUNT_LOG`, `exposed` |
| the task repository | `make_repo` |
| the server, the proxy and one session | `stack`, `Stack.session`, `Stack.env`, `find_claude` |
| the hidden-test score of the sealed tree | `check_hidden`, then `score` and `continuity_of` |
| scrubbing | `scrub`, `leaks`, `snippet`, `SUBS` |
| the task set | `e2e2_tasks()` |

## The loop, per task

One wall-clock budget per task (`Budget`), the same account for both arms. Every session and every evaluation is paid
from it.

1. **Flakiness guard.** The untouched tree is evaluated `flaky_runs` times. A shipped test whose result differs between
   the runs is excluded from every later evaluation and listed in `flaky_tests`.
2. **Plan turn.** One session is asked for N distinct plans, as lines `PLAN k: ...`, and told not to edit. Its answer
   and the plans parsed from it are recorded. Plans that repeat are counted once. What it does not give is filled
   from the fixed approach list in the config. Its tree is discarded; `edited_the_tree` records whether it edited.
3. **Breadth.** One candidate per plan, each a fresh session on a fresh copy of the task, the prompt being the task's
   prompt plus `Approach: <plan>`. Decoding is exact greedy, so candidates differ only by this text.
4. **Evaluation**, in a box without network: byte-compile, lint (ruff if present, otherwise stated as absent), the
   shipped tests, the tests the agent wrote.
5. **Rejection**, by proof only: no change, a session timeout, a compile error, an evaluation that did not finish, a
   shipped test not passed, more lint findings than the untouched tree.
6. **Votes.** The test files the candidates wrote are pooled and run on the untouched tree and on every distinct
   candidate tree. A model-written test counts only if it fails on the untouched tree. It is a vote: it orders
   candidates and never rejects one. Each test's status is recorded.
7. **Behaviour.** A candidate's behaviour is the hash of its evaluator outputs and its results on every test available.
   `agreement` is the number of distinct trees that share it.
8. **Refinement.** At most `max_refine_rounds` rounds (1 by default), and only for a candidate with a concrete compiler,
   lint or test failure to feed back. No round starts once a candidate passes every check.
9. **Selection**, in this order of trust: kept by proof, shipped tests passed, votes passed, agreement, the smaller
   diff, the earlier candidate. No model scores anything.

A (tree, prompt) pair is never run twice: greedy decoding would repeat it.

The baseline arm: the plain prompt, byte for byte, with no plan turn. Then further attempts, each starting from the
previous tree with the evaluator's output, until the budget is spent or the next attempt would repeat a state. Its
final tree is the last finished attempt.

## Controls

| Control | Where | Test |
|---|---|---|
| hidden tests never reach the loop | `run_loop` takes a `PublicTask` (name, prompt, files); scoring into `work/score/` by the separate `score` step | `test_the_loop_receives_no_hidden_field`, `test_hidden_tests_are_never_in_a_candidate_or_evaluator_directory_or_a_prompt` |
| a leak is caught | `hidden_leaks` scans every directory and prompt for hidden names and content | `test_mutants_that_leak_hidden_tests_are_caught` (4 mutants) |
| the task set and the work directory are invisible in the box | `check_layout` | `test_the_task_set_and_the_work_directory_must_be_invisible_in_the_box` |
| every candidate recorded, nothing deleted | the row and `work/cand`, `work/eval` | `test_evolve_generates_by_approach_rejects_ranks_and_records_everything` |
| no home path, key or address in a record | `write_record` | `test_the_written_record_holds_no_local_path_key_or_address` |
| the same tasks, order, suite and config in both arms | `same_plan`, the `compare` command | `test_both_arms_run_the_same_tasks_in_the_same_order_and_a_failed_task_stays` |
| nothing runs outside the budget | `Budget.share`, `Deadline`, `timed_evaluate` | `test_no_session_starts_or_runs_outside_the_budget`, `test_g566_*` |
| counts derived, not set | `plan` | `test_counts_are_derived_from_the_budget_and_the_measured_figures` |
| every constant has its reason | `parse_config` | `test_the_shipped_config_names_every_constant_with_its_reason` |

## Predicted cost per task

Inputs: 2,047 output tokens per task and 15.91 tokens/s [measured], from the plain row
`research/n5/results/n34/qd/e2e2_kat_k6.json` (32 tasks, 65,494 output tokens, 4,117.4 s). The plan turn's 400 tokens
and the evaluator's 2.0 s are [estimate]. The budget of 600 s per task is [estimate] and is to be set before the config
is frozen.

| Quantity | Value | Label |
|---|---|---|
| plan turn | 400 / 15.91 = 25.1 s | [estimate] |
| one candidate | 2,047 / 15.91 + 2 x 2.0 = 132.7 s | [calc] |
| slots | floor((600 - 25.1) / 132.7) = 4 | [calc] |
| candidates | 4 (the bottom of the 4 to 10 range) | [calc] |
| refinement rounds | at most 1, run only if budget is left | config |
| output tokens per task, evolve arm | 400 + 4 x 2,047 = about 8,600 | [calc] |
| worst-case wall time per arm | 32 x 600 s = 5.33 h | [calc] |
| time for the plan turn, 4 candidates and 1 refinement | 25.1 + 5 x 132.7 = about 690 s | [calc] |

Two consequences of these figures:

- At 600 s a refinement round runs only when the candidates end earlier than the mean. The budget needed for the full
  shape is about 690 s [calc].
- A candidate's time limit starts near 143 s. The plain row's sessions took 128.7 s on average and 196.7 s at the 90th
  percentile [measured], so some candidates will be cut by their limit [estimate].

A prediction off by more than 15% against the first measured row is a model bug to explain before the comparison is
claimed.

## Limits

- The plan turn's "do not edit" is a prompt instruction. An edit is recorded and its tree is discarded.
- The evolve arm stops when a candidate passes every check, so it can leave budget unspent. The baseline stops only
  when it would repeat a state.
- An evaluation that starts before the deadline is cut at the deadline, so a task ends at most one process kill
  past its budget. The baseline arm keeps no evaluation time back: a session cut at the deadline leaves its tree
  unevaluated (`not_started`), and the final is then the last evaluated attempt.
- The canary search is for the marker's plain bytes. An encoded or split copy is not found. The hidden tests in
  `e2e2_tasks.py` itself carry no marker: that file is kept from the box by `PROTECTED` and from the loop by
  `PublicTask`.
- An infrastructure failure is the server process exiting. A GPU lost under a server that stays up is not detected.
- The server is not restarted between tasks and its prefix state is not reset.
- Each session gets a fresh home directory. This differs from the plain row, in both arms alike.
- Scoring is a separate step after the last row. A crash in the middle of a row leaves it unsealed and unscored.
- The repair figures behind `max_refine_rounds` (Olausson et al.) were read out by the coordinator and were not
  re-read here.

## Not exercised

- No row on a real model. Only the fake engine's dry run: 2 rows per arm on 2 dry-run tasks, in the order B1, S1,
  S2, B2, with no hidden-test file on disk before `score`, through `run`, `score` and `verdict`. The agent answers "Done." and edits nothing, so it exercises the server bring-up, the sessions, the
  evaluator, the seal, the scorer, the manifest and the verdict, not a candidate that changes a tree.
- The rerun after a real server death (in a row or at its start), the deadline against a real session, and an out
  of memory: all are tested with stubs only. The out-of-memory check reads the server's log text; a server that
  dies of it without saying so is an infrastructure failure instead.
- The real-model figures of the manifest (the model file's identity, the GPU name).
- The plan turn against a real model: whether the answer follows the `PLAN k:` form is unknown.
- The `--variant` options and the engines `7b`, `30b` and `llama30b`.
