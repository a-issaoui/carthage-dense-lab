# The code evolution loop and its baseline arm (plan step T1.4)

An orchestrator outside the inference engine. It drives the existing E2E harness's boxed agent several times per task
and picks one working tree per task with tools only. That tree is scored by E2E-2's hidden tests exactly as the plain
agent row is. A second arm, the baseline, gives the plain agent the same budget per task.

Files: `evolve.py` (the orchestrator), `config.json` (every count and constant, each with its reason),
`tests/test_evolve_loop.py` (the controls, with mutants).

    python3 tools/measuring_lock.py run -- python3 research/n5/results/n36/evolve/evolve.py run --arm evolve \
        --engine llama30b --config research/n5/results/n36/evolve/config.json --work /tmp/DIR --out EVOLVE.json
    ... run --arm baseline ... --out BASELINE.json
    python3 research/n5/results/n36/evolve/evolve.py compare EVOLVE.json BASELINE.json

A row on a real model is refused until `config.json` has `"frozen": true`. The fake engine's dry run needs no frozen
config.

## What is reused from the existing harness

Nothing of `e2e1.py` is copied; `evolve.py` loads it by path and calls it.

| Step | From `e2e1.py` |
|---|---|
| the server and the recording proxy | `start_server`, `Proxy`, `free_port`, `max_len`, `VramSampler` |
| one boxed agent session | `run_task` (with an empty hidden set, so it scores nothing) |
| the box of the evaluator | `box` |
| the task repository | `make_repo` |
| the hidden-test score of the final tree | `check_hidden`, then `score` and `continuity_of` |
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
| hidden tests never reach the loop | `run_loop` takes a `PublicTask` (name, prompt, files); scoring into `work/score/` after the last task's loop | `test_the_loop_receives_no_hidden_field`, `test_hidden_tests_are_never_in_a_candidate_or_evaluator_directory_or_a_prompt` |
| a leak is caught | `hidden_leaks` scans every directory and prompt for hidden names and content | `test_mutants_that_leak_hidden_tests_are_caught` (4 mutants) |
| the task set and the work directory are invisible in the box | `check_layout` | `test_the_task_set_and_the_work_directory_must_be_invisible_in_the_box` |
| every candidate recorded, nothing deleted | the row and `work/cand`, `work/eval` | `test_evolve_generates_by_approach_rejects_ranks_and_records_everything` |
| no home path, key or address in a record | `write_record` | `test_the_written_record_holds_no_local_path_key_or_address` |
| the same tasks, order, suite and config in both arms | `same_plan`, the `compare` command | `test_both_arms_run_the_same_tasks_in_the_same_order_and_a_failed_task_stays` |
| nothing runs outside the budget | `Budget.share` | `test_no_session_starts_or_runs_outside_the_budget` |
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
- The cross-runs' time is reserved from `eval_s_per_candidate`. If they take longer than reserved, a task can end
  slightly past its budget; the row's `wall_s` shows it.
- Each session gets a fresh home directory. This differs from the plain row, in both arms alike.
- Scoring happens after the last task's loop. A crash in the middle of an arm leaves no task scored.
- The repair figures behind `max_refine_rounds` (Olausson et al.) were read out by the coordinator and were not
  re-read here.

## Not exercised

- No row on a real model. Only the fake engine's dry run on 2 tasks per arm, where the agent answers "Done." and
  edits nothing: it exercises the server bring-up, the sessions, the evaluator, the scoring and the record, not a
  candidate that changes a tree.
- The plan turn against a real model: whether the answer follows the `PLAN k:` form is unknown.
- The `--variant` options and the engines `7b`, `30b` and `llama30b`.
