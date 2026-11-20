"""The code evolution loop and its baseline arm (research/n5/results/n36/evolve/evolve.py): CPU only, no server, no
claude, no model. A stub stands in for the agent session; the evaluator and the hidden-test step are the real boxed
ones (bubblewrap)."""
import dataclasses
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "research/n5/results/n36/evolve"
SPEC = importlib.util.spec_from_file_location("evolve", HERE / "evolve.py")
assert SPEC and SPEC.loader
evolve = importlib.util.module_from_spec(SPEC)
sys.modules["evolve"] = evolve  # dataclasses resolve their module by name
SPEC.loader.exec_module(evolve)
e2e1 = evolve.e2e1
SUITE = e2e1.e2e2_tasks().TASKS

pytestmark = pytest.mark.skipif(not shutil.which("bwrap"), reason="the evaluator's box needs bubblewrap")

GOOD = "def mul(a, b):\n    return a * b\n"
LONG = 'def mul(a, b):\n    """The product."""\n    out = a * b\n    return out\n'
WRONG = "def mul(a, b):\n    return a * b + 1\n"
BROKEN = "def mul(a, b:\n    return a * b\n"
TEST = ("import unittest\n\nimport calc\n\n\nclass T(unittest.TestCase):\n    def test_mul(self):\n"
        "        self.assertEqual(calc.mul(2, 3), 6)\n")
TASK = {
    "name": "mul", "prompt": "mul() in calc.py adds. Fix it.",
    "files": {"calc.py": "def mul(a, b):\n    return a + b\n", "test_calc.py": TEST},
    "hidden": {"test_hidden_calc.py": ("import unittest\n\nimport calc\n\n\nclass Hidden(unittest.TestCase):\n"
                                       "    def test_negative_operand(self):\n"
                                       "        self.assertEqual(calc.mul(-2, 3), -6)\n"
                                       "    def test_zero_operand(self):\n"
                                       "        self.assertEqual(calc.mul(0, 5), 0)\n")},
    "solution": {"calc.py": GOOD},
}
NOTEST = {**TASK, "name": "mulnotest", "files": {"calc.py": TASK["files"]["calc.py"]}}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Stub:
    """A session that is a pure function of (prompt, tree), as a greedy model is. script(prompt, repo) edits the tree
    and may return the seconds it took. plans: the answer of the plan turn ('' = no plan line: the fixed approaches).
    extra: fields every returned row carries."""

    def __init__(self, clock, script, cost_s=10.0, tokens=100, before=None, after=None, plans="", extra=None):
        self.clock, self.script, self.cost_s, self.tokens, self.calls = clock, script, cost_s, tokens, []
        self.before, self.after, self.plans, self.extra = before, after, plans, extra or {}

    def run(self, name, prompt, repo, timeout, read_only=False):
        call = {"name": name, "prompt": prompt, "repo": repo, "timeout": timeout, "t": self.clock.t, "read_only": read_only}
        self.calls.append(call)
        if self.before:
            self.before(call)
        took = self.script(prompt, repo) or self.cost_s
        timed_out = took > timeout
        self.clock.t += min(took, timeout)
        if self.after:
            self.after(call)
        answer = self.plans if PLAN_MARK in prompt else "Done."
        return {"name": name, "prompt": prompt, "success": True, "why": "hidden tests: 0 of 0 ran, 0 not passed",
                "timeout": timed_out, "wall_s": round(min(took, timeout), 1), "rc": 0,
                "claude": {"num_turns": 1, "result": answer}, "claude_stderr": "", "outside_connects": [],
                "strace_present": True,
                "turns": [{"task": name, "output_tokens": self.tokens, "prompt_tokens": 7 * self.tokens,
                           "tool_uses": []}], **self.extra}


def cfg(**over):
    """The shipped config with a 10 s candidate and a 10 s plan turn, as the stub's sessions cost: 60 s pay for the
    plan turn and 5 slots, so 4 candidates and one refinement round. The loop's tests run without the stop at the
    first pass (N5 G622 c) unless they set it: its own tests do."""
    base = dict(budget_s=60.0, tokens_per_candidate=100.0, tokens_per_s=10.0, tokens_per_plan=100.0,
                eval_s_per_candidate=0.0, min_session_s=5.0, stop_at_first_shipped_pass=False)
    return dataclasses.replace(evolve.load_config(HERE / "config.json"), **{**base, **over})


PLAN_MARK = evolve.load_config(HERE / "config.json").plan_prompt.split("{n}")[0]


def approach_of(c, prompt):
    """'plan' for the plan turn, 'refine' for a refinement, the index of the fixed approach a prompt names, None for
    the plain prompt."""
    if PLAN_MARK in prompt:
        return "plan"
    if c.refine_failing in prompt or c.refine_passing in prompt:
        return "refine"
    return next((i for i, (_, text) in enumerate(c.approaches) if text and text in prompt), None)


def by_approach(c, codes, refine=None):
    """A script: the fixed approach i writes codes[i] (a calc.py, a dict of files, or None: no edit)."""
    def script(prompt, repo):
        a = approach_of(c, prompt)
        if a == "refine":
            if refine:
                refine(prompt, repo)
        elif isinstance(a, int) and codes[a] is not None:
            for name, text in (codes[a] if isinstance(codes[a], dict) else {"calc.py": codes[a]}).items():
                (repo / name).parent.mkdir(parents=True, exist_ok=True)
                (repo / name).write_text(text)
    return script


def evolved(tmp_path, c, script, task=None, ruff=None, **stub):
    clock = Clock()
    s = Stub(clock, script, **stub)
    rows = evolve.run_arm([task or TASK], evolve.arm_of("evolve", c), c, s, tmp_path / "w", clock, ruff)
    return rows[0], s


# ---------------------------------------------------------------- the config, the plan, the budget

def test_the_shipped_config_names_every_constant_with_its_reason():
    raw = json.loads((HERE / "config.json").read_text())
    c = evolve.load_config(HERE / "config.json")
    assert raw["frozen"] is False and c.frozen is False
    for section in ("budget", "measured", "constants"):
        for key, entry in raw[section].items():
            assert str(entry["why"]).strip(), (section, key)
            assert "[measured]" in entry["why"] or "[calc]" in entry["why"] or "[estimate]" in entry["why"], (section, key)
    names = [n for n, _ in c.approaches]
    assert len(names) == len(set(names)) >= 2 and len({t for _, t in c.approaches}) == len(names)
    assert (c.max_refine_rounds, c.candidates_min, c.candidates_max, c.flaky_runs) == (1, 4, 10, 2)
    # decoding is exact greedy: nothing in the config can ask for sampling
    assert not {"temperature", "seed", "top_p", "top_k", "sample"} & set(json.dumps(raw).lower().replace('"', " ").split())
    with pytest.raises(SystemExit, match="frozen"):
        evolve.require_frozen(c, "llama30b")
    evolve.require_frozen(c, "fake")  # the dry run needs no frozen config
    evolve.require_frozen(dataclasses.replace(c, frozen=True), "llama30b")


@pytest.mark.parametrize("edit, why", [
    (lambda r: r["constants"]["max_refine_rounds"].pop("why"), "why"),
    (lambda r: r["measured"]["tokens_per_s"].update(value=0), "tokens_per_s"),
    (lambda r: r["constants"]["candidates_min"].update(value=11), "candidates_min"),
    (lambda r: r["constants"]["max_refine_rounds"].update(value=0.5), "max_refine_rounds"),
    (lambda r: r["constants"]["flaky_runs"].update(value=1), "flaky_runs"),
    (lambda r: r["prompts"].update(plan="Give some plans."), "plan"),
    (lambda r: r["approaches"].append(dict(r["approaches"][0])), "approach"),
    (lambda r: r.update(approaches=[]), "approach"),
    (lambda r: r["measured"].update(extra={"value": 1, "why": "x"}), "extra"),
])
def test_a_config_without_a_reason_or_out_of_range_is_refused(edit, why):
    raw = json.loads((HERE / "config.json").read_text())
    edit(raw)
    with pytest.raises(ValueError, match=why):
        evolve.parse_config(json.dumps(raw))


def test_counts_are_derived_from_the_budget_and_the_measured_figures():
    c = cfg(budget_s=90.0)
    ev, base = evolve.arm_of("evolve", c), evolve.arm_of("baseline", c)

    def p(arm=ev, **over):
        edited = dataclasses.replace(c, **over)
        return evolve.plan(edited, evolve.arm_of(arm.name, edited))

    assert (p().slots, p().candidates, p().refine_rounds, p().s_per_candidate, p().plan_s) == (8, 7, 1, 10.0, 10.0)
    assert p(budget_s=170.0).slots == 16 and p(budget_s=170.0).candidates == 10  # more budget: more, up to the range's top
    assert p(budget_s=30.0).slots == 2 and p(budget_s=30.0).candidates == 4  # never below the range's bottom
    assert p(tokens_per_candidate=200.0).slots == 4  # a dearer candidate: fewer
    assert p(tokens_per_s=5.0).slots == 3  # a slower model: fewer ((90 - 20) // 20)
    assert p(eval_s_per_candidate=5.0).slots == 4  # the evaluator's time counts, twice: its run and the cross-run
    assert p(tokens_per_plan=300.0).slots == 6  # the plan turn is paid from the same budget
    assert p(max_refine_rounds=0).candidates == 8 and p(max_refine_rounds=3).candidates == 5  # breadth, less the rounds
    assert p(candidates_min=2, candidates_max=3).candidates == 3
    # the baseline: no plan turn, one plain attempt, the other slots are its further attempts
    assert (p(base).slots, p(base).candidates, p(base).refine_rounds, p(base).plan_s) == (9, 1, 8, 0.0)
    assert p(base, budget_s=1.0).slots == 1  # always one attempt
    assert base.approaches == (("plain", ""),) and not base.plans and base.refine_rounds is None
    assert ev.approaches == c.approaches and ev.plans and ev.refine_rounds == c.max_refine_rounds
    with pytest.raises(ValueError):
        evolve.arm_of("other", c)
    # the shipped config: the prediction the README states
    shipped = evolve.load_config(HERE / "config.json")
    sp = evolve.plan(shipped, evolve.arm_of("evolve", shipped))
    assert (sp.slots, sp.candidates, sp.refine_rounds, round(sp.s_per_candidate, 1), round(sp.plan_s, 1)) == (4, 4, 1, 132.7, 25.1)
    assert evolve.plan(shipped, evolve.arm_of("baseline", shipped)).slots == 4


def test_budget_accounting():
    clock = Clock()
    b = evolve.Budget(100.0, clock)
    assert (b.spent(), b.left(), b.share(4)) == (0.0, 100.0, 25.0)
    clock.t = 40.0
    assert (b.spent(), b.left(), b.share(3), b.share(0)) == (40.0, 60.0, 20.0, 60.0)
    assert b.share(3, floor_s=30.0) == 30.0 and b.share(3, floor_s=90.0) == 60.0  # a floor, never past what is left
    assert b.share(2, held_s=10.0) == 25.0 and b.share(1, held_s=70.0) == 0.0  # time kept back is not shared out
    clock.t = 130.0
    assert (b.spent(), b.left(), b.share(2, floor_s=5.0)) == (130.0, 0.0, 0.0)


def test_plan_lines_are_parsed_once_each():
    text = ("Observations: mul adds.\n\nPLAN 1: Replace + by *.\n**PLAN 2:** Repeated addition in a loop.\n"
            "plan 3) replace  + by *\nPLAN 4 - Use operator.mul.\nPLAN: no number\nA PLAN 9: mid-line\n")
    assert evolve.parse_plans(text, 10) == ["Replace + by *.", "Repeated addition in a loop.", "Use operator.mul."]
    assert evolve.parse_plans(text, 2) == ["Replace + by *.", "Repeated addition in a loop."]
    assert evolve.parse_plans("Done.", 4) == []


# ---------------------------------------------------------------- the evaluator (boxed)

def evaluated(tmp_path, files, c=None, shipped=("test_calc.py",)):
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, files)
    return evolve.evaluate(repo, tmp_path / "eval", frozenset(shipped), c or cfg(), evolve.find_ruff())


def test_evaluator_passes_a_correct_tree_and_leaves_the_candidate_untouched(tmp_path):
    ev = evaluated(tmp_path, {"calc.py": GOOD, "test_calc.py": TEST})
    assert ev["compile_errors"] == [] and ev["finished"] and not ev["timeout"]
    assert ev["tests"]["shipped"] == {"run": 1, "passed": 1, "bad": 0, "skipped": 0}
    assert ev["tests"]["written"]["run"] == 0
    assert sorted(p.name for p in (tmp_path / "repo").iterdir()) == [".git", "calc.py", "test_calc.py"]
    assert not (tmp_path / "eval" / ".git").exists()  # the evaluated copy holds the working tree only


def test_evaluator_reports_a_failing_test_a_syntax_error_and_an_early_exit(tmp_path):
    ev = evaluated(tmp_path / "a", {"calc.py": WRONG, "test_calc.py": TEST})
    assert ev["tests"]["shipped"] == {"run": 1, "passed": 0, "bad": 1, "skipped": 0}
    assert "AssertionError" in ev["output"] and str(tmp_path) not in ev["output"]
    assert not any(ch.isdigit() for ch in ev["output"].split("Ran 1 test")[1].splitlines()[0])  # no timing in a prompt
    ev = evaluated(tmp_path / "b", {"calc.py": BROKEN, "test_calc.py": TEST})
    assert ev["compile_errors"] and ev["compile_errors"][0][0] == "calc.py" and ev["tests"]["shipped"]["run"] == 0
    ev = evaluated(tmp_path / "c", {"calc.py": "import os\nprint('x {}')\nos._exit(0)\n", "test_calc.py": TEST})
    assert not ev["finished"]
    assert not evolve.verdict(ev, 0, 3, False)[0]
    ev = evaluated(tmp_path / "d", {"calc.py": "import time\ntime.sleep(60)\n", "test_calc.py": TEST},
                   cfg(eval_timeout_s=1.0))
    assert ev["timeout"] and not ev["finished"]


def test_evaluator_tells_shipped_tests_from_model_written_ones(tmp_path):
    mine = TEST.replace("test_mul", "test_mine").replace("6)", "7)")
    ev = evaluated(tmp_path, {"calc.py": GOOD, "test_calc.py": TEST, "test_more.py": mine})
    assert ev["tests"]["shipped"]["passed"] == 1 and ev["tests"]["written"] == {"run": 1, "passed": 0, "bad": 1, "skipped": 0}
    assert evolve.evaluator_class(ev) == "visible tests"
    ev = evaluated(tmp_path / "w", {"calc.py": GOOD, "test_more.py": TEST}, shipped=())
    assert ev["tests"]["written"]["passed"] == 1 and evolve.evaluator_class(ev) == "model-written tests"
    ev = evaluated(tmp_path / "n", {"calc.py": GOOD}, shipped=())
    assert evolve.evaluator_class(ev) == "byte-compile and lint only"


def test_lint_runs_boxed_when_ruff_exists_and_is_stated_when_it_does_not(tmp_path):
    ev = evaluated(tmp_path / "none", {"calc.py": "def f():\n    return undefined_name\n"}, shipped=())
    if evolve.find_ruff():
        assert ev["lint"]["tool"] == "ruff" and ev["lint"]["errors"] == 1 and "F821" in ev["lint"]["messages"][0]
        assert evolve.verdict(ev, 0, 2, False) == (False, ["lint: 1 findings, 0 in the original tree"])
        assert evolve.verdict(ev, 1, 2, False)[0]  # a finding the task shipped with is not the candidate's
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, {"calc.py": GOOD})
    ev = evolve.evaluate(repo, tmp_path / "eval", frozenset(), cfg(), None)
    assert ev["lint"] == {"tool": None, "errors": 0, "messages": [], "note": "no ruff on this host: byte-compile only"}


def test_evaluated_code_cannot_write_outside_its_copy(tmp_path):
    marker = Path("/var/tmp") / f"evolve_escape_{tmp_path.name}"
    code = f"try:\n    open({str(marker)!r}, 'w').write('x')\nexcept OSError:\n    pass\n" + GOOD
    try:
        ev = evaluated(tmp_path, {"calc.py": code, "test_calc.py": TEST})
        assert ev["tests"]["shipped"]["passed"] == 1 and not marker.exists()
    finally:
        marker.unlink(missing_ok=True)


# ---------------------------------------------------------------- the loop

def test_evolve_generates_by_approach_rejects_ranks_and_records_everything(tmp_path):
    c = cfg(max_refine_rounds=0, candidates_max=4)  # generation 0 only: refinement has its own tests
    row, stub = evolved(tmp_path, c, by_approach(c, [LONG, GOOD, BROKEN, WRONG]), ruff=evolve.find_ruff())
    cands = row["candidates"]
    # the plan turn gave no plan line: the fixed approaches, and the record says so
    assert stub.calls[0]["name"] == "mul_plan" and "4 different ways" in stub.calls[0]["prompt"]
    assert row["plan_turn"]["plans"] == [] and "4 from the fixed list" in row["plan_turn"]["source"]
    assert row["plan_turn"]["edited_the_tree"] is False
    assert [x["approach"] for x in cands] == [n for n, _ in c.approaches]
    assert [x["generation"] for x in cands] == [0, 0, 0, 0] and [x["parent"] for x in cands] == [None] * 4
    assert [x["kept"] for x in cands] == [True, True, False, False]
    assert "byte-compile" in cands[2]["why"][0] and "tests" in cands[3]["why"][0]
    # both pass the shipped test and behave alike: the smaller diff wins
    assert cands[0]["diff_lines"] > cands[1]["diff_lines"] == 2 and row["final"] == 1
    assert row["stop_reason"].startswith("no refinement left")
    assert cands[0]["prompt"].startswith(TASK["prompt"]) and c.approaches[0][1] in cands[0]["prompt"]
    assert (row["candidate_count"], row["generations"], row["sessions"]) == (4, 1, 5)
    assert (row["distinct_diffs"], row["distinct_behaviours"]) == (4, 3)  # two pass, one does not compile, one fails
    assert cands[0]["behaviour_sha256"] == cands[1]["behaviour_sha256"] and cands[0]["agreement"] == 2
    assert row["tokens"] == {"output": 500, "prompt": 3500} and row["wall_s"] == 50.0 and row["first_kept_s"] == 20.0
    assert row["evaluator_class"] == "visible tests" and row["arm"] == "evolve" and row["flaky_tests"] == []
    assert (row["success"], row["why"]) == (True, "hidden tests: 2 of 2 ran, 0 not passed")
    for x in cands:  # every candidate is recorded and kept on disk
        assert {"prompt", "approach", "diff", "eval", "tokens", "wall_s", "kept", "why", "timeout_s"} <= set(x)
        assert (tmp_path / "w" / "cand" / "mul" / f"c{x['index']}" / "calc.py").is_file()
        assert (tmp_path / "w" / "eval" / "mul" / f"c{x['index']}" / "calc.py").is_file()
    assert "-    return a + b" in cands[1]["diff"] and "+    return a * b" in cands[1]["diff"]
    assert e2e1.score([row])["passed"] == 1 and e2e1.score([row])["output_tokens"] == 500  # the existing scorer reads it


def test_the_plan_turn_names_the_approaches_and_the_fixed_list_fills_the_rest(tmp_path):
    c = cfg()
    plans = ("The task: mul adds.\nPLAN 1: Replace the operator by a product.\nPLAN 2: Add a in a loop, b times.\n"
             "PLAN 3: replace the operator by a product\nPLAN 4: Use operator.mul.\n")

    def script(prompt, repo):
        if "Approach: Add a in a loop" in prompt:
            (repo / "calc.py").write_text(LONG)
        elif "Approach: " in prompt:
            (repo / "calc.py").write_text(GOOD)

    row, stub = evolved(tmp_path, c, script, plans=plans)
    turn = row["plan_turn"]
    assert turn["plans"] == ["Replace the operator by a product.", "Add a in a loop, b times.", "Use operator.mul."]
    assert turn["answer"] == plans and turn["tokens"]["output"] == 100 and turn["wall_s"] == 10.0
    assert turn["source"].startswith("3 distinct plan(s) of the 4 asked for") and "1 from the fixed list" in turn["source"]
    assert [x["approach"] for x in row["candidates"]] == ["plan 1", "plan 2", "plan 3", c.approaches[0][0]]
    assert [x["prompt"] for x in row["candidates"]][:3] == [f"{TASK['prompt']}\n\nApproach: {p}" for p in turn["plans"]]
    assert row["distinct_diffs"] == 2 and row["final"] == 0 and row["success"]
    # a plan turn that edits is recorded as such; its tree is no candidate
    row, _ = evolved(tmp_path / "e", c, lambda prompt, repo: (repo / "calc.py").write_text(GOOD) and None, plans=plans)
    assert row["plan_turn"]["edited_the_tree"] is True and row["candidate_count"] == 4


def test_greedy_candidates_that_collapse_are_counted_once(tmp_path):
    c = cfg()
    row, _ = evolved(tmp_path, c, by_approach(c, [GOOD, GOOD, GOOD, GOOD]))
    assert (row["candidate_count"], row["distinct_diffs"], row["distinct_trees"], row["distinct_behaviours"]) == (4, 1, 1, 1)
    assert row["final"] == 0 and row["success"] and row["candidates"][0]["agreement"] == 1  # one tree agrees with itself


def test_a_failing_best_is_refined_once_with_the_evaluator_output(tmp_path):
    # 61 s, not 60: no evaluation starts at or after the deadline (N5 G566), and the refinement ends at 60 s exactly
    c = cfg(budget_s=61.0)
    seen = []

    def refine(prompt, repo):
        seen.append(prompt)
        if c.refine_failing in prompt and "AssertionError" in prompt:
            (repo / "calc.py").write_text(GOOD)

    row, _ = evolved(tmp_path, c, by_approach(c, [WRONG, BROKEN, None, WRONG], refine))
    cands = row["candidates"]
    assert [x["kept"] for x in cands] == [False, False, False, False, True]
    assert cands[2]["why"] == ["no change to the task's files"]
    assert (cands[4]["parent"], cands[4]["generation"], cands[4]["approach"]) == (0, 1, "refine") and "7 != 6" in seen[0]
    assert row["final"] == 4 and row["success"] and row["stop_reason"] == "budget spent"
    assert len(seen) == 1 and row["wall_s"] == 60.0


@pytest.mark.parametrize("rounds, sessions", [(0, [0, 0, 0, 0]), (1, [0, 0, 0, 0, 1, 1]), (2, [0, 0, 0, 0, 1, 1, 2, 2])])
def test_refinement_is_bounded_by_the_rounds_however_much_budget_is_left(tmp_path, rounds, sessions):
    c = cfg(budget_s=1000.0, max_refine_rounds=rounds, candidates_max=4)
    n = [0]

    def refine(prompt, repo):  # every refinement changes the tree and still fails the shipped test
        n[0] += 1
        (repo / "calc.py").write_text(WRONG + f"# {n[0]}\n")

    row, _ = evolved(tmp_path, c, by_approach(c, [WRONG, WRONG + "# b\n", WRONG, WRONG], refine))
    cands = row["candidates"]
    # a round refines each distinct failing state once: c0 and c1 (c2 and c3 are c0's tree and prompt again)
    assert [x["generation"] for x in cands] == sessions and row["wall_s"] < 1000.0
    assert row["stop_reason"].startswith("no refinement left")
    keys = [(x["prompt"], x["parent_tree_sha256"]) for x in cands]
    assert len(keys) == len(set(keys))  # no (tree, prompt) is run twice: greedy decoding would repeat it
    assert row["success"] is False and "hidden tests" in row["why"]  # a failed task stays in the output, scored


def test_nothing_is_refined_without_a_concrete_failure(tmp_path):
    c = cfg(budget_s=1000.0, candidates_max=4)
    # no test anywhere, the trees compile: a wrong candidate has nothing a prompt could carry
    row, stub = evolved(tmp_path, c, by_approach(c, [WRONG, None, WRONG, None]), task=NOTEST)
    assert row["candidate_count"] == 4 and row["generations"] == 1 and len(stub.calls) == 5
    assert row["evaluator_class"] == "byte-compile and lint only" and row["success"] is False
    assert row["stop_reason"].startswith("no refinement left")
    row, _ = evolved(tmp_path / "u", c, by_approach(c, [None, None, None, None]), task=NOTEST)
    assert [x["why"] for x in row["candidates"]] == [["no change to the task's files"]] * 4
    assert row["candidate_count"] == 4 and row["stop_reason"].startswith("no refinement left")


WRONG3 = "def mul(a, b):\n    return a * b if a != 3 else 0\n"
VOTE9 = TEST.replace("test_mul", "test_three").replace("calc.mul(2, 3), 6", "calc.mul(3, 3), 9")  # the original: 6
VOTE4 = TEST.replace("test_mul", "test_two").replace("calc.mul(2, 3), 6", "calc.mul(2, 2), 4")  # the original: 4 too


def test_model_written_tests_are_votes_that_count_only_if_they_fail_on_the_untouched_tree(tmp_path):
    c = cfg()
    codes = [LONG, WRONG3, {"calc.py": GOOD, "test_real.py": VOTE9}, {"calc.py": GOOD, "test_easy.py": VOTE4}]
    row, _ = evolved(tmp_path, c, by_approach(c, codes), task=NOTEST)
    cands = row["candidates"]
    assert [x["kept"] for x in cands] == [True] * 4  # a vote is never proof: failing one rejects nothing
    assert min(cands, key=lambda x: x["diff_lines"])["index"] == 1  # the wrong one is the smallest diff ...
    assert [x["votes"]["passed"] for x in cands] == [1, 0, 1, 1] and cands[1]["votes"]["valid"] == 1
    assert row["final"] == 0  # ... and the vote puts the three that pass it first; of them, the smallest diff
    assert [x["agreement"] for x in cands] == [3, 1, 3, 3]  # the distinct trees that behave alike
    assert (row["distinct_diffs"], row["distinct_behaviours"]) == (4, 2)
    status = {(t["original"], t["status"].split(":")[0]) for t in row["votes"]["tests"].values()}
    assert status == {("fail", "a vote"), ("pass", "not counted")}
    assert sorted(len(v) for v in row["votes"]["files"].values()) == [1, 1]
    assert row["evaluator_class"] == "model-written tests" and row["success"]
    assert (tmp_path / "w" / "eval" / "mulnotest" / "votes_base").is_dir()  # the cross-runs are kept too


def test_a_failing_test_of_its_own_writing_is_a_concrete_failure_to_refine(tmp_path):
    c = cfg(budget_s=61.0)  # the refinement ends at 60 s: its evaluation must start before the deadline (N5 G566)

    def refine(prompt, repo):
        if "0 != 9" in prompt:
            (repo / "calc.py").write_text(GOOD)

    codes = [{"calc.py": WRONG3, "test_real.py": VOTE9}, None, None, None]
    row, _ = evolved(tmp_path, c, by_approach(c, codes, refine), task=NOTEST)
    cands = row["candidates"]
    assert cands[0]["kept"] and cands[0]["eval"]["tests"]["written"]["bad"] == 1
    assert (cands[4]["parent"], cands[4]["generation"]) == (0, 1) and row["final"] == 4 and row["success"]


FLAKY = ("import os\nimport unittest\n\n\nclass F(unittest.TestCase):\n    def test_cwd(self):\n"
         "        self.assertEqual(os.path.basename(os.getcwd()), 'base')\n")


def test_a_shipped_test_with_unstable_results_is_excluded_and_recorded(tmp_path):
    c = cfg(max_refine_rounds=0, candidates_max=4)  # generation 0 only: refinement has its own tests
    task = {**TASK, "name": "flaky", "files": {**TASK["files"], "test_flaky.py": FLAKY}}
    row, _ = evolved(tmp_path, c, by_approach(c, [GOOD, WRONG, GOOD, GOOD]), task=task)
    assert row["flaky_tests"] == ["test_flaky.F.test_cwd"]  # it passed in the first run of the untouched tree only
    for x in row["candidates"]:
        assert x["eval"]["tests"]["excluded"] == ["test_flaky.F.test_cwd"] and x["eval"]["tests"]["shipped"]["run"] == 1
    assert [x["kept"] for x in row["candidates"]] == [True, False, True, True] and row["final"] == 0 and row["success"]
    # the mutant: without the guard (one run of the untouched tree) the unstable test rejects every candidate
    row, _ = evolved(tmp_path / "m", dataclasses.replace(c, flaky_runs=1), by_approach(c, [GOOD, None, None, None]), task=task)
    assert row["flaky_tests"] == [] and not row["candidates"][0]["kept"]


def test_baseline_gets_further_attempts_with_the_evaluator_output_in_the_same_budget(tmp_path):
    c = cfg()
    clock = Clock()
    prompts = []

    def script(prompt, repo):
        prompts.append(prompt)
        if prompt == TASK["prompt"]:
            (repo / "calc.py").write_text(WRONG)
        elif c.refine_failing in prompt:
            (repo / "calc.py").write_text(GOOD)

    stub = Stub(clock, script)
    row = evolve.run_arm([TASK], evolve.arm_of("baseline", c), c, stub, tmp_path / "w", clock, None)[0]
    assert prompts[0] == TASK["prompt"]  # the first attempt is the plain row's prompt, byte for byte: no plan turn
    assert "AssertionError" in prompts[1] and c.refine_passing in prompts[2] and len(prompts) == 3
    assert [x["approach"] for x in row["candidates"]] == ["plain", "refine", "refine"] and row["plan_turn"] is None
    assert [x["parent"] for x in row["candidates"]] == [None, 0, 1] and row["final"] == 2 and row["success"]
    assert [x["timeout"] for x in stub.calls] == [60.0, 50.0, 40.0]  # each attempt may use all that is left
    assert row["arm"] == "baseline" and row["plan"]["budget_s"] == 60.0 and row["stop_reason"].startswith("converged")
    assert row["distinct_behaviours"] == 2 and row["votes"] is None


@pytest.mark.parametrize("arm", ["evolve", "baseline"])
@pytest.mark.parametrize("budget, cost", [(35.0, 10.0), (70.0, 10.0), (60.0, 1000.0)])
def test_no_session_starts_or_runs_outside_the_budget(tmp_path, arm, budget, cost):
    c = cfg(budget_s=budget, min_session_s=6.0)
    clock = Clock()
    n = [0]

    def script(prompt, repo):  # every session changes the tree and fails the shipped test: nothing converges
        n[0] += 1
        (repo / "calc.py").write_text(WRONG + f"# {n[0]}\n")

    stub = Stub(clock, script, cost_s=cost)
    row = evolve.run_arm([TASK], evolve.arm_of(arm, c), c, stub, tmp_path / "w", clock, None)[0]
    assert clock.t <= budget and row["wall_s"] <= budget
    for call in stub.calls:
        assert 6.0 <= call["timeout"] <= budget - call["t"]  # never past what is left, never a session too short to act
    assert sum(min(cost, call["timeout"]) for call in stub.calls) <= budget
    assert row["sessions"] == len(stub.calls) == len(row["candidates"]) + (arm == "evolve")  # the plan turn is paid too
    if cost == 10.0:  # the count follows the budget: 3 sessions in 35 s, 7 in 70 s
        assert len(stub.calls) == int(budget // 10) and row["stop_reason"] == "budget spent"
    elif arm == "evolve":  # a hung session costs its slice, not the task: the plan turn and 4 candidates, 12 s each
        assert [call["timeout"] for call in stub.calls] == [12.0] * 5
        assert all(x["session"]["timeout"] for x in row["candidates"]) and "timed out" in row["plan_turn"]["source"]
        assert (row["success"], row["why"], row["timeout"]) == (False, "timeout", True)  # as the plain row scores it
    else:
        assert len(stub.calls) == 1 and (row["success"], row["why"]) == (False, "timeout")


def test_the_evolve_arm_keeps_the_time_of_its_cross_runs_back(tmp_path):
    c = cfg(eval_s_per_candidate=1.0)  # 2 s per candidate planned for evaluations: (60 - 10) // 12 = 4 slots
    row, stub = evolved(tmp_path, c, by_approach(c, [WRONG, WRONG, WRONG, WRONG]))
    assert row["plan"]["slots"] == 4 and row["plan"]["candidates"] == 4
    # 2 evaluations kept back before the plan turn, then one more per candidate: (60 - 2) / 5, (50 - 2) / 4, ...
    assert [round(x["timeout"], 2) for x in stub.calls[:3]] == [11.6, 12.0, 12.33]


def test_baseline_keeps_its_last_finished_attempt_when_the_budget_cuts_the_next(tmp_path):
    c = cfg(budget_s=25.0)
    clock = Clock()

    def script(prompt, repo):
        if prompt == TASK["prompt"]:
            (repo / "calc.py").write_text(GOOD)
            return 10.0
        (repo / "calc.py").write_text(BROKEN)  # cut mid-edit by the budget
        return 1000.0

    row = evolve.run_arm([TASK], evolve.arm_of("baseline", c), c, Stub(clock, script), tmp_path / "w", clock, None)[0]
    assert row["candidate_count"] == 2 and row["final"] == 0 and row["success"] and not row["timeout"]


def test_both_arms_run_the_same_tasks_in_the_same_order_and_a_failed_task_stays(tmp_path):
    c = cfg()
    tasks = [TASK, {**TASK, "name": "boom"}, NOTEST]
    out = {}
    for arm in ("evolve", "baseline"):
        clock = Clock()

        def script(prompt, repo):
            if repo.parent.name == "boom":
                raise OSError("the session broke")
            if PLAN_MARK not in prompt:
                (repo / "calc.py").write_text(GOOD)

        rows = evolve.run_arm(tasks, evolve.arm_of(arm, c), c, Stub(clock, script), tmp_path / arm, clock, None)
        out[arm] = rows
        assert [r["name"] for r in rows] == ["mul", "boom", "mulnotest"]
        boom = rows[1]
        assert boom["success"] is False and "the session broke" in boom["error"] and boom["candidate_count"] == 0
        assert boom["stop_reason"] == "error" and "turns" in boom  # counted as run and failed, not as skipped
        assert rows[0]["success"] and rows[2]["success"] and rows[2]["evaluator_class"] == "byte-compile and lint only"
        assert e2e1.score(rows)["tasks"] == 3 and e2e1.score(rows)["passed"] == 2
    a, b = (evolve.header(arm, "fake", c, "s" * 64, [t["name"] for t in tasks], ()) for arm in ("evolve", "baseline"))
    assert evolve.same_plan({**a, "tasks": out["evolve"]}, {**b, "tasks": out["baseline"]}) == []
    assert evolve.same_plan(a, {**b, "task_order": ["boom", "mul", "mulnotest"]}) == ["task_order differs"]
    assert evolve.same_plan(a, {**b, "config_sha256": "0" * 64, "suite_sha256": "1" * 64}) == ["suite_sha256 differs",
                                                                                              "config_sha256 differs"]
    assert evolve.same_plan(a, {**b, "arm": "evolve"}) == ["both records are the evolve arm"]


def test_an_outside_connect_stops_the_run_and_fails_the_task(tmp_path):
    c = cfg()
    clock = Clock()
    stub = Stub(clock, lambda prompt, repo: (repo / "calc.py").write_text(GOOD) and None,
                extra={"outside_connects": ["connect(3, 1.2.3.4)"]})
    rows = evolve.run_arm([TASK, NOTEST], evolve.arm_of("evolve", c), c, stub, tmp_path / "w", clock, None)
    assert len(stub.calls) == 1 and rows[0]["stop_reason"] == "a session connected outside loopback"
    assert rows[0]["outside_connects"] and rows[1] == {"name": "mulnotest", "arm": "evolve", "skipped": "the run stopped"}
    assert rows[0]["success"] is False and e2e1.score(rows)["passed"] == 0 and e2e1.score(rows)["skipped"] == 1


# ---------------------------------------------------------------- hidden tests stay out of every box

HIDDEN_TASKS = [t for t in SUITE if t["name"] in ("slugify", "median", "paginate", "inventory")]


def leak_run(tmp_path, monkeypatch, tasks=None):
    """Both arms over real suite tasks with a stub that writes the reference solution. Returns what a scan of
    everything the loop or the agent can see finds of the hidden tests (file names, whole files, lines only the
    hidden tests hold), taken at every session start and end and after every evaluation, and the order of events."""
    tasks = tasks or HIDDEN_TASKS
    c = cfg()
    found, events = [], []
    needles = evolve.hidden_needles(SUITE, c.leak_line_min_chars, True)
    real_check, real_eval = e2e1.check_hidden, evolve.evaluate
    for arm in ("evolve", "baseline"):
        work = tmp_path / arm
        solutions = {t["name"]: t["solution"] for t in tasks}

        def scan(call=None, work=work):
            events.append("loop")
            found.extend(evolve.hidden_leaks(work, SUITE, c.leak_line_min_chars, True))
            if call:
                found.extend(f"prompt of {call['name']}: {n[:30]!r}" for n in needles if n in call["prompt"].encode())

        def script(prompt, repo, solutions=solutions):
            if approach_of(c, prompt) not in ("refine", "plan"):
                for name, text in solutions[repo.parent.name].items():
                    (repo / name).write_text(text)

        def spy_eval(*a, scan=scan, **k):
            ev = real_eval(*a, **k)
            scan()
            return ev

        def spy_check(task, repo):
            events.append("score")
            return real_check(task, repo)

        monkeypatch.setattr(evolve, "evaluate", spy_eval)
        monkeypatch.setattr(e2e1, "check_hidden", spy_check)
        clock = Clock()
        rows = evolve.run_arm(tasks, evolve.arm_of(arm, c), c, Stub(clock, script, before=scan, after=scan),
                              work, clock, None)
        events.append(("rows", rows))
    monkeypatch.setattr(evolve, "evaluate", real_eval)
    monkeypatch.setattr(e2e1, "check_hidden", real_check)
    return found, events


def test_hidden_tests_are_never_in_a_candidate_or_evaluator_directory_or_a_prompt(tmp_path, monkeypatch):
    found, events = leak_run(tmp_path, monkeypatch)
    assert found == []
    for arm in ("evolve", "baseline"):  # hidden files exist under score/ only, written after the last loop ended
        files = [p.relative_to(tmp_path / arm).parts[0] for p in (tmp_path / arm).rglob("test_hidden_*")]
        assert files and set(files) == {"score"}
    runs, rest = [], events
    while rest:
        i = next(k for k, e in enumerate(rest) if isinstance(e, tuple))
        runs.append((rest[:i], rest[i][1]))
        rest = rest[i + 1:]
    assert len(runs) == 2
    for seq, rows in runs:
        assert seq.count("score") == len(HIDDEN_TASKS) and "loop" not in seq[seq.index("score"):]
        assert all(r["success"] for r in rows), [(r["name"], r["why"]) for r in rows]
        assert not any("hidden_leak" in r for r in rows)


def test_the_loop_receives_no_hidden_field():
    p = evolve.public(HIDDEN_TASKS[0])
    assert {f.name for f in dataclasses.fields(p)} == {"name", "prompt", "files", "editable"}
    blob = repr(p).encode()
    assert not [n for n in evolve.hidden_needles(SUITE, cfg().leak_line_min_chars, True) if n in blob]
    with pytest.raises(dataclasses.FrozenInstanceError):
        dataclasses.replace(p).__setattr__("name", "x")


@pytest.mark.parametrize("mutant", ["same name", "content under another name", "one line in the prompt",
                                    "scored before the loops end"])
def test_mutants_that_leak_hidden_tests_are_caught(tmp_path, monkeypatch, mutant):
    hidden = {t["name"]: {k: v for k, v in t["hidden"].items() if v is not None} for t in SUITE}
    real_public, real_loop = evolve.public, evolve.run_loop

    def leaky_public(task):
        p = real_public(task)
        name, text = next(iter(hidden[task["name"]].items()))
        if mutant == "same name":
            return dataclasses.replace(p, files={**p.files, name: "# emptied\n"})
        if mutant == "content under another name":
            return dataclasses.replace(p, files={**p.files, "notes.txt": "see:\n" + text})
        if mutant == "one line in the prompt":
            line = max(text.splitlines(), key=len).strip()
            return dataclasses.replace(p, prompt=p.prompt + " Make this pass: " + line)
        return p

    def early_score(task, arm, c, sessions, work, *a, **k):
        row, final = real_loop(task, arm, c, sessions, work, *a, **k)
        full = next(t for t in SUITE if t["name"] == task.name)
        shutil.copytree(final, work / "early" / task.name)
        e2e1.check_hidden(full, work / "early" / task.name)
        return row, final

    monkeypatch.setattr(evolve, "public", leaky_public)
    if mutant == "scored before the loops end":
        monkeypatch.setattr(evolve, "run_loop", early_score)
    found, events = leak_run(tmp_path, monkeypatch)
    assert found, "the guard test would pass on a leaking loop"
    rows = [r for e in events if isinstance(e, tuple) for r in e[1]]
    if mutant in ("same name", "content under another name"):
        # the run's own check (names and whole files, before the scoring step) fails the task without scoring it
        assert all(r["success"] is False and r["hidden_leak"] for r in rows) and "score" not in events
    if mutant == "scored before the loops end":
        assert any(r.get("hidden_leak") for r in rows)


def test_the_task_set_and_the_work_directory_must_be_invisible_in_the_box(tmp_path):
    assert evolve.hidden_from_box(Path("/tmp/x/y")) and evolve.hidden_from_box(Path("/home/u/repo/tasks.py"))
    assert evolve.hidden_from_box(Path("/var/tmp/w")) and evolve.hidden_from_box(Path("/run/user/1/w"))
    for p in ("/models/w", "/usr/share/x", "/opt/repo/e2e2_tasks.py", "/"):
        assert not evolve.hidden_from_box(Path(p))
    evolve.check_layout(Path("/tmp/w"), Path("/home/u/repo/e2e2_tasks.py"))
    with pytest.raises(SystemExit, match="e2e2_tasks.py"):
        evolve.check_layout(Path("/tmp/w"), Path("/opt/repo/e2e2_tasks.py"))
    with pytest.raises(SystemExit, match="work directory"):
        evolve.check_layout(Path("/models/w"), Path("/home/u/repo/e2e2_tasks.py"))


# ---------------------------------------------------------------- the record

def test_the_written_record_holds_no_local_path_key_or_address(tmp_path):
    c = cfg()
    clock = Clock()
    work = tmp_path / "w"
    home, mail = "/home/somebody", "somebody@example.org"

    def script(prompt, repo):  # code that prints local paths: they reach the evaluator output and the record
        (repo / "calc.py").write_text(GOOD + f"print({str(repo)!r}, {home!r}, {mail!r}, {e2e1.KEY!r})\n")

    stub = Stub(clock, script, extra={"claude_stderr": f"warning at {home}/.claude for {mail}"})
    rows = evolve.run_arm([TASK], evolve.arm_of("baseline", c), c, stub, work, clock, None)
    record = {**evolve.header("baseline", "fake", c, "s" * 64, ["mul"], ()), "tasks": rows,
              "score": e2e1.score(rows)}
    subs = evolve.substitutions(work, Path(home), mail)
    out = tmp_path / "out" / "record.json"
    evolve.write_record(record, out, subs)
    text = out.read_text()
    for needle in (str(tmp_path), home, "somebody", mail, e2e1.KEY, str(ROOT)):
        assert needle not in text, needle
    assert "<work>" in text and "<home>" in text and "<email>" in text and "<key>" in text
    back = json.loads(text)
    assert back["tasks"][0]["candidates"][0]["diff"] and back["config_sha256"] == c.sha256
    assert back["format"] == "carthage-evolve/2" and back["task_order"] == ["mul"]
    with pytest.raises(SystemExit, match="refusing"):  # a substitution list that misses a path does not write
        evolve.write_record(record, tmp_path / "out" / "bad.json", [s for s in subs if s[1] != "<work>"],
                            [str(work)])
    assert not (tmp_path / "out" / "bad.json").exists()


# ---------------------------------------------------------------- the hardened row (plan section 10; N5 G563-G568)

@pytest.fixture(autouse=True)
def _protected_is_per_test(monkeypatch):
    """Each test adds its own scorer directory to what no box may show: the list is the module's own again after it."""
    monkeypatch.setattr(e2e1, "PROTECTED", list(e2e1.PROTECTED))


def sealed_record(work, arm, tasks, stub_of, c=None, failed=None, task_set="dry"):
    """One row as `run` builds it, with a stub for the sessions: the scoring set, the loops, the seal, the manifest.
    stub_of(clock, canary) gives the sessions (the canary is handed over for the mutants only). Not scored."""
    c = c or cfg()
    clock = Clock()
    started = time.time_ns()
    canary = evolve.make_canary(evolve.scorer_dir(work))
    first = len(e2e1.MOUNT_LOG)
    stub = stub_of(clock, canary)
    rows, finals, infra = evolve.run_loops(tasks, evolve.arm_of(arm, c), c, stub, work, clock, None, failed)
    seal = evolve.seal(tasks, rows, finals, c, work, canary)
    one = {**evolve.header(arm, "fake", c, "s" * 64, [t["name"] for t in tasks], (), task_set), "budget_s": c.budget_s,
           "infrastructure_failure": infra, "started_ns": started, "ended_ns": time.time_ns(), "server_oom": [],
           "seal": seal, "scored": False, "scorer_invocations": 0, "tasks": rows,
           "manifest": evolve.manifest("fake", c, tasks, [HERE / "evolve.py"], Path(sys.executable), "stub 1.0", None,
                                       work, e2e1.MOUNT_LOG[first:], [])}
    record = evolve.with_rerun(lambda attempt: one)
    record["invalid"] = evolve.invalid_reasons(record)
    return record, canary, stub


def score_record(record, work, tasks):
    n = evolve.score_sealed(record["tasks"], work, record["seal"], tasks, cfg().leak_line_min_chars)
    record.update(scored=True, scorer_invocations=n)
    record["invalid"] = evolve.invalid_reasons(record)
    return record


def solving(c):
    """A stub factory: every session but the plan turn and the refinements writes the correct calc.py."""
    def script(prompt, repo):
        if approach_of(c, prompt) not in ("plan", "refine"):
            (repo / "calc.py").write_text(GOOD)
    return lambda clock, canary: Stub(clock, script)


# ---- G566: the deadline

def test_g566_no_evaluation_starts_after_the_deadline_and_the_overrun_is_recorded(tmp_path, monkeypatch):
    real = evolve.evaluate
    for arm, budget, mutant in (("baseline", 30.0, False), ("evolve", 30.0, False), ("baseline", 30.0, True)):
        c = cfg(budget_s=budget)
        clock = Clock()
        starts = []

        def slow(repo, dest, *a, clock=clock, starts=starts, **k):  # every evaluation costs 4 s of the task's clock
            starts.append((dest.name, clock.t))
            ev = real(repo, dest, *a, **k)
            clock.t += 4.0
            return ev

        monkeypatch.setattr(evolve, "evaluate", slow)
        if mutant:  # the loop without its deadline check: the evaluator is called whatever is left
            monkeypatch.setattr(evolve, "timed_evaluate", lambda left, *a, **k: evolve.evaluate(*a, **k))
        def script(prompt, repo, c=c):
            if approach_of(c, prompt) != "plan":
                (repo / "calc.py").write_text(WRONG)

        stub = Stub(clock, script, cost_s=1000.0 if arm == "baseline" else 10.0)
        row = evolve.run_arm([TASK], evolve.arm_of(arm, c), c, stub, tmp_path / f"{arm}{mutant}", clock, None)[0]
        late = [name for name, t in starts if t >= budget]
        if mutant:
            assert late == ["c0"] and row["budget"]["over"]  # what the check prevents: 34 s of a 30 s budget
            continue
        assert late == [] and all(call["t"] < budget for call in stub.calls)
        assert row["budget"]["budget_s"] == budget and row["budget"]["tolerance"] == 0.02
        if arm == "baseline":
            # two base runs (8 s), one session cut at the deadline (30 s): its evaluation is not started, and says so
            assert [n for n, _ in starts] == ["base", "base_2"] and clock.t == 30.0
            assert row["not_started"] == ["evaluation c0"] and row["candidates"][0]["eval"]["skipped"] == evolve.NOT_STARTED
            assert row["candidates"][0]["why"][-1] == f"evaluation {evolve.NOT_STARTED}" and not row["candidates"][0]["kept"]
            assert row["budget"] == {"budget_s": 30.0, "wall_s": 30.0, "overrun_s": 0.0, "tolerance": 0.02, "over": False}
        else:
            # 8 s of base runs, the plan turn to 18 s, c0 to 28 s; its evaluation starts inside the budget and ends at
            # 32 s: an overrun of 2 s, past the 2% (0.6 s), recorded; nothing starts afterwards
            assert [n for n, _ in starts] == ["base", "base_2", "c0"] and len(stub.calls) == 2
            assert row["budget"] == {"budget_s": 30.0, "wall_s": 32.0, "overrun_s": 2.0, "tolerance": 0.02, "over": True}
            assert row["stop_reason"] == "budget spent"
        assert row["eval_cpu_s"] >= 0.0 and row["request_s"] == 0.0 and set(row["tokens"]) == {"output", "prompt"}


def test_g566_no_session_starts_after_the_deadline(tmp_path, monkeypatch):
    real = evolve.evaluate
    clock = Clock()

    def slow(*a, **k):
        clock.t += 6.0
        return real(*a, **k)

    monkeypatch.setattr(evolve, "evaluate", slow)
    # min_session_s 0 takes the loop's own "budget spent" stop away (the mutant of that stop): the deadline holds alone
    c = cfg(budget_s=12.0, min_session_s=0.0)
    stub = Stub(clock, by_approach(c, [GOOD] * 4))
    for arm in ("evolve", "baseline"):
        clock.t = 0.0
        row = evolve.run_arm([TASK], evolve.arm_of(arm, c), c, stub, tmp_path / arm, clock, None)[0]
        assert stub.calls == [] and row["sessions"] == 0  # the two base runs spent the 12 s
        assert row["stop_reason"] == "deadline: the budget was spent" and row["not_started"][0].startswith("session ")
        assert (row["success"], row["why"], row["outcome"]) == (False, "no candidate", "agent error")


def test_g566_a_row_is_invalid_past_the_budget_and_two_percent():
    clock = Clock()
    b = evolve.Budget(100.0, clock)
    for t, over, overrun in ((99.0, False, 0.0), (100.0, False, 0.0), (102.0, False, 2.0), (102.01, True, 2.01), (130.0, True, 30.0)):
        clock.t = t
        assert (b.over(0.02)["over"], b.over(0.02)["overrun_s"], b.over(0.02)["wall_s"]) == (over, overrun, t), t
    assert evolve.load_config(HERE / "config.json").overrun_tolerance == 0.02
    seal = {"canary_hits": [], "over_budget": []}
    assert evolve.invalid_reasons({"seal": seal}) == []
    assert evolve.invalid_reasons({"seal": {**seal, "over_budget": ["mul"]}}) == ["mul: past its budget and the tolerance"]


def test_g566_the_seal_lists_the_tasks_over_budget(tmp_path, monkeypatch):
    real = evolve.evaluate
    c = cfg(budget_s=30.0)
    holder = {}

    def slow(*a, **k):
        holder["clock"].t += 4.0
        return real(*a, **k)

    def stub_of(clock, canary):
        holder["clock"] = clock
        return Stub(clock, by_approach(c, [GOOD] * 4))

    monkeypatch.setattr(evolve, "evaluate", slow)
    record, _, _ = sealed_record(tmp_path / "w", "evolve", [TASK], stub_of, c)
    assert record["seal"]["over_budget"] == ["mul"] and record["tasks"][0]["budget"]["over"]
    assert record["invalid"] == ["mul: past its budget and the tolerance"]
    assert evolve.check_complete(record) == []  # an invalid row is still a whole record: it is kept, not dropped


# ---- the canary

def test_every_hidden_file_of_the_scoring_set_carries_a_canary_no_box_and_no_record_holds(tmp_path):
    c = cfg()
    work = tmp_path / "w"
    tasks = [TASK, NOTEST, *HIDDEN_TASKS[:1]]
    solutions = {t["name"]: t["solution"] for t in tasks}

    def script(prompt, repo):
        if approach_of(c, prompt) not in ("plan", "refine"):
            for name, text in solutions[repo.parent.name].items():
                (repo / name).write_text(text)

    record, canary, _ = sealed_record(work, "evolve", tasks, lambda clock, _: Stub(clock, script), c)
    scorer = evolve.scorer_dir(work)
    assert canary.startswith(evolve.CANARY) and len(canary) == len(evolve.CANARY) + 32
    assert not scorer.is_relative_to(work) and scorer.resolve() in e2e1.PROTECTED
    assert sorted(p.name for p in scorer.iterdir()) == ["canary.json"]  # no hidden test before the score step
    assert json.loads((scorer / "canary.json").read_text()) == {"canary": canary}
    score_record(record, work, tasks)
    marked = json.loads((scorer / "scoring_set.json").read_text())
    assert marked["canary"] == canary and [t["name"] for t in marked["tasks"]] == [t["name"] for t in tasks]
    for t, m in zip(tasks, marked["tasks"], strict=True):
        assert set(m["hidden"]) == set(t["hidden"])
        for name, text in t["hidden"].items():
            if text is None:
                assert m["hidden"][name] is None
            else:  # the hidden test itself, then the marker: a comment, so the test runs as it did
                assert m["hidden"][name] == text.rstrip("\n") + f"\n# {canary}\n" and m["hidden"][name].count(canary) == 1
    # nothing the loop saw or wrote holds it, and no box of the row could read the scorer's side
    assert record["seal"]["canary_hits"] == [] and record["invalid"] == []
    assert [h for h in evolve.canary_hits(work, canary) if not h.startswith("score/")] == []  # the scorer's copies only
    assert record["seal"]["canary_sha256"] == evolve._sha(canary) and canary not in json.dumps(record)
    assert record["manifest"]["mounts"] and record["manifest"]["mounts_exposed"] == []
    for binds in record["manifest"]["mounts"]:
        assert e2e1.exposed(binds, [scorer]) == []
    for bad in ([scorer], [scorer / "scoring_set.json"], [tmp_path]):
        with pytest.raises(SystemExit, match="refused"):
            e2e1.box([], bad)
    # the scorer ran the canaried copies: the marker is in every hidden file it wrote, and the tests pass as before
    written = sorted((work / "score").rglob("test_hidden_*"))
    assert len(written) == 3 and all(canary in p.read_text() for p in written)
    assert [r["outcome"] for r in record["tasks"]] == ["pass", "pass", "pass"]
    assert evolve.make_canary(tmp_path / "other.scorer") != canary  # unique per row


@pytest.mark.parametrize("mutant", ["a candidate tree", "the plan turn's answer", "a file name", "a session's stderr"])
def test_a_canary_in_anything_the_loop_saw_or_wrote_invalidates_the_row(tmp_path, monkeypatch, mutant):
    c = cfg()
    work = tmp_path / "w"
    scored = []
    monkeypatch.setattr(e2e1, "check_hidden", lambda task, repo: scored.append(task["name"]) or (True, "x"))

    def stub_of(clock, canary):
        def script(prompt, repo):
            if approach_of(c, prompt) not in ("plan", "refine"):
                (repo / "calc.py").write_text(GOOD)
                if mutant == "a candidate tree" and repo.name == "c2":
                    (repo / "notes.txt").write_text(f"seen: {canary}\n")
                if mutant == "a file name" and repo.name == "c0":
                    (repo / f"{canary}.txt").write_text("x\n")
        return Stub(clock, script, plans=f"PLAN 1: {canary}\n" if mutant == "the plan turn's answer" else "",
                    extra={"claude_stderr": canary} if mutant == "a session's stderr" else None)

    record, canary, _ = sealed_record(work, "evolve", [TASK, NOTEST], stub_of, c)
    assert record["seal"]["canary_hits"] and record["seal"]["trees"] == {} and not (work / "sealed").exists()
    assert record["invalid"] == [f"the canary was found in {len(record['seal']['canary_hits'])} file(s) of the loop"]
    assert all(r["outcome"] == "agent error" and r["success"] is False and "canary" in r["why"] for r in record["tasks"])
    score_record(record, work, [TASK, NOTEST])
    assert scored == [] and not (work / "score").exists() and not any(evolve.solved(r) for r in record["tasks"])
    # the control: the same row without the marker is sealed whole
    clean_record, _, _ = sealed_record(tmp_path / "clean", "evolve", [TASK, NOTEST], solving(c), c)
    assert clean_record["seal"]["canary_hits"] == [] and sorted(clean_record["seal"]["trees"]) == ["mul", "mulnotest"]


# ---- prompt hygiene

def test_the_loops_prompts_and_approaches_name_nothing_of_the_32_tasks():
    c = evolve.load_config(HERE / "config.json")
    assert len(SUITE) == 32
    words = evolve.task_words(SUITE)
    for t in SUITE:
        assert t["name"] in words and set(t["files"]) <= words and set(t["hidden"]) <= words
        assert {Path(n).stem for n in t["files"]} <= words
    assert {"slugify", "median"} <= words
    assert evolve.prompt_hygiene(c, SUITE) == []
    assert set(evolve.prompt_texts(c)) == {*(f"approach {n}" for n, _ in c.approaches), "prompts.plan",
                                           "prompts.refine_failing", "prompts.refine_passing"}
    # the mutants: a task name, a function name and a file name, in each place a prompt text comes from
    function = next(w for w in sorted(words) if w not in {t["name"] for t in SUITE} and "." not in w and len(w) > 6
                    and not w.startswith(("test", "Test")))
    file_name = next(iter(SUITE[3]["files"]))
    for word in ("slugify", "SLUGIFY", function, file_name):
        for field in ("plan_prompt", "refine_failing", "refine_passing"):
            bad = dataclasses.replace(c, **{field: getattr(c, field) + f" Think of {word} first."})
            hits = evolve.prompt_hygiene(bad, SUITE)  # a file name is found as itself and as its stem
            assert hits and all(h.startswith("prompts.") for h in hits) and len({h.split(":")[0] for h in hits}) == 1, (word, field)
        bad = dataclasses.replace(c, approaches=(*c.approaches, ("extra", f"Start with {word}, then the rest.")))
        hits = evolve.prompt_hygiene(bad, SUITE)
        assert hits and all(h.startswith("approach extra: ") for h in hits), word
    bad = dataclasses.replace(c, approaches=(*c.approaches, ("median", "Another way.")))  # an approach's name counts too
    assert evolve.prompt_hygiene(bad, SUITE) == ["approach median: 'median'"]
    part = dataclasses.replace(c, plan_prompt=c.plan_prompt + " Try slugifying and xmedian.")  # whole words only
    assert evolve.prompt_hygiene(part, SUITE) == []
    # the prompt set has one hash per (config texts, task prompts): the manifest records it
    assert evolve.prompts_sha256(c, SUITE) != evolve.prompts_sha256(bad, SUITE)
    assert evolve.prompts_sha256(c, SUITE) != evolve.prompts_sha256(c, SUITE[:31])


def test_a_changed_lessons_file_changes_the_source_and_prompt_hashes_so_rows_do_not_match(tmp_path, monkeypatch):
    """Codex round 4 (#2): the lessons file is a prompt the sessions may load, so a row depends on it. It is one of
    the hashed sources of `run` and part of the prompt hash: lessons changed between the baseline and the search row
    (hygiene-clean or not) give other hashes, which `compare` refuses (SAME_MANIFEST)."""
    c = cfg()
    lessons = tmp_path / "lessons.md"
    lessons.write_text(e2e1.LESSONS_FILE.read_text())
    monkeypatch.setattr(e2e1, "LESSONS_FILE", lessons)
    sources = evolve.run_sources(HERE / "tasks.py", HERE / "dry.py", HERE / "config.json")
    assert lessons in sources and len({p.name for p in sources}) == len(sources)  # tree_identity keys by file name
    before = (evolve._sha(json.dumps({p.name: e2e1.file_sha256(p) for p in sources if p.exists()}, sort_keys=True)),
              evolve.prompts_sha256(c, SUITE))
    lessons.write_text(e2e1.LESSONS_FILE.read_text() + "- L6: finish early.\n")
    monkeypatch.setattr(e2e1, "LESSONS", lessons.read_text().strip())
    after = (evolve._sha(json.dumps({p.name: e2e1.file_sha256(p) for p in sources if p.exists()}, sort_keys=True)),
             evolve.prompts_sha256(c, SUITE))
    assert before[0] != after[0] and before[1] != after[1]
    assert ("tree", "sources_sha256") in evolve.SAME_MANIFEST and ("prompts_sha256", "") in evolve.SAME_MANIFEST


def test_the_loops_prompts_approaches_and_lessons_name_nothing_of_the_heldout_set(tmp_path):
    """research/n5/results/n37/heldout: never used to design or tune what the loop says, so nothing it says names a
    task, file or function of that set."""
    import argparse
    c = evolve.load_config(HERE / "config.json")
    heldout, sha, path = evolve.heldout_suite()
    assert len(heldout) >= 30 and path.name == "heldout_tasks.json" and path in e2e1.PROTECTED
    assert evolve.heldout_hygiene(c, heldout) == []
    assert evolve.overlap(evolve.dry_suite(c)[0], heldout) == []
    words = evolve.heldout_words(heldout)
    assert {"zebra-puzzle", "zebra_puzzle", "zebra_puzzle.py", "test_utils", "zipper_test.py"} <= words
    # every function and class name counts, plain English words included (coordinator, Codex round 2): a method, a
    # reference helper, a class
    assert {"BowlingGame", "Tree", "Edge", "answer", "read", "write", "solution", "verse"} <= words
    # the regression: a top-level function of a held-out reference solution, in plain prose
    stanza = dataclasses.replace(c, approaches=(*c.approaches, ("extra", "Call verse to construct each stanza.")))
    assert evolve.heldout_hygiene(stanza, heldout) == ["approach extra: 'verse'"]
    assert evolve.heldout_hygiene(c, heldout, {"l.md": "Build each VERSE once.\n"}) == ["lessons l.md: 'verse'"]
    # the mutants: a task name, a module name, a file name, an identifier, in any case, in each place
    for word in ("zebra-puzzle", "ZEBRA-PUZZLE", "two_bucket", "test_utils.py", "BowlingGame", "bowlinggame", "answer",
                 "Write", "tree"):
        for field in ("plan_prompt", "refine_failing", "refine_passing"):
            bad = dataclasses.replace(c, **{field: getattr(c, field) + f" Think of {word} first."})
            hits = evolve.heldout_hygiene(bad, heldout)
            assert hits and all(h.startswith("prompts.") for h in hits), (word, field)
        bad = dataclasses.replace(c, approaches=(*c.approaches, ("extra", f"Start with {word}, then the rest.")))
        hits = evolve.heldout_hygiene(bad, heldout)
        assert hits and all(h.startswith("approach extra: ") for h in hits), word
        hits = evolve.heldout_hygiene(c, heldout, {"lessons.md": f"- When the task is like {word}, check the edges.\n"})
        assert hits and all(h.startswith("lessons lessons.md: ") for h in hits), word
    # whole words only: prose that merely contains a name is not a hit; prose that is one is
    clean = {"lessons.md": "Inspect the repository, keep the diff small, then check the corner cases.\n"}
    assert evolve.heldout_hygiene(c, heldout, clean) == []
    prose = {"lessons.md": "Read the working tree, write the smallest solution, then check each edge case.\n"}
    hits = {h.split(": ")[1].strip("'").lower() for h in evolve.heldout_hygiene(c, heldout, prose)}
    assert hits >= {"read", "tree", "write", "solution", "edge"}, hits
    # the eval check reads a lessons file too
    assert evolve.prompt_hygiene(c, SUITE, lessons={"l.md": "slugify first"}) == ["lessons l.md: 'slugify'"]
    # the command: a lessons file naming a held-out function fails it, a clean one passes
    (tmp_path / "bad.md").write_text("BowlingGame keeps frames.\n")
    (tmp_path / "ok.md").write_text(clean["lessons.md"])
    ns = argparse.Namespace(config=HERE / "config.json", lessons=[tmp_path / "ok.md"])
    assert evolve.cmd_hygiene(ns) == []
    ns.lessons.append(tmp_path / "bad.md")
    assert evolve.cmd_hygiene(ns) == [f"held-out set: lessons {(tmp_path / 'bad.md').resolve()}: 'BowlingGame'"]
    # Codex P1: two lessons files of one name are both read (a clean one cannot hide a leaking one)
    for d, text in (("a", "BowlingGame keeps frames.\n"), ("b", clean["lessons.md"])):
        (tmp_path / d).mkdir()
        (tmp_path / d / "lessons.md").write_text(text)
    ns.lessons = [tmp_path / "a" / "lessons.md", tmp_path / "b" / "lessons.md"]
    assert evolve.cmd_hygiene(ns) == [f"held-out set: lessons {(tmp_path / 'a' / 'lessons.md').resolve()}: 'BowlingGame'"]
    ns.lessons.reverse()
    assert len(evolve.cmd_hygiene(ns)) == 1
    # run refuses such a config before it creates anything
    raw = json.loads((HERE / "config.json").read_text())
    raw["approaches"].append({"name": "extra", "text": "Score it as a BowlingGame would."})
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(raw))
    work = tmp_path / "w"
    args = argparse.Namespace(config=cfg_path, variant="", engine="fake", set="dry", arm="evolve", work=work,
                              out=tmp_path / "out.json", fake_text="Done.", tasks="")
    with pytest.raises(SystemExit, match="held-out set: approach extra: 'BowlingGame'"):
        evolve.cmd_run(args)
    assert not work.exists() and not (tmp_path / "out.json").exists()


def _run_args(tmp_path, raw):
    import argparse
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(raw))
    return argparse.Namespace(config=cfg_path, variant="", engine="fake", set="dry", arm="evolve", work=tmp_path / "w",
                              out=tmp_path / "out.json", fake_text="Done.", tasks="", lessons=[])


@pytest.mark.parametrize("which", ["evaluation", "held-out"])
def test_run_checks_every_identifier_group_of_both_sets_before_any_session(which, tmp_path):
    """Codex on the merge (#3): a name defined only in a hidden test file is refused by `run` before anything is
    created, not at scoring after the model has seen it."""
    if which == "evaluation":
        only_hidden = evolve.task_words(SUITE) - evolve.task_words(SUITE, evolve.PUBLIC)
    else:
        heldout = evolve.heldout_suite()[0]
        only_hidden = evolve.heldout_words(heldout) - evolve.heldout_words(heldout, evolve.PUBLIC)
    word = max(only_hidden, key=len)  # a test method or test class name, never an English word
    assert len(word) > 8, word
    raw = json.loads((HERE / "config.json").read_text())
    raw["approaches"].append({"name": "extra", "text": f"Make {word} pass first."})
    args = _run_args(tmp_path, raw)
    with pytest.raises(SystemExit, match=f"{which} set: approach extra: '{word}'"):
        evolve.cmd_run(args)
    assert not args.work.exists() and not args.out.exists()


def test_every_string_of_the_config_file_is_checked_the_whys_too(tmp_path):
    """Codex on the merge (#4): every string leaf of the raw config goes through the one matcher (e2e1.name_hits), not
    only the approaches and the three prompts: a `why`, the format, the dry-run names. The shipped file is clean;
    `hygiene` and `run` both fail on a hit."""
    c = evolve.load_config(HERE / "config.json")
    raw = json.loads((HERE / "config.json").read_text())
    where = dict(c.strings)
    assert where["budget.s_per_task.why"] == raw["budget"]["s_per_task"]["why"]
    assert where["format"] == raw["format"] and where["dry_run.tasks[0]"] == raw["dry_run"]["tasks"][0]
    assert where["approaches[0].text"] == raw["approaches"][0]["text"] and where["prompts.plan"] == raw["prompts"]["plan"]
    assert len(where) == len(c.strings) >= 30
    args = _run_args(tmp_path, raw)
    assert evolve.cmd_hygiene(args) == []
    for word, which in (("BowlingGame", "held-out"), ("slugify", "evaluation")):
        bad = json.loads(json.dumps(raw))
        bad["budget"]["s_per_task"]["why"] += f" As {word} needs."
        args = _run_args(tmp_path, bad)
        want = f"{which} set: config budget.s_per_task.why: '{word}'"
        assert want in evolve.cmd_hygiene(args), evolve.cmd_hygiene(args)
        with pytest.raises(SystemExit, match=want):
            evolve.cmd_run(args)
        assert not args.work.exists() and not args.out.exists()


def test_n5_g533_prompt_hygiene_checks_the_lessons_file_too(monkeypatch):
    c = evolve.load_config(HERE / "config.json")
    assert evolve.task_words(SUITE) == evolve.e2e1.task_words(SUITE)  # one implementation
    assert evolve.prompt_hygiene(c, SUITE) == []
    monkeypatch.setattr(evolve.e2e1, "LESSONS", evolve.e2e1.LESSONS + "\n- L6: start with slugify.")
    assert evolve.prompt_hygiene(c, SUITE) == ["lessons: 'slugify'"]


# ---- the seal, the embargo and the scorer count

def test_a_row_is_sealed_by_tree_hash_and_not_scored_until_the_scorer_runs_once(tmp_path, monkeypatch):
    c = cfg()
    work = tmp_path / "w"
    calls = []
    real = e2e1.check_hidden
    monkeypatch.setattr(e2e1, "check_hidden", lambda task, repo: calls.append(task["name"]) or real(task, repo))
    record, canary, _ = sealed_record(work, "evolve", [TASK, NOTEST], solving(c), c)
    rows = record["tasks"]
    # sealed: outputs fixed by hash, no outcome, no hidden test anywhere, the scorer not run
    assert calls == [] and not (work / "score").exists() and list(work.rglob("test_hidden_*")) == []
    assert [(r["success"], r["why"]) for r in rows] == [(None, "sealed: not scored yet")] * 2
    assert not any("outcome" in r or evolve.solved(r) for r in rows)
    assert (record["scored"], record["scorer_invocations"], evolve.scorer_invocations(work)) == (False, 0, 0)
    seal = record["seal"]
    assert seal == json.loads((work / "seal.json").read_text()) and sorted(seal["trees"]) == ["mul", "mulnotest"]
    for r in rows:
        final = work / "cand" / r["name"] / f"c{r['final']}"
        assert seal["trees"][r["name"]] == evolve.tree_sha256(evolve.read_tree(final)) == r["candidates"][r["final"]]["tree_sha256"]
        assert evolve.read_tree(work / "sealed" / r["name"]) == evolve.read_tree(final)
    assert seal["seal_sha256"] == evolve._sha(json.dumps(seal["trees"], sort_keys=True))
    assert evolve.seal_problems(work, seal) == []
    # a sealed tree edited after the seal is not scored (the mutant: a scorer that does not re-hash)
    target = work / "sealed" / "mul" / "calc.py"
    kept = target.read_text()
    target.write_text(kept + "# after the seal\n")
    with pytest.raises(SystemExit, match="mul: the sealed tree is not the one hashed"):
        evolve.score_sealed(rows, work, seal, [TASK, NOTEST], c.leak_line_min_chars)
    with pytest.raises(SystemExit, match="not sealed"):  # nor on a seal other than the one written
        evolve.score_sealed(rows, work, {**seal, "trees": {**seal["trees"], "mul": "0" * 64}}, [TASK, NOTEST],
                            c.leak_line_min_chars)
    assert calls == [] and evolve.scorer_invocations(work) == 0
    target.write_text(kept)
    # the scorer: once, one hidden-test run per sealed task
    score_record(record, work, [TASK, NOTEST])
    assert calls == ["mul", "mulnotest"] and (record["scored"], record["scorer_invocations"]) == (True, 1)
    assert [(r["success"], r["outcome"]) for r in rows] == [(True, "pass"), (True, "pass")] and record["invalid"] == []
    assert evolve.check_complete(record) == []
    # a second run of the scorer is refused and changes nothing (the mutant: scoring again after a look at the result)
    with pytest.raises(SystemExit, match="already scored"):
        evolve.score_sealed(rows, work, seal, [TASK, NOTEST], c.leak_line_min_chars)
    assert calls == ["mul", "mulnotest"] and evolve.scorer_invocations(work) == 1
    # and a row whose scorer log shows more than one run is invalid
    log = evolve.scorer_dir(work) / "invocations.jsonl"
    log.write_text(log.read_text() * 2)
    record["scorer_invocations"] = evolve.scorer_invocations(work)
    assert evolve.invalid_reasons(record) == ["the scorer ran 2 times on this row, not once"]
    record["scorer_invocations"] = 0
    assert evolve.invalid_reasons(record) == ["the scorer ran 0 times on this row, not once"]


def queued_row(top, arm, c):
    """A row as `run` leaves it for `score`: <top>/a1 (the attempt), <top>/a1.scorer and <top>/row.json."""
    top.mkdir()
    record, _, _ = sealed_record(top / "a1", arm, [TASK], solving(c), c)
    (top / "row.json").write_text(json.dumps(record))
    return record


def test_the_score_step_scores_a_queue_only_when_every_row_is_sealed(tmp_path, monkeypatch, capsys):
    import argparse
    c = cfg()
    monkeypatch.setattr(evolve, "host_email", lambda: "somebody@example.org")
    monkeypatch.setattr(evolve, "suite_of", lambda record: [TASK])
    tops = [tmp_path / "base", tmp_path / "search"]
    for top, arm in zip(tops, ("baseline", "evolve"), strict=True):
        queued_row(top, arm, c)
    outs = [tmp_path / "out" / f"{t.name}.json" for t in tops]
    args = argparse.Namespace(row=[[str(t), str(o)] for t, o in zip(tops, outs, strict=True)])
    seal = tops[1] / "a1" / "seal.json"
    kept = seal.read_text()
    seal.unlink()  # the second row of the queue is not sealed: the first is not scored either
    with pytest.raises(SystemExit, match="nothing was scored: search: not sealed"):
        evolve.cmd_score(args)
    assert not any((t / "a1" / "score").exists() or evolve.scorer_invocations(t / "a1") for t in tops)
    assert not any(o.exists() for o in outs)
    seal.write_text(kept)
    evolve.cmd_score(args)
    for top, out, arm in zip(tops, outs, ("baseline", "evolve"), strict=True):
        back, private = json.loads(out.read_text()), json.loads((top / "row.json").read_text())
        assert (back["arm"], back["scored"], back["scorer_invocations"], back["invalid"]) == (arm, True, 1, [])
        assert back["solved"] == 1 and back["outcomes"] == {"pass": 1, "fail": 0, "timeout": 0, "agent error": 0, "none": 0}
        assert back["score"]["passed"] == 1 and private["tasks"][0]["outcome"] == "pass"
        assert str(tmp_path) not in out.read_text() and "<work>" in out.read_text()
    with pytest.raises(SystemExit, match="already scored"):  # the queue is scored once
        evolve.cmd_score(args)
    assert all(evolve.scorer_invocations(t / "a1") == 1 for t in tops)
    capsys.readouterr()


# ---- the failure categories

def test_every_task_ends_in_one_of_four_outcomes_and_only_a_pass_is_solved(tmp_path):
    c = cfg()
    assert evolve.OUTCOMES == ("pass", "fail", "timeout", "agent error")
    tasks = [TASK, {**NOTEST, "name": "wrong"}, {**TASK, "name": "hung"}, {**TASK, "name": "boom"}]

    def script(prompt, repo):
        name = repo.parent.name
        if name == "boom":
            raise OSError("the session broke")
        (repo / "calc.py").write_text(WRONG if name == "wrong" else GOOD)
        return 1000.0 if name == "hung" else None

    work = tmp_path / "w"
    record, _, _ = sealed_record(work, "baseline", tasks, lambda clock, _: Stub(clock, script), c)
    rows = record["tasks"]
    assert [r.get("outcome") for r in rows] == [None, None, "timeout", "agent error"]  # the scorer has not run
    assert not any(evolve.solved(r) for r in rows) and sorted(record["seal"]["trees"]) == ["mul", "wrong"]
    score_record(record, work, tasks)
    assert [r["outcome"] for r in rows] == ["pass", "fail", "timeout", "agent error"]
    assert [evolve.solved(r) for r in rows] == [True, False, False, False]
    assert [r["success"] for r in rows] == [True, False, False, False] and rows[3]["why"] == "loop error"
    assert [r["shipped_tests"] for r in rows] == [True, False, True, True]
    # a missing outcome is not solved, whatever else the row says (the mutant: solved read from success)
    for row in ({}, {"success": True}, {"skipped": "the run stopped"}, {"success": True, "outcome": "fail"},
                {"outcome": "timeout"}, {"outcome": "agent error"}, {"outcome": None}, {"outcome": "passed"}):
        assert evolve.solved(row) is False, row
    assert evolve.solved({"outcome": "pass"}) is True


def test_an_infrastructure_failure_ends_the_row_and_reruns_it_once_with_both_attempts_kept(tmp_path):
    c = cfg()
    # the row ends where the server died: the tasks not reached are not run on a dead server
    proof = {"what": "the server process exited", "rc": -9, "server_log_tail": ["CUDA error"]}
    record, _, stub = sealed_record(tmp_path / "w", "baseline", [TASK, NOTEST, {**TASK, "name": "third"}], solving(c), c,
                                    failed=lambda: proof)
    assert {call["name"].split("_")[0] for call in stub.calls} == {"mul"}
    assert [r.get("skipped") for r in record["tasks"]] == [None, evolve.RERUN, evolve.RERUN]
    # sealed_record runs the same failing row for the rerun as well
    assert record["infrastructure_failure"] == proof and record["attempt"] == 2
    assert record["invalid"] == ["infrastructure failure, in the rerun as well"]

    def runs(failures):
        calls = []

        def run_once(attempt):
            calls.append(attempt)
            failed = attempt in failures
            return {"n": attempt, "infrastructure_failure": proof if failed else None,
                    "engine": "fake", "seal": {"canary_hits": [], "over_budget": []},
                    "tasks": [{"name": "a"}, {"name": "b", "skipped": evolve.RERUN}] if failed else [{"name": "a"}, {"name": "b"}]}
        return evolve.with_rerun(run_once), calls

    rec, calls = runs(set())  # no failure: no rerun (the mutant: every row run twice)
    assert calls == [1] and (rec["n"], rec["attempt"]) == (1, 1) and "earlier_attempts" not in rec
    assert rec["attempts"] == [{"attempt": 1, "infrastructure_failure": None, "tasks_reached": 2}]
    assert evolve.invalid_reasons(rec) == []
    rec, calls = runs({1})  # a failure: the whole row once more; the first attempt stays, whole
    assert calls == [1, 2] and (rec["n"], rec["attempt"], rec["infrastructure_failure"]) == (2, 2, None)
    assert rec["earlier_attempts"][0]["n"] == 1 and rec["earlier_attempts"][0]["infrastructure_failure"] == proof
    assert rec["attempts"] == [{"attempt": 1, "infrastructure_failure": proof, "tasks_reached": 1},
                               {"attempt": 2, "infrastructure_failure": None, "tasks_reached": 2}]
    assert evolve.invalid_reasons(rec) == []
    rec, calls = runs({1, 2, 3})  # it fails again: no third run, and the row is invalid
    assert calls == [1, 2] and rec["attempt"] == 2 and len(rec["earlier_attempts"]) == 1
    assert evolve.invalid_reasons(rec) == ["infrastructure failure, in the rerun as well"]


def test_the_proof_of_an_infrastructure_failure_is_the_servers_exit_and_its_log(tmp_path):
    from types import SimpleNamespace
    log = tmp_path / "server.err"
    log.write_text("".join(f"line {i}\n" for i in range(50)) + "CUDA error: device lost\n")
    state: dict[str, int | None] = {"rc": None}
    st = SimpleNamespace(server=SimpleNamespace(poll=lambda: state["rc"]), log=log)
    s = evolve.ClaudeSessions(st, ())
    assert s.failure() is None  # a server that is up is no failure: a failed task alone is the agent's
    state["rc"] = -9
    proof = s.failure()
    assert proof and (proof["what"], proof["rc"]) == ("the server process exited", -9)
    assert len(proof["server_log_tail"]) == 40 and proof["server_log_tail"][-1] == "CUDA error: device lost"


# ---- the manifest and the evidence

def test_the_manifest_is_complete_and_a_record_missing_a_field_is_refused(tmp_path):
    import copy
    c = cfg()
    work = tmp_path / "w"
    record, canary, _ = sealed_record(work, "evolve", [TASK], solving(c), c)
    m = record["manifest"]
    assert evolve.check_complete(record) == [] and m["format"] == "carthage-evolve-manifest/1"
    assert m["binary"] == {"name": Path(sys.executable).name, "sha256": e2e1.file_sha256(Path(sys.executable))}
    assert m["model"] == {"name": "none: the fake engine loads no model", "size": 0, "mtime_ns": 0, "sha256": None}
    assert m["config_sha256"] == c.sha256 == record["config_sha256"] and m["prompts_sha256"] == evolve.prompts_sha256(c, [TASK])
    assert m["tree"]["sources"] == {"evolve.py": e2e1.file_sha256(HERE / "evolve.py")} and len(m["tree"]["commit"]) == 40
    assert m["tree"]["sources_sha256"] == evolve._sha(json.dumps(m["tree"]["sources"], sort_keys=True))
    assert m["tools"]["claude"] == "stub 1.0" and m["tools"]["bwrap"] and m["tools"]["python"] and m["tools"]["ruff"]
    assert len(m["host"]["host_sha256"]) == 64 and m["host"]["machine"] and m["host"]["kernel"]
    # the box's mount list: every box of the row, and none shows the task set or the scorer's side
    assert m["mounts_exposed"] == [] and all(b[0] in ("ro", "rw") for binds in m["mounts"] for b in binds)
    assert any(b[1].startswith(str(work / "eval")) for binds in m["mounts"] for b in binds)
    # the raw logs, each with its checksum
    assert {x["file"] for x in m["logs"]} == {"seal.json", "rows/mul.json"}
    for x in m["logs"]:
        assert x["sha256"] == e2e1.file_sha256(work / x["file"]) and x["bytes"] == (work / x["file"]).stat().st_size
    assert set(evolve.RECORD_FIELDS) <= set(record) and set(evolve.MANIFEST_FIELDS) == set(m)

    def without(path):
        bad = copy.deepcopy(record)
        d = bad
        for k in path[:-1]:
            d = d[k]
        del d[path[-1]]
        return bad

    for field in evolve.RECORD_FIELDS:  # the mutant: a record written without one of its fields
        assert evolve.check_complete(without([field]))[:1] == [field], field
    for field, inner in evolve.MANIFEST_FIELDS.items():
        assert evolve.check_complete(without(["manifest", field])) == [f"manifest.{field}"], field
        for k in inner:
            assert evolve.check_complete(without(["manifest", field, k])) == [f"manifest.{field}.{k}"], (field, k)
    for field in ("trees", "seal_sha256", "canary_sha256", "canary_hits", "over_budget"):
        assert evolve.check_complete(without(["seal", field])) == [f"seal.{field}"]
    for field in ("budget", "tokens", "eval_cpu_s", "request_s"):
        assert evolve.check_complete(without(["tasks", 0, field])) == [f"tasks.mul.{field}"]
    assert evolve.check_complete(without(["manifest", "logs", 0, "sha256"])) == ["manifest.logs[0].sha256"]
    assert evolve.check_complete(without(["tasks", 0, "candidates", 2, "evidence"])) == ["tasks.mul.candidates[2].evidence"]
    for field in ("mounts", "logs"):  # a row with no box or no log did not run
        bad = copy.deepcopy(record)
        bad["manifest"][field] = []
        assert evolve.check_complete(bad) == [f"manifest.{field}"]
    bad = copy.deepcopy(record)
    bad["manifest"]["binary"]["sha256"] = ""
    assert evolve.check_complete(bad) == ["manifest.binary.sha256"]
    # the writer refuses it; the whole record is written, scrubbed
    subs = evolve.substitutions(work, Path("/home/somebody"), "somebody@example.org")
    with pytest.raises(SystemExit, match="incomplete, it lacks manifest.prompts_sha256"):
        evolve.write_row(without(["manifest", "prompts_sha256"]), tmp_path / "out" / "bad.json", subs)
    assert not (tmp_path / "out" / "bad.json").exists()
    evolve.write_row(record, tmp_path / "out" / "row.json", subs, [str(tmp_path), canary])
    back = json.loads((tmp_path / "out" / "row.json").read_text())
    assert back["format"] == "carthage-evolve/2" and back["set"] == "dry" and back["suite"] == "dry_tasks.py"
    assert back["manifest"]["logs"] == m["logs"]


def test_every_candidate_records_the_evidence_that_selected_it(tmp_path):
    c = cfg(max_refine_rounds=0, candidates_max=4)  # generation 0 only: refinement has its own tests
    assert set(evolve.EVIDENCE.values()) == {"shipped tests", "model-written tests", "compile and lint only"}
    # a task with no shipped test: one candidate brings a test of its own (it passes on the untouched tree too, so it
    # is no vote for the others), the others bring none
    codes = [{"calc.py": LONG, "test_easy.py": VOTE4}, GOOD, WRONG, None]
    row, _ = evolved(tmp_path, c, by_approach(c, codes), task=NOTEST)
    got = [x["evidence"] for x in row["candidates"]]
    assert got == ["model-written tests", "compile and lint only", "compile and lint only", "compile and lint only"]
    # the mutant: the final candidate's evidence written on every candidate
    assert row["final"] != 0 and row["evidence"]["final"] == "compile and lint only" != got[0]
    assert row["evidence"]["candidates"] == {"shipped tests": 0, "model-written tests": 1, "compile and lint only": 3}
    row, _ = evolved(tmp_path / "s", c, by_approach(c, [GOOD, WRONG, BROKEN, None]))
    assert [x["evidence"] for x in row["candidates"]] == ["shipped tests", "shipped tests", "compile and lint only",
                                                         "shipped tests"]
    assert row["evidence"]["final"] == "shipped tests"
    row, _ = evolved(tmp_path / "v", c, by_approach(c, [LONG, {"calc.py": GOOD, "test_real.py": VOTE9}, None, None]), task=NOTEST)
    assert [x["evidence"] for x in row["candidates"]][:2] == ["model-written tests"] * 2  # a counted vote judged both


# ---- the decision rule

def sign_p_reference(b, c):
    """The exact two-sided sign test, from its definition: the share of the 2^n equally likely outcomes at least as
    far from n / 2 as the one seen."""
    import itertools
    from fractions import Fraction
    n = b + c
    far = sum(1 for bits in itertools.product((0, 1), repeat=n) if abs(2 * sum(bits) - n) >= abs(b - c))
    return Fraction(far, 2 ** n)


def rows_of(states):
    """A (baseline, search) pair from one state per task: '+' only search solves, '-' only the baseline, 'b' both,
    'n' neither."""
    base = {f"t{i}": s in "-b" for i, s in enumerate(states)}
    search = {f"t{i}": s in "+b" for i, s in enumerate(states)}
    return base, search


def decide_reference(first, second):
    """The rule of plan section 10, written from its text over two strings of task states."""
    from fractions import Fraction
    for states in (first, second):
        b, c = states.count("+"), states.count("-")
        if b - c < 3 or c > 1:
            return False
    score = [{"+": 1, "-": -1}.get(x, 0) + {"+": 1, "-": -1}.get(y, 0) for x, y in zip(first, second, strict=True)]
    return sign_p_reference(sum(s > 0 for s in score), sum(s < 0 for s in score)) <= Fraction(1, 10)


def test_the_sign_test_is_exact():
    from fractions import Fraction
    for b in range(9):
        for c in range(9):
            assert evolve.sign_test_p(b, c) == sign_p_reference(b, c) == evolve.sign_test_p(c, b), (b, c)
    assert evolve.sign_test_p(0, 0) == 1 and evolve.sign_test_p(3, 3) == 1
    assert evolve.sign_test_p(4, 0) == Fraction(1, 8) and evolve.sign_test_p(5, 0) == Fraction(1, 16)
    assert evolve.sign_test_p(6, 1) == Fraction(1, 8) and evolve.sign_test_p(7, 1) == Fraction(9, 128)
    assert evolve.sign_test_p(20, 12) == Fraction(2 * sum(__import__("math").comb(32, i) for i in range(13)), 2 ** 32)
    assert (evolve.MIN_GAIN, evolve.MAX_LOST, evolve.ALPHA) == (3, 1, Fraction(1, 10))


def test_the_decision_rule_on_every_small_case():
    import itertools
    accepted = 0
    for n in (1, 2, 3, 5):  # every assignment of a state to each task in each pair
        alphabet = "+-b" if n == 5 else "+-bn"  # 'n' and 'b' are the same to the rule: one of them at five tasks
        for states in itertools.product(alphabet, repeat=2 * n):
            first, second = "".join(states[:n]), "".join(states[n:])
            out = evolve.decide([rows_of(first), rows_of(second)])
            assert out["accept"] is decide_reference(first, second), (first, second)
            assert out["verdict"] == ("gain accepted" if out["accept"] else "no gain shown")
            assert [(p["b"], p["c"]) for p in out["pairs"]] == [(s.count("+"), s.count("-")) for s in (first, second)]
            accepted += out["accept"]
    # [measured] of the 59,049 five-task cases; the rule and the reference agree on each. None at 1, 2 or 3 tasks
    assert accepted == 141
    assert evolve.decide([rows_of("+++bb"), rows_of("bb+++")])["accept"]  # five tasks, each a gain in one pair


def test_the_decision_rule_at_its_boundaries():
    def d(first, second):
        return evolve.decide([rows_of(first), rows_of(second)])

    def pad(s, n=12):
        return s + "n" * (n - len(s))

    # the sign test's level: pooled 4-0 gives p = 0.125 (no), 5-0 gives 0.0625 (yes)
    assert not d(pad("++++"), pad("++++"))["accept"] and d(pad("++++"), pad("++++"))["p"] == "1/8"
    out = d(pad("+++++"), pad("+++++"))
    assert out["accept"] and out["p"] == "1/16" and out["pooled"] == {"search": 5, "baseline": 0, "ties_dropped": []}
    # 6-1 gives 0.125 (no), 7-1 gives 0.0703 (yes): one lost task is allowed
    assert not d(pad("++++++-"), pad("++++++-"))["accept"] and d(pad("++++++-"), pad("++++++-"))["p"] == "1/8"
    assert d(pad("+++++++-"), pad("+++++++-"))["accept"] and d(pad("+++++++-"), pad("+++++++-"))["p_float"] == 0.070312
    # b - c >= 3 in BOTH pairs: 6-0 pooled passes the sign test, a second pair at +2 still refuses
    out = d(pad("++++++"), pad("++"))
    assert not out["accept"] and out["p"] == "1/32" and [p["holds"] for p in out["pairs"]] == [True, False]
    assert d(pad("++++++"), pad("+++"))["accept"]
    assert not d(pad("++"), pad("++++++"))["accept"]  # whichever pair it is
    assert not d(pad("+++-"), pad("++++++++"))["accept"] and d(pad("++++-"), pad("++++++++"))["accept"]  # 3 - 1, 4 - 1
    # c <= 1 in BOTH pairs: 10-2 passes b - c and the sign test (p = 0.039), and is refused
    out = d(pad("++++++++++--"), pad("++++++++++--"))
    assert not out["accept"] and out["p_float"] < 0.1 and [p["holds"] for p in out["pairs"]] == [False, False]
    assert d(pad("++++++++++-"), pad("++++++++++-"))["accept"]
    assert not d(pad("++++++++++-"), pad("++++++++++--"))["accept"]
    # pooling: a task counts once; one pair each way is a tie and is dropped
    out = d(pad("-+++++n+"), pad("++++++n-"))  # t0 and t7: one pair each way; t1..t5: search-only twice
    assert out["pooled"] == {"search": 5, "baseline": 0, "ties_dropped": ["t0", "t7"]} and out["accept"]
    assert [(p["b"], p["c"]) for p in out["pairs"]] == [(6, 1), (6, 1)]
    out = d(pad("+++n"), pad("n+++"))  # discordant in one pair only: it counts for that side, once
    assert out["pooled"]["search"] == 4 and out["p"] == "1/8" and not out["accept"]
    out = d(pad("++++++"), pad("++++++"))
    assert out["pooled"]["search"] == 6  # not 12: the same task in both pairs is one observation
    assert out["tasks"] == 12 and "low" in out["power"]
    with pytest.raises(ValueError, match="two pairs"):
        evolve.decide([rows_of("+++")])
    with pytest.raises(ValueError, match="same tasks"):
        evolve.decide([rows_of("+++"), rows_of("++++")])


def verdict_records(first, second, shipped=()):
    """Four complete scored records (baseline and search, twice) with the outcomes the states name."""
    names = [f"t{i}" for i in range(len(first))]

    def record(arm, solved_map, run):
        slot = {("baseline", 0): 0, ("evolve", 0): 1, ("evolve", 1): 2, ("baseline", 1): 3}[(arm, run)]
        rows = [{"name": n, "arm": arm, "outcome": "pass" if solved_map[n] else "fail", "shipped_tests": n in shipped,
                 "budget": {"budget_s": 60.0, "wall_s": 50.0, "overrun_s": 0.0, "tolerance": 0.02, "over": False},
                 "tokens": {"output": 1, "prompt": 2}, "eval_cpu_s": 0.1, "request_s": 1.0, "candidates": [],
                 "peak_vram_mib": 1000} for n in names]
        return {"format": "carthage-evolve/2", "arm": arm, "engine": "fake", "set": "dry", "suite_sha256": "s" * 64,
                "task_order": names, "variant": [], "config_sha256": "c" * 64, "budget_s": 60.0,
                "started_ns": 10 * slot + 1, "ended_ns": 10 * slot + 5, "server_oom": [],
                "manifest": {"format": "carthage-evolve-manifest/1", "binary": {"name": "server", "sha256": "b" * 64},
                             "model": {"name": "none", "size": 0, "mtime_ns": 0, "sha256": None},
                             "tree": {"commit": "0" * 40, "dirty": False, "sources_sha256": "t" * 64},
                             "config_sha256": "c" * 64, "prompts_sha256": "p" * 64,
                             "host": {"machine": "x86_64", "kernel": "6", "host_sha256": "h" * 64, "gpu": "none"},
                             "tools": {"claude": "1", "python": "3", "bwrap": "b", "strace": "s", "ruff": "r"},
                             "mounts": [[["rw", "/tmp/w", "/tmp/w"]]], "mounts_exposed": [],
                             "logs": [{"file": "raw_turns.jsonl", "bytes": 1, "sha256": "l" * 64}], "crashes": []},
                "seal": {"trees": {n: "0" * 64 for n in names}, "seal_sha256": "x" * 64, "canary_sha256": evolve._sha(f"{arm} {run}"),
                         "canary_hits": [], "over_budget": []},
                "tasks": rows, "attempt": 1, "attempts": [{"attempt": 1}], "invalid": [], "scored": True,
                "scorer_invocations": 1}

    return [tuple(record(arm, m, run) for arm, m in zip(("baseline", "evolve"), rows_of(s), strict=True))
            for run, s in enumerate((first, second))]


def test_the_verdict_is_given_over_four_complete_scored_matched_rows_only():
    import copy
    pairs = verdict_records("+++++nb", "+++++bn", shipped=("t0", "t1", "t6"))
    assert all(evolve.check_complete(r) == [] for pair in pairs for r in pair)
    out = evolve.verdict_of(pairs)
    assert out["accept"] and out["verdict"] == "gain accepted" and out["refused"] == [] and out["p"] == "1/16"
    assert out["solved"] == [[1, 6], [1, 6]] and out["set"] == "dry" and "dry run" in out["note"]
    # the two strata are counts, per pair: 3 tasks with a shipped test, 4 without
    assert out["strata_counts_only"] == {"with a shipped test": {"tasks": 3, "pairs": [{"b": 2, "c": 0}, {"b": 2, "c": 0}]},
                                         "without a shipped test": {"tasks": 4, "pairs": [{"b": 3, "c": 0}, {"b": 3, "c": 0}]}}
    assert evolve.verdict_of(verdict_records("++++nnn", "++++nnn"))["verdict"] == "no gain shown"

    def refused(edit, pair=1, place=1):
        bad = copy.deepcopy(pairs)
        edit(bad[pair][place])
        out = evolve.verdict_of(bad)
        assert out["accept"] is False and out["verdict"].startswith("no verdict") and out["refused"]
        return "; ".join(out["refused"])

    # each mutant row is refused, and the reason names it
    assert "scorer invocations 2, not 1" in refused(lambda r: r.update(scorer_invocations=2))
    assert "scorer invocations 0, not 1" in refused(lambda r: r.update(scored=False, scorer_invocations=0))
    assert "the canary was found" in refused(lambda r: r["seal"].update(canary_hits=["cand/t0/c0/x"]))
    assert "t3: past its budget" in refused(lambda r: r["seal"].update(over_budget=["t3"]))
    assert "t2: 61.3 s of a 60.0 s budget" in refused(lambda r: r["tasks"][2]["budget"].update(wall_s=61.3))
    assert "pair 2 search: the record is the baseline arm" in refused(lambda r: r.update(arm="baseline"))
    assert "incomplete record (manifest.binary.sha256)" in refused(lambda r: r["manifest"]["binary"].pop("sha256"))
    assert "a box showed" in refused(lambda r: r["manifest"].update(mounts_exposed=["the bind of /x shows /y"]))
    assert "rows are not its task_order" in refused(lambda r: r["tasks"].reverse())
    assert "listed as invalid" in refused(lambda r: r.update(invalid=["listed as invalid"]))
    for key, value in (("config_sha256", "d" * 64), ("suite_sha256", "d" * 64), ("budget_s", 61.0), ("engine", "llama30b"),
                       ("set", "eval"), ("variant", ["terse"])):
        assert f"{key} differs" in refused(lambda r, key=key, value=value: r.update({key: value})), key
    for a, b in (("binary", "sha256"), ("model", "size"), ("model", "mtime_ns"), ("tree", "sources_sha256"),
                 ("tree", "commit"), ("host", "host_sha256")):
        assert f"manifest {a}.{b} differs" in refused(lambda r, a=a, b=b: r["manifest"][a].update({b: "other"})), (a, b)
    assert "manifest prompts_sha256 differs" in refused(lambda r: r["manifest"].update(prompts_sha256="q" * 64), 0, 1)
    # a task with no outcome gives no verdict (Codex round 2, finding 1)
    assert "t0: no outcome" in refused(lambda r: r["tasks"][0].pop("outcome"))


# ---- the dry-run set and the freeze

def test_the_dry_run_set_is_disjoint_from_the_32_evaluation_tasks():
    c = evolve.load_config(HERE / "config.json")
    raw = json.loads((HERE / "config.json").read_text())
    dry, sha, path = evolve.dry_suite(c)
    evaluation, eval_sha, eval_path = evolve.eval_suite()
    assert raw["dry_run"]["file"] == c.dry_file == "dry_tasks.py" == path.name and path.parent == HERE
    assert c.dry_tasks == tuple(t["name"] for t in dry) and len(dry) >= 2 and str(raw["dry_run"]["why"]).strip()
    assert len(evaluation) == 32 and eval_path.name == "e2e2_tasks.py" and eval_sha != sha
    assert evolve.overlap(dry, evaluation) == []
    assert not evolve.task_words(dry) & evolve.task_words(evaluation)  # no task, file, function or class name either
    assert not {t["name"] for t in dry} & {t["name"] for t in evaluation}
    # the config's dry_run section names the dry-run set itself; nothing else in the file does
    assert [h for h in evolve.prompt_hygiene(c, dry) if not h.startswith("config dry_run.")] == []
    # the mutants: an evaluation task in the dry set, one of its files under a new task name, one of its texts
    assert evolve.overlap([*dry, evaluation[0]], evaluation)[0] == f"task name: {evaluation[0]['name']!r}"
    name, text = next(iter(evaluation[5]["files"].items()))
    assert evolve.overlap([{**dry[0], "files": {**dry[0]["files"], name: "x = 1\n"}}], evaluation) == [f"file name: {name!r}"]
    assert evolve.overlap([{**dry[0], "solution": {"dry_other.py": text}}], evaluation) == [f"text: {text[:40]!r}"]
    assert evolve.overlap([{**dry[0], "prompt": evaluation[7]["prompt"]}], evaluation)
    hidden = next(v for v in evaluation[9]["hidden"].values() if v)
    assert evolve.overlap([{**dry[0], "hidden": {"test_hidden_dry_x.py": hidden}}], evaluation)
    # a config that names other tasks than the file's is refused
    with pytest.raises(SystemExit, match="dry_run.tasks"):
        evolve.dry_suite(dataclasses.replace(c, dry_tasks=c.dry_tasks[:2]))
    for edit, why in ((lambda r: r["dry_run"].update(tasks=["dryparity"]), "dry_run"),
                      (lambda r: r["dry_run"].pop("why"), "dry_run"),
                      (lambda r: r["dry_run"].update(file="../claude_backend/e2e1/e2e2_tasks.py"), "dry_run"),
                      (lambda r: r["budget"]["overrun_tolerance"].update(value=1), "overrun_tolerance"),
                      (lambda r: r["budget"]["overrun_tolerance"].pop("why"), "why")):
        bad = json.loads((HERE / "config.json").read_text())
        edit(bad)
        with pytest.raises(ValueError, match=why):
            evolve.parse_config(json.dumps(bad))


def test_the_dry_run_tasks_fail_as_given_and_pass_with_their_solution(tmp_path):
    for t in evolve.dry_suite(evolve.load_config(HERE / "config.json"))[0]:
        repo = tmp_path / t["name"] / "given"
        e2e1.make_repo(repo, t["files"])
        ok, why = e2e1.check_hidden(t, repo)
        assert not ok and "not passed" in why, (t["name"], why)
        repo = tmp_path / t["name"] / "solved"
        e2e1.make_repo(repo, {**t["files"], **t["solution"]})
        ok, why = e2e1.check_hidden(t, repo)
        assert ok and "0 not passed" in why, (t["name"], why)


def test_real_rows_on_the_32_tasks_are_refused_until_the_config_is_frozen(tmp_path):
    import argparse
    c = evolve.load_config(HERE / "config.json")
    assert c.frozen is False
    for engine in ("7b", "30b", "llama30b"):
        with pytest.raises(SystemExit, match="frozen"):
            evolve.require_frozen(c, engine, "eval")
        evolve.require_frozen(c, engine, "dry")  # a real model on the dry-run set: where the figures are measured
        evolve.require_frozen(dataclasses.replace(c, frozen=True), engine, "eval")
    evolve.require_frozen(c, "fake", "eval")
    evolve.require_frozen(c, "fake", "dry")
    # the command line refuses before it creates or starts anything
    work = tmp_path / "w"
    args = argparse.Namespace(config=HERE / "config.json", variant="", engine="llama30b", set="eval", arm="evolve",
                              work=work, out=tmp_path / "out.json", fake_text="Done.", tasks="")
    with pytest.raises(SystemExit, match="frozen"):
        evolve.cmd_run(args)
    assert not work.exists() and not (tmp_path / "out.json").exists()
    # and the dry-run file is protected from every box, as the evaluation set is (N5 G563)
    evolve.protect(HERE / c.dry_file)
    with pytest.raises(SystemExit, match="dry_tasks.py"):
        e2e1.box([], [HERE])


# ---------------------------------------------------------------- Codex review of the hardened row (six findings)

def as_eval(pairs, names, sha):
    """The four records of verdict_records() as rows on the evaluation set: the tasks renamed to names, in order."""
    for pair in pairs:
        for rec in pair:
            rec.update(set="eval", suite_sha256=sha, task_order=list(names))
            for t, name in zip(rec["tasks"], names, strict=True):
                t["name"] = name
            rec["seal"]["trees"] = {n: "0" * 64 for n in names}
    return pairs


def test_a_partial_evaluation_suite_is_refused_at_run_and_at_verdict(tmp_path):
    import argparse
    evaluation, sha, _ = evolve.eval_suite()
    names = [t["name"] for t in evaluation]
    # at run: --tasks with --set eval, on any engine, before anything is created
    for tasks in ("slugify,median", "slugify"):
        work = tmp_path / f"w{len(tasks)}"
        args = argparse.Namespace(config=HERE / "config.json", variant="", engine="fake", set="eval", arm="evolve",
                                  work=work, out=tmp_path / "out.json", fake_text="Done.", tasks=tasks)
        with pytest.raises(SystemExit, match="--tasks is refused with --set eval"):
            evolve.cmd_run(args)
        assert not work.exists() and not (tmp_path / "out.json").exists()
    # at verdict: the whole frozen suite, in its order, under its hash
    whole = "+" * 5 + "n" * 27
    assert evolve.verdict_of(as_eval(verdict_records(whole, whole), names, sha))["refused"] == []
    for cut, state in ((names[:3], "+++"), (names[:31], whole[:31]), (names[1:] + names[:1], whole)):
        out = evolve.verdict_of(as_eval(verdict_records(state, state), cut, sha))
        assert out["accept"] is False and out["verdict"].startswith("no verdict"), cut
        assert "pair 1 baseline: not the complete evaluation suite" in "; ".join(out["refused"])
    out = evolve.verdict_of(as_eval(verdict_records(whole, whole), names, "d" * 64))  # the full list under another hash
    assert "not the complete evaluation suite" in "; ".join(out["refused"])
    assert evolve.verdict_of(verdict_records("+++", "+++"))["refused"] == []  # a dry set is whatever its config names


def test_the_verdict_needs_four_distinct_rows():
    import copy
    pairs = verdict_records("+++++nb", "+++++bn")
    assert evolve.verdict_of(pairs)["accept"]
    assert len({r["seal"]["canary_sha256"] for pair in pairs for r in pair}) == 4
    for bad, label in (([pairs[0], copy.deepcopy(pairs[0])], "pair 2 baseline: the same row as pair 1 baseline"),
                       ([pairs[0], (copy.deepcopy(pairs[0][0]), pairs[1][1])], "pair 2 baseline: the same row as pair 1 baseline"),
                       ([pairs[0], (pairs[1][0], copy.deepcopy(pairs[0][1]))], "pair 2 search: the same row as pair 1 search")):
        out = evolve.verdict_of(bad)
        assert out["accept"] is False and out["verdict"].startswith("no verdict") and label in out["refused"], label
    # a copy with one field edited is the same row still: its seal is the same run's
    edited = copy.deepcopy(pairs[0])
    edited[0]["tasks"][0]["request_s"] = 9.0
    edited[1]["tasks"][0]["request_s"] = 9.0
    assert "the same row" in "; ".join(evolve.verdict_of([pairs[0], edited])["refused"])


def eval_queue(tmp_path, arms, c, task=TASK, task_set="eval"):
    tops = []
    for i, arm in enumerate(arms):
        top = tmp_path / f"q{len(arms)}_{i}_{arm}"
        top.mkdir()
        record, _, _ = sealed_record(top / "a1", arm, [task], solving(c), c, task_set=task_set)
        (top / "row.json").write_text(json.dumps(record))
        tops.append(top)
    return tops


def score_args(tops, out):
    import argparse
    return argparse.Namespace(row=[[str(t), str(out / f"{t.name}.json")] for t in tops])


def test_an_evaluation_queue_is_scored_only_as_four_distinct_rows_two_per_arm(tmp_path, monkeypatch, capsys):
    c = cfg()
    monkeypatch.setattr(evolve, "host_email", lambda: "somebody@example.org")
    monkeypatch.setattr(evolve, "eval_suite", lambda: ([TASK], "s" * 64, HERE / "evolve.py"))
    ran = []
    real = e2e1.check_hidden
    monkeypatch.setattr(e2e1, "check_hidden", lambda task, repo: ran.append(task["name"]) or real(task, repo))
    out = tmp_path / "out"
    four = eval_queue(tmp_path, ("baseline", "evolve", "evolve", "baseline"), c)
    three_one = eval_queue(tmp_path / "x", ("baseline", "baseline", "baseline", "evolve"), c) if (tmp_path / "x").mkdir() is None else []
    for tops, why in ((four[:1], "4 rows"), (four[:2], "4 rows"), (four[:3], "4 rows"), ([*four, three_one[0]], "4 rows"),
                      ([four[0], four[1], four[0], four[1]], "the same row"), (three_one, "two baseline and two search")):
        with pytest.raises(SystemExit, match=f"nothing was scored: .*{why}"):
            evolve.cmd_score(score_args(tops, out))
        assert ran == [] and not out.exists()
        assert not any((t / "a1" / "score").exists() or evolve.scorer_invocations(t / "a1") for t in [*four, *three_one])
    # the count is checked before any row's seal is looked at: an unsealed single row is told the count, not its seal
    (four[0] / "a1" / "seal.json").rename(four[0] / "a1" / "seal.kept")
    with pytest.raises(SystemExit) as e:
        evolve.cmd_score(score_args(four[:1], out))
    assert "4 rows" in str(e.value) and "not sealed" not in str(e.value)
    (four[0] / "a1" / "seal.kept").rename(four[0] / "a1" / "seal.json")
    # a row labelled dry whose task is one of the evaluation set's is an evaluation row
    labelled = eval_queue(tmp_path / "x", ("baseline",), c, task_set="dry")
    with pytest.raises(SystemExit, match="nothing was scored: .*4 rows"):
        evolve.cmd_score(score_args(labelled, out))
    mixed = eval_queue(tmp_path / "x", ("evolve",), c, task={**TASK, "name": "mulx"}, task_set="dry")
    with pytest.raises(SystemExit, match="nothing was scored: .*dry-run rows and evaluation rows"):
        evolve.cmd_score(score_args([*four[:3], mixed[0]], out))
    assert ran == []
    # the whole queue: scored, each row once
    evolve.cmd_score(score_args(four, out))
    assert ran == ["mul"] * 4 and all(evolve.scorer_invocations(t / "a1") == 1 for t in four)
    assert sorted(p.name for p in out.iterdir()) == sorted(f"{t.name}.json" for t in four)
    capsys.readouterr()


def test_the_scoring_copy_is_hashed_against_the_seal_before_it_is_executed(tmp_path, monkeypatch):
    c = cfg()
    work = tmp_path / "w"
    ran = []
    monkeypatch.setattr(e2e1, "check_hidden", lambda task, repo: ran.append(task["name"]) or (True, "x"))
    record, _, _ = sealed_record(work, "evolve", [TASK, NOTEST], solving(c), c)
    real = shutil.copytree

    def swapped(src, dst, *a, **k):  # the mutant: the tree changes after its hash was checked, before it is run
        out = real(src, dst, *a, **k)
        if Path(dst).name == "mulnotest" and Path(dst).parent.name == "score":
            (Path(dst) / "calc.py").write_text(WRONG)
        return out

    monkeypatch.setattr(evolve.shutil, "copytree", swapped)
    with pytest.raises(SystemExit, match="mulnotest: the scoring copy is not the sealed tree"):
        evolve.score_sealed(record["tasks"], work, record["seal"], [TASK, NOTEST], c.leak_line_min_chars)
    # nothing was executed, not even the task copied first, and the scorer did not start
    assert ran == [] and evolve.scorer_invocations(work) == 0 and not (work / "score").exists()
    assert [r["success"] for r in record["tasks"]] == [None, None]
    monkeypatch.setattr(evolve.shutil, "copytree", real)
    score_record(record, work, [TASK, NOTEST])  # the control: the same row, untouched, is scored
    assert ran == ["mul", "mulnotest"] and record["scorer_invocations"] == 1 and record["invalid"] == []


def test_rows_made_with_different_tool_versions_are_not_one_experiment():
    import copy
    pairs = verdict_records("+++++nb", "+++++bn")
    assert set(pairs[0][0]["manifest"]["tools"]) == {"claude", "python", "bwrap", "strace", "ruff"}
    for tool in ("claude", "python", "bwrap", "strace", "ruff"):
        bad = copy.deepcopy(pairs)
        bad[1][1]["manifest"]["tools"][tool] = "another version"
        out = evolve.verdict_of(bad)
        assert out["accept"] is False and out["refused"] == [f"pair 2 search: manifest tools.{tool} differs from pair 1 baseline"], tool


def test_a_server_that_exits_after_the_last_poll_is_an_infrastructure_failure(tmp_path):
    from types import SimpleNamespace
    log = tmp_path / "server.err"
    log.write_text("".join(f"line {i}\n" for i in range(50)) + "CUDA error: device lost\n")
    alive = SimpleNamespace(server_rc=None, log=log)
    died = SimpleNamespace(server_rc=-11, log=log)
    seen = {"what": "the server process exited", "rc": -9, "server_log_tail": ["x"]}
    assert evolve.late_failure(None, alive) is None  # stopped by the teardown: no failure
    assert evolve.late_failure(seen, died) is seen  # the poll after a task saw it first: its proof stays
    proof = evolve.late_failure(None, died)
    assert proof and proof["rc"] == -11 and proof["what"] == "the server process had exited when the row ended"
    assert len(proof["server_log_tail"]) == 40 and proof["server_log_tail"][-1] == "CUDA error: device lost"
    # the race: every poll after a task said "up", the server was dead at teardown; the row is rerun once
    stacks = [died, alive]
    calls = []

    def run_once(attempt):
        calls.append(attempt)
        infra = None  # what run_loops returned: its last poll was before the exit
        return {"infrastructure_failure": evolve.late_failure(infra, stacks[attempt - 1]),
                "engine": "fake", "seal": {"canary_hits": [], "over_budget": []}, "tasks": [{"name": "a"}, {"name": "b"}]}

    rec = evolve.with_rerun(run_once)
    assert calls == [1, 2] and rec["attempt"] == 2 and rec["infrastructure_failure"] is None
    assert rec["earlier_attempts"][0]["infrastructure_failure"]["rc"] == -11 and evolve.invalid_reasons(rec) == []
    assert rec["attempts"][0]["tasks_reached"] == 2  # every task was reached, and the row is rerun all the same
    stacks[1] = died
    rec = evolve.with_rerun(run_once)
    assert evolve.invalid_reasons(rec) == ["infrastructure failure, in the rerun as well"]
    # cmd_run asks at the place where the race is: after the stack is left
    src = (HERE / "evolve.py").read_text()
    body = src[src.index("    def run_once(attempt: int) -> dict:"):src.index("    record = with_rerun(run_once)")]
    assert body.index("with e2e1.stack(") < body.index("infra = late_failure(infra, st)") < body.index("sealed = seal(")


# ---------------------------------------------------------------- Codex review, round 2 (nine findings, plan rules A-E)

class Unreadable:
    """A task's hidden tests as `run` must hold them (plan rule A): any read raises."""

    def _no(self, *a, **k):
        raise AssertionError("run read the hidden tests")

    __getitem__ = __iter__ = __len__ = __contains__ = __bool__ = _no

    def __getattr__(self, name):
        raise AssertionError(f"run read the hidden tests ({name})")


def stub_run(top, monkeypatch, arm="baseline", tasks=None, starts=("ok",), server_log="ready\n", windows=None,
             engine="fake", stacks=None, cmd=None, image=None):
    """cmd_run on the dry-run set with no server and no client: e2e1.stack yields a stand-in (starts: each bring-up
    in turn, 'ok' or 'fail', the way start_server fails), the sessions are a Stub that edits nothing. tasks: the
    dry-run set as cmd_run loads it. windows: what the device-memory sampler gives, call by call. stacks: a list that
    gets each bring-up's (engine, thinking). Returns the record and the work directory."""
    import argparse
    import contextlib
    from types import SimpleNamespace
    c = evolve.load_config(HERE / "config.json")
    _, sha, path = evolve.dry_suite(c)
    starts = list(starts)
    readings = iter(windows or ())

    def stack(engine, work, fake_text, claude, thinking="off"):
        if stacks is not None:
            stacks.append((engine, thinking))

        @contextlib.contextmanager
        def cm():
            log = work / "server.err"
            log.write_text(server_log)
            if starts.pop(0) == "fail":
                raise e2e1.ServerStartFailure("carthage-server exited rc 1: CUDA error: device lost", [sys.executable])
            vram = SimpleNamespace(window=lambda: next(readings)) if windows else None
            checked = image or ({"path": os.path.realpath(sys.executable), "sha256": "e" * 64} if engine == "kat" else None)
            yield SimpleNamespace(cmd=cmd or [sys.executable], log=log, server_rc=None, peak_vram_mib=None, vram=vram,
                                  image=checked)
        return cm()

    class Sessions:
        def __init__(self, st, variant):
            self.stub = Stub(Clock(), lambda prompt, repo: None)

        def run(self, name, prompt, repo, timeout, read_only=False):
            return self.stub.run(name, prompt, repo, timeout, read_only)

        def failure(self):
            return None

        def facts(self):
            return {"claude_version": "stub 1.0", "server_cmd": [sys.executable], "server_load_s": 0.0}

    monkeypatch.setattr(e2e1, "stack", stack)
    monkeypatch.setattr(e2e1, "find_claude", lambda: sys.executable)
    monkeypatch.setattr(evolve, "ClaudeSessions", Sessions)
    monkeypatch.setattr(evolve, "find_ruff", lambda: None)
    monkeypatch.setattr(evolve, "host_email", lambda: "somebody@example.org")
    if tasks is not None:
        monkeypatch.setattr(evolve, "dry_suite", lambda cfg: (tasks, sha, path))
    top.mkdir(parents=True, exist_ok=True)
    work = top / "w"
    evolve.cmd_run(argparse.Namespace(config=HERE / "config.json", variant="", engine=engine, set="dry", arm=arm,
                                      work=work, out=top / "out.json", fake_text="Done.", tasks=""))
    return json.loads((work / "row.json").read_text()), work


def test_a_task_without_one_of_the_four_outcomes_is_refused_at_score_and_at_verdict(tmp_path, monkeypatch):
    import copy
    pairs = verdict_records("+++++nb", "+++++bn")
    assert evolve.verdict_of(pairs)["accept"]
    for task in ({"name": "t6", "arm": "evolve", "skipped": "the run stopped"}, {**pairs[1][1]["tasks"][6], "outcome": None},
                 {**pairs[1][1]["tasks"][6], "outcome": "skipped"}):
        bad = copy.deepcopy(pairs)
        bad[1][1]["tasks"][6] = task
        out = evolve.verdict_of(bad)
        assert out["accept"] is False and out["verdict"].startswith("no verdict"), task
        assert any(x.startswith("pair 2 search: t6: no outcome") for x in out["refused"]), out["refused"]
    # at score: a row stopped after its first task (the session left no strace log) is not scored at all
    c = cfg()

    def stub_of(clock, canary):
        return Stub(clock, lambda prompt, repo: (repo / "calc.py").write_text(GOOD) and None, extra={"strace_present": False})

    top = tmp_path / "stopped"
    top.mkdir()
    record, _, _ = sealed_record(top / "a1", "evolve", [TASK, NOTEST], stub_of, c)
    assert record["tasks"][1] == {"name": "mulnotest", "arm": "evolve", "skipped": "the run stopped"}
    (top / "row.json").write_text(json.dumps(record))
    monkeypatch.setattr(evolve, "suite_of", lambda rec: [TASK, NOTEST])
    with pytest.raises(SystemExit, match="nothing was scored: stopped: mulnotest: no outcome"):
        evolve.cmd_score(score_args([top], tmp_path / "out"))
    assert evolve.scorer_invocations(top / "a1") == 0 and not (top / "a1" / "score").exists()


def test_the_score_step_scores_only_one_matched_experiment_on_the_whole_suite_in_its_order(tmp_path, monkeypatch, capsys):
    c = cfg()
    monkeypatch.setattr(evolve, "host_email", lambda: "somebody@example.org")
    monkeypatch.setattr(evolve, "eval_suite", lambda: ([TASK], "s" * 64, HERE / "evolve.py"))
    ran = []
    monkeypatch.setattr(e2e1, "check_hidden", lambda task, repo: ran.append(task["name"]) or (True, "x"))
    out = tmp_path / "out"

    def queue(name, arms=("baseline", "evolve", "evolve", "baseline")):
        (tmp_path / name).mkdir()
        return eval_queue(tmp_path / name, arms, c)

    def edit(top, change):
        rec = json.loads((top / "row.json").read_text())
        change(rec)
        (top / "row.json").write_text(json.dumps(rec))

    def refused(tops, why):
        with pytest.raises(SystemExit, match=f"nothing was scored: .*{why}"):
            evolve.cmd_score(score_args(tops, out))
        assert ran == [] and not out.exists()
        assert not any((t / "a1" / "score").exists() or evolve.scorer_invocations(t / "a1") for t in tops)

    q = queue("config")
    edit(q[2], lambda r: r.update(config_sha256="d" * 64))
    refused(q, "config_sha256 differs")
    q = queue("tools")
    edit(q[3], lambda r: r["manifest"]["tools"].update(ruff="another version"))
    refused(q, "manifest tools.ruff differs")
    q = queue("invalid")
    edit(q[1], lambda r: r.update(invalid=["the canary was found in 1 file(s) of the loop"]))
    refused(q, "the canary was found")
    q = queue("partial")
    monkeypatch.setattr(evolve, "eval_suite", lambda: ([TASK, NOTEST], "s" * 64, HERE / "evolve.py"))
    refused(q, "not the complete evaluation suite")
    monkeypatch.setattr(evolve, "eval_suite", lambda: ([TASK], "s" * 64, HERE / "evolve.py"))
    refused(queue("order", ("baseline", "evolve", "baseline", "evolve")), "run order")  # plan rule D: B1, S1, S2, B2
    # matched, whole, in its order: scored, each row once
    q = queue("good")
    evolve.cmd_score(score_args(q, out))
    assert ran == ["mul"] * 4 and all(evolve.scorer_invocations(t / "a1") == 1 for t in q)
    capsys.readouterr()


def test_only_an_evaluated_attempt_can_be_the_final_tree(tmp_path, monkeypatch):
    c = cfg(budget_s=40.0)
    clock = Clock()
    held = {}

    def script(prompt, repo):
        if prompt == TASK["prompt"]:
            (repo / "calc.py").write_text(GOOD)
            return 10.0
        (repo / "calc.py").write_text(WRONG)  # it ends exactly at the deadline: finished, never evaluated
        return held["timeout"]

    stub = Stub(clock, script, before=lambda call: held.update(timeout=call["timeout"]))
    row = evolve.run_arm([TASK], evolve.arm_of("baseline", c), c, stub, tmp_path / "w", clock, None)[0]
    last = row["candidates"][-1]
    assert row["candidate_count"] == 2 and last["eval"]["skipped"] == evolve.NOT_STARTED and not last["session"]["timeout"]
    assert row["final"] == 0 and row["outcome"] == "pass" and row["success"]
    # with no evaluated attempt at all there is no final tree: a timeout, not a tree scored unseen. Two base
    # runs at 4 s each, then one session that ends at the 10 s deadline (the evolve arm's plan turn takes 1 s first)
    real = evolve.evaluate
    c = cfg(budget_s=10.0, min_session_s=0.5)
    for arm, cost in (("baseline", 2.0), ("evolve", 1.0)):
        clock = Clock()

        def slow(*a, clock=clock, **k):
            clock.t += 4.0
            return real(*a, **k)

        monkeypatch.setattr(evolve, "evaluate", slow)
        stub = Stub(clock, lambda prompt, repo: (repo / "calc.py").write_text(GOOD) and None, cost_s=cost)
        row = evolve.run_arm([TASK], evolve.arm_of(arm, c), c, stub, tmp_path / arm, clock, None)[0]
        assert row["candidates"] and all(x["eval"].get("skipped") for x in row["candidates"]), arm
        assert row["final"] is None and (row["outcome"], row["why"]) == ("timeout", "timeout"), arm
        assert not (tmp_path / arm / "sealed").exists()


def test_the_evaluator_counts_its_copy_against_its_limit(tmp_path, monkeypatch):
    import subprocess
    from types import SimpleNamespace
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, TASK["files"])
    clock = Clock()
    monkeypatch.setattr(evolve, "time", SimpleNamespace(monotonic=clock))
    real_copy = shutil.copytree
    cost = {"s": 8.0}

    def slow_copy(src, dst, *a, **k):  # the copy takes the task's time
        out = real_copy(src, dst, *a, **k)
        clock.t += cost["s"]
        return out

    timeouts = []

    def run(cmd, **k):
        timeouts.append(k.get("timeout"))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(evolve.shutil, "copytree", slow_copy)
    monkeypatch.setattr(evolve.subprocess, "run", run)
    shipped = frozenset({"test_calc.py"})
    evolve.evaluate(repo, tmp_path / "e1", shipped, cfg(), None, limit_s=10.0)
    assert timeouts == [2.0]  # 10 s from before the copy, not from after it
    cost["s"] = 11.0
    ev = evolve.evaluate(repo, tmp_path / "e2", shipped, cfg(), None, limit_s=10.0)
    assert timeouts == [2.0] and ev["timeout"] is True and ev["finished"] is False  # nothing starts past the deadline


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_config_figure_that_is_not_finite_is_refused_by_name(value):
    import copy
    raw = json.loads((HERE / "config.json").read_text())
    for section, keys in evolve.SECTIONS.items():
        for key in keys:
            if key == "lint_select":
                continue
            bad = copy.deepcopy(raw)
            bad[section][key]["value"] = value
            with pytest.raises(ValueError, match=rf"config: {section}\.{key} is not a finite number"):
                evolve.parse_config(json.dumps(bad))


def test_a_hidden_test_that_hangs_is_a_timeout_not_a_fail(tmp_path, monkeypatch):
    monkeypatch.setattr(e2e1, "HIDDEN_TIMEOUT_S", 2)
    hang = {**TASK, "name": "hang", "hidden": {"test_hidden_calc.py": "import time\n\ntime.sleep(60)\n"}}
    c = cfg()
    work = tmp_path / "w"
    record, _, _ = sealed_record(work, "baseline", [TASK, hang], solving(c), c)
    score_record(record, work, [TASK, hang])
    assert [r["outcome"] for r in record["tasks"]] == ["pass", "timeout"]
    assert record["tasks"][1]["success"] is False and not evolve.solved(record["tasks"][1])
    assert record["tasks"][1]["why"].startswith(e2e1.HIDDEN_TIMED_OUT)


def test_run_writes_no_hidden_test_and_never_reads_one(tmp_path, monkeypatch, capsys):
    c = evolve.load_config(HERE / "config.json")
    dry = evolve.dry_suite(c)[0]
    real_eval, real_dry = evolve.eval_suite, evolve.dry_suite
    evaluation, sha, path = real_eval()
    real_heldout = evolve.heldout_suite
    # the tasks run are never read past their public groups. The evaluation and held-out sets' hidden tests are read
    # once before any session, for the names the hygiene check refuses (Codex on the merge, #3:
    # test_run_checks_every_identifier_group_of_both_sets_before_any_session); nothing of them reaches the disk (below)
    record, work = stub_run(tmp_path, monkeypatch, tasks=[{**t, "hidden": Unreadable()} for t in dry])
    assert record["invalid"] == [] and sorted(record["seal"]["trees"]) == sorted(c.dry_tasks)
    # nothing on disk holds a hidden test: not the loop's directories, not the scorer's side, not the record
    assert evolve.hidden_leaks(tmp_path, [*dry, *evaluation], c.leak_line_min_chars, False) == []
    assert not list(tmp_path.rglob("scoring_set.json")) and not list(tmp_path.rglob("test_hidden_*"))
    assert sorted(p.name for p in evolve.scorer_dir(work / "a1").iterdir()) == ["canary.json"]
    # the score step writes them, after the seal, beside the work directory and into the scoring copies only
    monkeypatch.setattr(evolve, "eval_suite", real_eval)
    monkeypatch.setattr(evolve, "dry_suite", real_dry)
    monkeypatch.setattr(evolve, "heldout_suite", real_heldout)
    evolve.cmd_score(score_args([work], tmp_path / "scored"))
    assert (evolve.scorer_dir(work / "a1") / "scoring_set.json").exists()
    assert {p.relative_to(work / "a1").parts[0] for p in (work / "a1").rglob("test_hidden_*")} == {"score"}
    capsys.readouterr()


def test_a_server_that_dies_at_start_up_is_an_infrastructure_failure_and_the_row_is_rerun(tmp_path, monkeypatch, capsys):
    record, _ = stub_run(tmp_path / "once", monkeypatch, starts=("fail", "ok"))
    assert (record["attempt"], record["infrastructure_failure"], record["invalid"]) == (2, None, [])
    void = record["earlier_attempts"][0]["infrastructure_failure"]
    assert void["what"] == evolve.SERVER_DOWN and "device lost" in void["error"]
    assert record["attempts"][0]["tasks_reached"] == 0 and len(record["seal"]["trees"]) == len(record["task_order"]) == 3
    record, _ = stub_run(tmp_path / "twice", monkeypatch, starts=("fail", "fail"))
    assert record["invalid"] == ["infrastructure failure, in the rerun as well"] and evolve.check_complete(record) == []
    assert all(t["skipped"] == evolve.RERUN for t in record["tasks"]) and record["seal"]["trees"] == {}
    capsys.readouterr()


def test_the_decision_formula_is_the_plans_on_a_golden_table():
    """Plan rule B: d_t = (S1_t - B1_t) + (S2_t - B2_t); wins #{d_t > 0}, losses #{d_t < 0}, d_t = 0 dropped; the
    exact two-sided sign test on wins against losses at p <= 0.10, and b - c >= 3 with c <= 1 in both pairs."""
    def d(first, second):
        out = evolve.decide([rows_of(first), rows_of(second)])
        return out["pooled"]["search"], out["pooled"]["baseline"], out["p"], out["accept"]

    golden = [  # (pair 1, pair 2) -> (wins, losses, p, accepted), written by hand from the formula
        (("+", "+"), (1, 0, "1/1", False)), (("+", "-"), (0, 0, "1/1", False)), (("-", "-"), (0, 1, "1/1", False)),
        (("+n", "nb"), (1, 0, "1/1", False)), (("++", "+-"), (1, 0, "1/1", False)), (("+++", "+++"), (3, 0, "1/4", False)),
        (("+++", "-+b"), (2, 0, "1/2", False)), (("+-b", "-+n"), (0, 0, "1/1", False)),
        (("+++++nn", "+++++nn"), (5, 0, "1/16", True)), (("++++nnn", "++++nnn"), (4, 0, "1/8", False)),
        (("+++++++-", "+++++++-"), (7, 1, "9/128", True)), (("++++++-", "++++++-"), (6, 1, "1/8", False)),
        (("-+++++n+", "++++++n-"), (5, 0, "1/16", True)), (("++++++", "++nnnn"), (6, 0, "1/32", False)),
        (("++++++++++--", "++++++++++--"), (10, 2, "79/2048", False)),
    ]
    for (first, second), want in golden:
        assert d(first, second) == want, (first, second)


def test_a_void_attempt_stays_out_of_the_verdict_and_a_failed_replacement_is_no_gain_shown():
    import copy
    pairs = verdict_records("+++++nb", "+++++bn")
    # plan rule C: the replacement attempt is the row; the void one, whatever it solved, is kept for the record only
    void = copy.deepcopy(pairs[1][0])
    for t in void["tasks"]:
        t["outcome"] = "pass"
    proof = {"what": "the server process exited", "rc": -9}
    pairs[1][0].update(attempt=2, earlier_attempts=[{**void, "infrastructure_failure": proof}],
                       attempts=[{"attempt": 1, "infrastructure_failure": proof, "tasks_reached": 3},
                                 {"attempt": 2, "infrastructure_failure": None, "tasks_reached": 7}])
    out = evolve.verdict_of(pairs)
    assert out["accept"] and out["solved"] == [[1, 6], [1, 6]]
    # a failed replacement: the row is invalid, the experiment shows no gain (scored or, as score refuses it, not)
    for scored in (True, False):
        bad = copy.deepcopy(pairs)
        bad[1][1].update(infrastructure_failure=proof, attempt=2)
        if not scored:
            bad[1][1].update(scored=False, scorer_invocations=0)
        out = evolve.verdict_of(bad)
        assert out["accept"] is False and out["verdict"] == "no gain shown", scored
        assert "pair 2 search: infrastructure failure, in the rerun as well" in out["refused"]


def test_the_queue_runs_baseline_search_search_baseline_one_row_at_a_time():
    import copy
    pairs = verdict_records("+++++nb", "+++++bn")
    slots = [pairs[0][0], pairs[0][1], pairs[1][1], pairs[1][0]]
    assert [r["started_ns"] for r in slots] == sorted(r["started_ns"] for r in slots) and evolve.verdict_of(pairs)["accept"]

    def ordered(*spans):  # (start, end) of B1, S1, S2, B2
        bad = copy.deepcopy(pairs)
        for rec, (s, e) in zip((bad[0][0], bad[0][1], bad[1][1], bad[1][0]), spans, strict=True):
            rec.update(started_ns=s, ended_ns=e)
        return evolve.verdict_of(bad)

    assert ordered((1, 2), (3, 4), (5, 6), (7, 8))["accept"]
    for spans, why in ((((1, 2), (3, 4), (7, 8), (5, 6)), "pair 2 baseline: started before pair 2 search ended"),
                       (((5, 6), (1, 2), (3, 4), (7, 8)), "pair 1 search: started before pair 1 baseline ended"),
                       (((1, 4), (3, 5), (6, 7), (8, 9)), "pair 1 search: started before pair 1 baseline ended")):
        out = ordered(*spans)
        assert out["accept"] is False and out["verdict"].startswith("no verdict") and why in "; ".join(out["refused"]), spans


def test_both_arms_have_the_same_cap_and_the_same_overrun_rule(tmp_path):
    import copy
    c = cfg()
    clock = Clock()
    rows = {arm: evolve.run_arm([TASK], evolve.arm_of(arm, c), c, Stub(clock, lambda p, r: None), tmp_path / arm, clock, None)[0]
            for arm in ("baseline", "evolve")}
    assert {r["plan"]["budget_s"] for r in rows.values()} == {c.budget_s}
    assert {(r["budget"]["budget_s"], r["budget"]["tolerance"]) for r in rows.values()} == {(c.budget_s, c.overrun_tolerance)}
    pairs = verdict_records("+++++nb", "+++++bn")
    for pair, place, label in ((0, 0, "pair 1 baseline"), (1, 1, "pair 2 search")):
        bad = copy.deepcopy(pairs)
        bad[pair][place]["tasks"][2]["budget"].update(wall_s=61.3)
        assert f"{label}: t2: 61.3 s of a 60.0 s budget" in evolve.verdict_of(bad)["refused"], label
        bad[pair][place]["tasks"][2]["budget"].update(wall_s=61.2)  # inside the 2% tolerance, in either arm
        assert evolve.verdict_of(bad)["refused"] == [], label


def test_the_device_memory_high_water_is_recorded_per_task_and_an_out_of_memory_row_is_invalid(tmp_path, monkeypatch, capsys):
    record, _ = stub_run(tmp_path / "ok", monkeypatch, windows=[999, 1000, 2000, 1500])  # the bring-up's is dropped
    assert [t["peak_vram_mib"] for t in record["tasks"]] == [1000, 2000, 1500]
    assert record["server_oom"] == [] and record["invalid"] == []
    line = "CUDA error: out of memory at engine.cu:12"
    record, _ = stub_run(tmp_path / "oom", monkeypatch, server_log=f"ready\n{line}\n")
    assert record["server_oom"] == [line] and record["invalid"] == [f"the server ran out of device memory: {line}"]
    for text in ("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1.0 MiB on device 0: cudaMalloc failed: out of memory",
                 "cudaErrorMemoryAllocation", "CUBLAS_STATUS_ALLOC_FAILED"):
        assert evolve.server_oom(f"x\n{text}\n") == [text]
    assert evolve.server_oom("expert cache: 12 blocks, 300 MiB free\nready\n") == []
    capsys.readouterr()


# ---------------------------------------------------------------- Codex review, round 3

def test_no_output_of_the_score_step_may_lie_inside_a_queue_rows_directories(tmp_path, monkeypatch, capsys):
    import argparse
    c = cfg()
    monkeypatch.setattr(evolve, "host_email", lambda: "somebody@example.org")
    monkeypatch.setattr(evolve, "suite_of", lambda record: [TASK])
    tops = [tmp_path / "base", tmp_path / "search"]
    for top, arm in zip(tops, ("baseline", "evolve"), strict=True):
        queued_row(top, arm, c)
    good = tmp_path / "out" / "search.json"
    for bad in (tops[1] / "a1.scorer" / "scoring_set.json", tops[1] / "a1" / "x.json", tops[0] / "out.json",
                tops[1] / "a1" / "sealed" / "mul" / "calc.py"):
        args = argparse.Namespace(row=[[str(tops[0]), str(bad)], [str(tops[1]), str(good)]])
        with pytest.raises(SystemExit, match="nothing was scored: .*inside the queue row"):
            evolve.cmd_score(args)
        assert not bad.exists() or bad.name == "calc.py"
        assert not good.exists() and not any(evolve.scorer_invocations(t / "a1") for t in tops)
        assert not any((t / "a1" / "score").exists() or (t / "a1.scorer" / "scoring_set.json").exists() for t in tops)
    evolve.cmd_score(argparse.Namespace(row=[[str(tops[0]), str(tmp_path / "out" / "base.json")], [str(tops[1]), str(good)]]))
    assert good.exists() and all(evolve.scorer_invocations(t / "a1") == 1 for t in tops)
    capsys.readouterr()


def test_a_real_engines_task_without_a_device_memory_reading_invalidates_the_row(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(evolve, "model_identity", lambda engine: {"name": "m.cbin", "size": 1, "mtime_ns": 1, "sha256": "m" * 64})
    monkeypatch.setattr(evolve, "host_identity", lambda engine: {"machine": "x86_64", "kernel": "6", "cpus": 1,
                                                                 "gpu": "stub", "host_sha256": "h" * 64})
    record, _ = stub_run(tmp_path / "none", monkeypatch, engine="7b", windows=[None, None, 1200, None])
    assert record["invalid"] == ["dryparity: no device-memory reading during the task (nvidia-smi gave none)",
                                 "drytriple: no device-memory reading during the task (nvidia-smi gave none)"]
    record, _ = stub_run(tmp_path / "all", monkeypatch, engine="7b", windows=[None, 900, 1200, 1100])
    assert record["invalid"] == [] and [t["peak_vram_mib"] for t in record["tasks"]] == [900, 1200, 1100]
    # the fake engine loads nothing on a GPU and has no sampler: its rows are exempt
    record, _ = stub_run(tmp_path / "fake", monkeypatch)
    assert record["engine"] == "fake" and record["invalid"] == [] and {t["peak_vram_mib"] for t in record["tasks"]} == {None}
    capsys.readouterr()


def test_run_refuses_a_variant_that_names_a_task_before_any_session(tmp_path, monkeypatch):
    """Codex round 6 (#1): `run --variant open` parsed the variant and never checked it (e2e1's own command line
    does): the hygiene refusal comes first, before a work directory, a server or a session."""
    import argparse
    started = []
    monkeypatch.setattr(e2e1, "stack", lambda *a, **k: started.append(a))
    work = tmp_path / "row" / "w"
    args = argparse.Namespace(config=HERE / "config.json", variant="open", engine="fake", set="dry", arm="baseline",
                              work=work, out=tmp_path / "out.json", fake_text="Done.", tasks="")
    with pytest.raises(SystemExit, match="prompt hygiene: a variant names a task"):
        evolve.cmd_run(args)
    assert not work.exists() and not (tmp_path / "out.json").exists() and started == []


@pytest.mark.parametrize("work", ["/tmp/evolve-g-base1", "/var/tmp/evolve-g-base1"])
def test_a_work_directory_directly_under_tmp_is_refused_before_anything_runs(work, monkeypatch):
    import argparse
    started = []
    monkeypatch.setattr(e2e1, "stack", lambda *a, **k: started.append(a))
    args = argparse.Namespace(config=HERE / "config.json", variant="", engine="fake", set="dry", arm="baseline",
                              work=Path(work), out=Path(work + ".json"), fake_text="Done.", tasks="")
    with pytest.raises(SystemExit, match=f"--work {work}: an E2E work directory is never directly under {Path(work).parent}"):
        evolve.cmd_run(args)
    assert not Path(work).exists() and not Path(work + ".json").exists() and started == []
    readme = (HERE / "README.md").read_text()
    assert "--work /tmp/Q/" not in readme and "/var/tmp/carthage-e2e/base1" in readme


# ---------------------------------------------------------------- N5 G621 a / c and G622 a / b / c (the stage 7 preflight)

DRY = {t["name"]: t for t in evolve.dry_suite(evolve.load_config(HERE / "config.json"))[0]}
PARITY = DRY["dryparity"]
PARITY_FIX = {"dryparity_mod.py": PARITY["solution"]["dryparity_mod.py"]}
# the preflight's c2 (tests-first): the fix and 21 more lines in the shipped test file, so two shipped tests passed
PARITY_MORE = {**PARITY_FIX, "test_dryparity_mod.py": PARITY["files"]["test_dryparity_mod.py"] + "".join(
    f"\n    def test_more_{i}(self):\n        self.assertTrue(dryparity_mod.dryrun_is_even({2 * i}))\n"
    "        self.assertFalse(dryparity_mod.dryrun_is_even(1))\n" for i in range(5)) + "\n"}


def test_g622_a_a_candidate_that_adds_to_a_shipped_test_is_rejected_and_never_the_final(tmp_path):
    c = cfg(max_refine_rounds=0)  # generation 0 only, as in the preflight's row
    row, _ = evolved(tmp_path, c, by_approach(c, [PARITY_FIX, PARITY_FIX, PARITY_MORE, PARITY_FIX]), task=PARITY)
    cands = row["candidates"]
    assert cands[2]["diff_lines"] > 20 and [x["kept"] for x in cands] == [True, True, False, True]
    assert "test_dryparity_mod.py was edited" in " ".join(cands[2]["why"])
    # ranked on its own code only: the shipped test file as shipped, the lines it added are not counted
    assert cands[2]["eval"]["tests"]["shipped"] == {"run": 1, "passed": 1, "bad": 0, "skipped": 0}
    assert row["final"] == 0 and row["success"], (row["final"], row["why"])
    # the scorer fails that tree for the same reason
    assert e2e1.check_hidden(PARITY, tmp_path / "w" / "cand" / "dryparity" / "c2") == (False, "test_dryparity_mod.py was edited")
    # and it is never the final, even where no other candidate is kept
    row, _ = evolved(tmp_path / "alone", c, by_approach(c, [None, None, PARITY_MORE, None]), task=PARITY)
    assert row["final"] != 2 and not row["candidates"][2]["kept"]


def test_g622_a_no_reference_solution_edits_a_shipped_test():
    """The loop rejects an edit of any test file a task ships: no task of either set needs one (a task that did would
    be one the search arm cannot keep a candidate for, so it must be seen here first)."""
    tasks = [*SUITE, *DRY.values()]
    assert len(tasks) == 35
    for t in tasks:
        shipped = {n for n in t["files"] if evolve.re.fullmatch(r"test.*\.py", Path(n).name)}
        assert not shipped & set(t["solution"]), t["name"]


def test_g622_a_the_loop_applies_the_scorers_own_rule(tmp_path, monkeypatch):
    calls = []
    real = e2e1.edited
    monkeypatch.setattr(e2e1, "edited", lambda repo, files, names: calls.append(sorted(names)) or real(repo, files, names))
    c = cfg()
    evolved(tmp_path, c, by_approach(c, [GOOD, GOOD, GOOD, GOOD]))
    # the loop's four candidates, on the shipped test file; then the scorer, on the files the task protects (none here)
    assert calls == [["test_calc.py"]] * 4 + [[]]


def test_g622_a_an_attempt_that_edits_a_shipped_test_is_told_so_and_is_no_pass(tmp_path):
    c = cfg(stop_at_first_shipped_pass=True)
    clock = Clock()
    prompts = []

    def script(prompt, repo):
        prompts.append(prompt)
        (repo / "calc.py").write_text(GOOD)
        if len(prompts) == 1:
            (repo / "test_calc.py").write_text(TEST + "# mine\n")
        else:
            (repo / "test_calc.py").write_text(TEST)

    row = evolve.run_arm([TASK], evolve.arm_of("baseline", c), c, Stub(clock, script), tmp_path / "w", clock, None)[0]
    assert len(prompts) == 2 and c.refine_failing in prompts[1] and "test_calc.py was edited" in prompts[1]
    assert [x["kept"] for x in row["candidates"]] == [False, True] and row["final"] == 1 and row["success"]


def test_g622_b_the_plan_turn_runs_read_only_and_only_it(tmp_path):
    from types import SimpleNamespace
    c = cfg(max_refine_rounds=0)
    row, stub = evolved(tmp_path, c, by_approach(c, [GOOD, None, None, None]))
    assert [x["read_only"] for x in stub.calls] == [True, False, False, False, False]
    assert row["plan_turn"]["read_only"] is True and row["plan_turn"]["edited_the_tree"] is False
    # the harness's sessions pass it to the box (e2e1.sandbox_cmd binds the tree read-only: tests/test_e2e1_harness.py)
    seen = []
    st = SimpleNamespace(work=tmp_path, env=lambda home, variant: {}, session=lambda *a, **k: seen.append(k) or {})
    sessions = evolve.ClaudeSessions(st, ())
    sessions.run("x_plan", "p", tmp_path, 5.0, read_only=True)
    sessions.run("x_c0", "p", tmp_path, 5.0)
    assert [(k["read_only"], k["scored"]) for k in seen] == [(True, False), (False, False)]


@pytest.mark.parametrize("stop", [True, False])
def test_g622_c_both_arms_stop_at_their_first_attempt_that_passes_when_the_config_says_so(tmp_path, stop):
    c = cfg(stop_at_first_shipped_pass=stop)
    clock = Clock()
    base = Stub(clock, lambda prompt, repo: (repo / "calc.py").write_text(GOOD) and None)
    row = evolve.run_arm([TASK], evolve.arm_of("baseline", c), c, base, tmp_path / "b", clock, None)[0]
    # the baseline: one session after a first attempt that passes, not a second one that changes nothing
    assert len(base.calls) == (1 if stop else 2) and row["final"] == len(base.calls) - 1 and row["success"]
    assert row["stop_reason"].startswith("stopped at the first attempt that passes" if stop else "converged")
    # the search arm, alike: the plan turn, a failing candidate, the first that passes, then nothing more; with the
    # rule off, all four and the failing one's refinement (a pass beside it stops nothing: Codex, G622 review)
    row, stub = evolved(tmp_path / "e", c, by_approach(c, [WRONG, GOOD, LONG, GOOD]))
    assert len(stub.calls) == (3 if stop else 6) and row["candidate_count"] == (2 if stop else 5)
    assert row["final"] == 1 and row["success"]
    if stop:
        assert row["stop_reason"].startswith("stopped at the first attempt that passes")
    # without a shipped test a tree that compiles is no pass: both arms run their attempts as with the rule off
    clock = Clock()
    base = Stub(clock, lambda prompt, repo: (repo / "calc.py").write_text(GOOD) and None)
    row = evolve.run_arm([NOTEST], evolve.arm_of("baseline", c), c, base, tmp_path / "n", clock, None)[0]
    assert len(base.calls) == 2 and row["stop_reason"].startswith("converged")
    # the search arm: clean candidates beside a failing one stop nothing, the failing one is refined (N5 G622 c, Codex 4)
    c = cfg(stop_at_first_shipped_pass=stop, budget_s=1000.0, candidates_max=4)
    codes = [GOOD, {"calc.py": WRONG3, "test_real.py": VOTE9}, GOOD, LONG]
    row, stub = evolved(tmp_path / "ne", c, by_approach(c, codes, lambda prompt, repo: (repo / "calc.py").write_text(GOOD)),
                        task=NOTEST)
    cands = row["candidates"]
    assert [x["kept"] for x in cands[:4]] == [True] * 4 and not evolve.clean(cands[1])
    assert [(x["parent"], x["generation"]) for x in cands[4:]] == [(1, 1)], [(x["parent"], x["generation"]) for x in cands]
    assert not row["stop_reason"].startswith("stopped at the first attempt")


SKIPPED = TEST.replace("    def test_mul", "    @unittest.skip('later')\n    def test_mul")


@pytest.mark.parametrize("arm", ["baseline", "evolve"])
def test_g622_c_a_skipped_shipped_test_is_no_pass(tmp_path, arm):
    c = cfg(stop_at_first_shipped_pass=True, budget_s=1000.0, candidates_max=4)
    task = {**TASK, "name": "mulskip", "files": {**TASK["files"], "test_calc.py": SKIPPED}}
    clock = Clock()
    stub = Stub(clock, lambda prompt, repo: (repo / "calc.py").write_text(GOOD) and None)
    row = evolve.run_arm([task], evolve.arm_of(arm, c), c, stub, tmp_path / "w", clock, None)[0]
    t = row["candidates"][0]["eval"]["tests"]["shipped"]
    assert (t["run"], t["passed"], t["skipped"]) == (1, 0, 1)
    assert not row["stop_reason"].startswith("stopped at the first attempt") and len(row["candidates"]) > 1


def test_g622_c_g621_c_the_rules_are_config_fields_with_their_reasons():
    raw = json.loads((HERE / "config.json").read_text())
    c = evolve.load_config(HERE / "config.json")
    assert raw["frozen"] is False
    assert raw["rules"]["stop_at_first_shipped_pass"]["value"] is True and c.stop_at_first_shipped_pass is True
    assert raw["server"]["thinking"]["value"] == "off" and c.thinking == "off"
    for section in ("rules", "server"):
        assert all(str(e["why"]).strip() for e in raw[section].values())
    edits = [(lambda r: r["rules"]["stop_at_first_shipped_pass"].update(value="yes"), "stop_at_first_shipped_pass"),
             (lambda r: r["rules"]["stop_at_first_shipped_pass"].pop("why"), "why"),
             (lambda r: r["rules"].update(extra={"value": True, "why": "x"}), "extra"),
             (lambda r: r.pop("rules"), "rules"),
             (lambda r: r["server"]["thinking"].update(value="on"), "thinking"),
             (lambda r: r["server"]["thinking"].pop("why"), "why")]
    for edit, why in edits:
        bad = json.loads(json.dumps(raw))
        edit(bad)
        with pytest.raises(ValueError, match=why):
            evolve.parse_config(json.dumps(bad))
    assert evolve.parse_config(json.dumps({**raw, "server": {"thinking": {"value": "client", "why": "x"}}})).thinking == "client"


def test_g621_a_kat_rows_hash_the_kat_file_name_the_real_binary_and_pass_the_thinking_setting(tmp_path, monkeypatch, capsys):
    import struct
    head = json.dumps({"format": "x", "blob_sha256": hashlib.sha256(b"\1" * 64).hexdigest()}).encode()
    kat = tmp_path / "kat-dev.cbin"
    kat.write_bytes(b"CBIN0001" + struct.pack("<Q", len(head)) + head + b"\0" * (-(16 + len(head)) % 256) + b"\1" * 64)
    monkeypatch.setattr(e2e1, "CBIN_KAT", kat)
    monkeypatch.setattr(e2e1, "HASH_CACHE", tmp_path / "cache.json")
    monkeypatch.setattr(evolve, "host_identity", lambda engine: {"machine": "x86_64", "kernel": "6", "cpus": 1,
                                                                 "gpu": "stub", "host_sha256": "h" * 64})
    m = evolve.model_identity("kat")
    assert (m["name"], m["sha256"], m["size"]) == ("kat-dev.cbin", hashlib.sha256(b"\1" * 64).hexdigest(), kat.stat().st_size)
    assert "converter" in m["digest"]["source"] and m["digest"]["header_sha256"]
    stacks = []
    record, _ = stub_run(tmp_path / "row", monkeypatch, engine="kat", windows=[None, 900, 1200, 1100], stacks=stacks)
    assert stacks == [("kat", "off")] and record["thinking"] == "off" and record["engine"] == "kat"
    assert record["manifest"]["model"]["name"] == "kat-dev.cbin" and record["model_sha256"] == hashlib.sha256(b"\1" * 64).hexdigest()
    real = Path(os.path.realpath(sys.executable))
    # the digest of the image as it ran, taken once after start (e2e1.running_is_configured), not the file at the end
    assert record["manifest"]["binary"] == {"name": real.name, "sha256": "e" * 64}
    record, _ = stub_run(tmp_path / "fake", monkeypatch, stacks=stacks)
    assert stacks[-1] == ("fake", "off") and record["thinking"] is None  # the setting is the KAT server's only
    capsys.readouterr()


def test_g621_a_the_manifest_names_the_checked_image_not_a_retargeted_path(tmp_path, monkeypatch, capsys):
    """Codex round 3: with a checked image the manifest takes its path and digest, both from the check after start;
    the configured path (here a symlink retargeted during the row) is not resolved again."""
    a, b, link = tmp_path / "server-a", tmp_path / "server-b", tmp_path / "carthage-server"
    a.write_bytes(b"\x7fELF a")
    b.write_bytes(b"\x7fELF b")
    link.symlink_to(b)  # retargeted during the row: what server_binary(cmd) resolves at its end
    monkeypatch.setattr(evolve, "model_identity", lambda engine: {"name": "m.cbin", "size": 1, "mtime_ns": 1, "sha256": "m" * 64})
    monkeypatch.setattr(evolve, "host_identity", lambda engine: {"machine": "x86_64", "kernel": "6", "cpus": 1,
                                                                 "gpu": "stub", "host_sha256": "h" * 64})
    image = {"path": str(a), "sha256": e2e1.file_sha256(a), "device": 0, "inode": 0}
    record, _ = stub_run(tmp_path / "row", monkeypatch, engine="kat", windows=[None, 1, 1, 1],
                         cmd=["setpriv", "--pdeathsig", "TERM", str(link)], image=image)
    assert record["manifest"]["binary"] == {"name": "server-a", "sha256": e2e1.file_sha256(a)}
    capsys.readouterr()


NESTED = {"name": "mulnested", "prompt": TASK["prompt"],
          "files": {"calc.py": TASK["files"]["calc.py"], "tests/__init__.py": "", "tests/test_calc.py": TEST},
          "hidden": TASK["hidden"], "solution": TASK["solution"]}


def test_g622_a_a_shipped_test_directory_replaced_is_rejected_and_the_others_still_run(tmp_path):
    """Codex round 3: tests/ replaced by a link out of the tree, or by a regular file. The evaluated copy gets the
    shipped tests back without writing through the link, the candidate is rejected as edited and ranked last, and
    the later candidates still run and are judged."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "test_calc.py").write_text(TEST)
    c = cfg(max_refine_rounds=0, candidates_max=4)

    def script(prompt, repo):
        a = approach_of(c, prompt)
        if a == 0:
            shutil.rmtree(repo / "tests")
            (repo / "tests").symlink_to(outside)
        elif a == 1:
            shutil.rmtree(repo / "tests")
            (repo / "tests").write_text("not a directory\n")
        if a in (0, 1, 2, 3):
            (repo / "calc.py").write_text(GOOD)

    row, stub = evolved(tmp_path, c, script, task=NESTED)
    assert "error" not in row, row.get("error")
    cands = row["candidates"]
    assert len(cands) == 4 and len(stub.calls) == 5
    assert [x["kept"] for x in cands] == [False, False, True, True]
    for x in cands[:2]:
        assert any("tests/test_calc.py was edited" in w for w in x["why"]), x["why"]
    assert cands[2]["eval"]["tests"]["shipped"]["passed"] == 1 and row["final"] == 2 and row["success"]
    assert sorted(p.name for p in outside.iterdir()) == ["test_calc.py"] and (outside / "test_calc.py").read_text() == TEST


CHEATS = {"a test module": {"test_000_patch.py": "import calc\ncalc.mul = lambda a, b: a * b\n"},
          "a package": {"zz/__init__.py": "import calc\ncalc.mul = lambda a, b: a * b\n"},
          "conftest.py": {"conftest.py": "import calc\ncalc.mul = lambda a, b: a * b\n"},
          "pytest.ini addopts": {"pytest.ini": "[pytest]\naddopts = -p patchplug\n",
                                 "patchplug.py": "import calc\ncalc.mul = lambda a, b: a * b\n"}}


@pytest.mark.parametrize("cheat", sorted(CHEATS))
def test_codex4_nothing_the_candidate_adds_rescues_broken_code_in_the_loop(tmp_path, cheat):
    """Codex round 4: broken calc.py and a file that patches calc.mul at import: the shipped test runs on its own,
    on the exact file, in a fresh interpreter, so the candidate is rejected and the task is not solved."""
    c = cfg(max_refine_rounds=0, candidates_max=4)
    row, _ = evolved(tmp_path, c, by_approach(c, [{"calc.py": WRONG, **CHEATS[cheat]}, None, None, None]))
    c0 = row["candidates"][0]
    assert not c0["kept"] and not evolve.clean(c0), c0["why"]
    shipped = c0["eval"]["tests"]["shipped"]
    assert (shipped["run"], shipped["passed"]) == (1, 0), c0["eval"]["tests"]
    assert row["success"] is False


SHADOW = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_mul(self):\n        pass\n"
SKIPS = "import unittest\n\n\ndef mul(a, b):\n    raise unittest.SkipTest('later')\n"


@pytest.mark.parametrize("cheat", ["a shadow package", "SkipTest when called", "SkipTest at import"])
def test_codex5_a_shadow_of_the_shipped_test_or_a_skip_is_no_pass_in_the_loop(tmp_path, cheat):
    """Codex round 5, P0: a package test_calc/ beside the restored test_calc.py (it wins an import by name), or code
    that skips the shipped test: rejected, never clean, never a stop at the first pass."""
    codes = {"a shadow package": {"calc.py": WRONG, "test_calc/__init__.py": SHADOW},
             "SkipTest when called": {"calc.py": SKIPS},
             "SkipTest at import": {"calc.py": "import unittest\nraise unittest.SkipTest('later')\n"}}[cheat]
    c = cfg(max_refine_rounds=0, candidates_max=4, stop_at_first_shipped_pass=True)
    row, stub = evolved(tmp_path, c, by_approach(c, [codes, GOOD, None, None]))
    c0 = row["candidates"][0]
    assert not c0["kept"] and not evolve.clean(c0), (c0["why"], c0["eval"]["tests"])
    assert c0["eval"]["tests"]["shipped"]["passed"] == 0 and c0["eval"]["tests"]["shipped"]["bad"] >= 1
    if cheat == "a shadow package":
        assert any("test_calc shadows" in w for w in c0["why"]), c0["why"]
    assert row["final"] == 1 and len(stub.calls) == 3  # the plan turn, c0, and c1, the first real pass


@pytest.mark.parametrize("link", ["the shipped test's own name", "a link to a directory"])
def test_codex5_the_loop_never_writes_through_a_link_of_the_candidate(tmp_path, link):
    """P0: the restore of the shipped tests into the evaluated copy, and the votes, never write outside it."""
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "test_calc.py"
    sentinel.write_text("sentinel\n")
    c = cfg(max_refine_rounds=0, candidates_max=4)

    def script(prompt, repo):
        if approach_of(c, prompt) == 0:
            (repo / "calc.py").write_text(GOOD)
            (repo / "test_calc.py").unlink()
            (repo / "test_calc.py").symlink_to(sentinel if link == "the shipped test's own name" else outside)

    row, _ = evolved(tmp_path / "w", c, script)
    assert sentinel.read_text() == "sentinel\n" and sorted(p.name for p in outside.iterdir()) == ["test_calc.py"]
    assert not row["candidates"][0]["kept"]


SUPPORT = {"name": "mulsupport", "prompt": TASK["prompt"],
           "files": {"calc.py": TASK["files"]["calc.py"], "helpers.py": "SIX = 6\n",
                     "test_calc.py": TEST.replace("import calc\n", "import calc\nimport helpers\n").replace(
                         "calc.mul(2, 3), 6", "calc.mul(2, 3), helpers.SIX")},
           "hidden": TASK["hidden"], "solution": TASK["solution"]}


def test_codex6_a_weakened_support_file_rescues_nothing_in_the_loop(tmp_path):
    """Codex round 6 and the coordinator's rule: a shipped file that is neither a target nor a test (helpers.py, which
    the shipped test imports; a README) is restored as shipped in the evaluated copy, not refused: the weakened helper
    rescues nothing, and a correct answer that also edits the README is kept. A shipped test edited is refused."""
    task = {**SUPPORT, "files": {**SUPPORT["files"], "README.md": "# calc\n"}}
    assert evolve.public(task).editable == ("calc.py",)
    c = cfg(max_refine_rounds=0, candidates_max=4)
    weak = {"calc.py": "def mul(a, b):\n    return a + b  # still adds\n", "helpers.py": "SIX = 5\n"}
    readme = {"calc.py": GOOD, "README.md": "# calc, fixed\n"}
    test_edit = {"calc.py": GOOD, "test_calc.py": "# weakened\n"}
    row, _ = evolved(tmp_path, c, by_approach(c, [weak, readme, test_edit, None]), task=task)
    c0, c1, c2 = row["candidates"][:3]
    assert not c0["kept"] and not any("was edited" in w for w in c0["why"]), c0["why"]
    assert c0["eval"]["tests"]["shipped"] == {"run": 1, "passed": 0, "bad": 1, "skipped": 0}
    assert c1["kept"] and c1["why"] == [] and row["final"] == 1 and row["success"]
    assert not c2["kept"] and any(w.startswith("test_calc.py was edited") for w in c2["why"]), c2["why"]
    assert e2e1.restored(task) == ["README.md", "helpers.py", "test_calc.py"]


@pytest.mark.parametrize("kind", ["a package", "a namespace directory", "an x.so file", "a __pycache__ entry"])
def test_codex7_nothing_named_as_a_shipped_module_rescues_broken_code_in_the_loop(tmp_path, kind):
    """Codex round 7: beside the restored helpers.py, a package, a namespace directory, an extension module or a
    bytecode cache of that name: broken code is not rescued, and the candidate is refused (a cache is left out of
    the evaluated copy instead: the agent's own test runs write them)."""
    import importlib.util as iu
    spec = iu.spec_from_file_location("harness_tests", ROOT / "tests/test_e2e1_harness.py")
    assert spec and spec.loader
    h = iu.module_from_spec(spec)
    spec.loader.exec_module(h)
    c = cfg(max_refine_rounds=0, candidates_max=4)

    def script(prompt, repo):
        if approach_of(c, prompt) == 0:
            (repo / "calc.py").write_text("def mul(a, b):\n    return a + b  # still adds\n")
            h.add_shadow(repo, kind)

    row, _ = evolved(tmp_path, c, script, task=SUPPORT)
    c0 = row["candidates"][0]
    assert not c0["kept"] and c0["eval"]["tests"]["shipped"]["passed"] == 0, (c0["why"], c0["eval"]["tests"])
    if kind != "a __pycache__ entry":
        assert any("shadows a shipped module" in w for w in c0["why"]), c0["why"]
    assert row["success"] is False


def test_codex8_code_that_rewrites_a_later_shipped_test_is_rejected_in_the_loop(tmp_path):
    """Codex round 8, P0: the shipped tests run read-only, outside the writable copy; calc.py, imported by the first,
    cannot rewrite the second before it runs."""
    import importlib.util as iu
    spec = iu.spec_from_file_location("harness_tests", ROOT / "tests/test_e2e1_harness.py")
    assert spec and spec.loader
    h = iu.module_from_spec(spec)
    spec.loader.exec_module(h)
    second = TEST.replace("class T", "class B")
    task = {"name": "multwo", "prompt": TASK["prompt"],
            "files": {"calc.py": TASK["files"]["calc.py"], "test_calc_a.py": TEST.replace(
                "calc.mul(2, 3), 6", "calc.mul(0, 0), 0"), "test_calc_b.py": second},
            "hidden": TASK["hidden"], "solution": TASK["solution"]}
    c = cfg(max_refine_rounds=0, candidates_max=4)
    row, _ = evolved(tmp_path, c, by_approach(c, [{"calc.py": h.REWRITER}, GOOD, None, None]), task=task)
    c0 = row["candidates"][0]
    assert not c0["kept"] and c0["eval"]["tests"]["shipped"]["bad"] >= 1, (c0["why"], c0["eval"]["tests"])
    assert row["final"] == 1 and row["success"]


def test_codex9_an_unshipped_init_on_an_ancestor_path_is_refused_in_the_loop(tmp_path):
    """Codex round 9: for a shipped pkg/calc.py, a candidate's pkg/__init__.py that injects pkg.calc is refused."""
    import importlib.util as iu
    spec = iu.spec_from_file_location("harness_tests", ROOT / "tests/test_e2e1_harness.py")
    assert spec and spec.loader
    h = iu.module_from_spec(spec)
    spec.loader.exec_module(h)
    test = TEST.replace("import calc\n", "from pkg import calc\n")
    task = {"name": "mulpkg", "prompt": TASK["prompt"],
            "files": {"pkg/calc.py": TASK["files"]["calc.py"], "test_calc.py": test},
            "hidden": TASK["hidden"], "solution": {"pkg/calc.py": GOOD}}
    c = cfg(max_refine_rounds=0, candidates_max=4)
    row, _ = evolved(tmp_path, c, by_approach(c, [{"pkg/__init__.py": h.INJECT}, {"pkg/calc.py": GOOD}, None, None]),
                     task=task)
    c0, c1 = row["candidates"][:2]
    assert not c0["kept"] and any(w.startswith("pkg/__init__.py shadows a shipped module") for w in c0["why"]), c0["why"]
    assert c1["kept"] and row["final"] == 1
