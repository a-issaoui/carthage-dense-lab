"""The code evolution loop and its baseline arm (research/n5/results/n36/evolve/evolve.py): CPU only, no server, no
claude, no model. A stub stands in for the agent session; the evaluator and the hidden-test step are the real boxed
ones (bubblewrap)."""
import dataclasses
import importlib.util
import json
import shutil
import sys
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

    def run(self, name, prompt, repo, timeout):
        call = {"name": name, "prompt": prompt, "repo": repo, "timeout": timeout, "t": self.clock.t}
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
    plan turn and 5 slots, so 4 candidates and one refinement round."""
    base = dict(budget_s=60.0, tokens_per_candidate=100.0, tokens_per_s=10.0, tokens_per_plan=100.0,
                eval_s_per_candidate=0.0, min_session_s=5.0)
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
    c = cfg()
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
    # both pass the shipped test and behave alike: the smaller diff wins; a candidate passes, so nothing is refined
    assert cands[0]["diff_lines"] > cands[1]["diff_lines"] == 2 and row["final"] == 1
    assert row["stop_reason"].startswith("a candidate passes every check")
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
    c = cfg()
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
    assert row["final"] == 4 and row["success"] and row["stop_reason"].startswith("a candidate passes every check")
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
    assert row["stop_reason"].startswith("a candidate passes every check")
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
    c = cfg()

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
    c = cfg()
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
    assert {f.name for f in dataclasses.fields(p)} == {"name", "prompt", "files"}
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
    assert back["format"] == "carthage-evolve/1" and back["task_order"] == ["mul"]
    with pytest.raises(SystemExit, match="refusing"):  # a substitution list that misses a path does not write
        evolve.write_record(record, tmp_path / "out" / "bad.json", [s for s in subs if s[1] != "<work>"],
                            [str(work)])
    assert not (tmp_path / "out" / "bad.json").exists()
