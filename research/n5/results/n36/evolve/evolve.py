#!/usr/bin/env python3
"""The code evolution loop (plan step T1.4) and its baseline arm: an orchestrator outside the inference engine, judged
by E2E-2's hidden tests exactly as the plain agent row is. The design, the controls and the predicted cost are in
README.md beside this file; every count and constant comes from config.json.

    python3 tools/measuring_lock.py run -- python3 research/n5/results/n36/evolve/evolve.py run --arm evolve|baseline \
        --engine llama30b --config research/n5/results/n36/evolve/config.json --work /tmp/DIR --out OUT.json
    python3 .../evolve.py run --arm evolve --engine fake --config ... --work /tmp/DIR --out OUT.json   # the dry run
    python3 .../evolve.py compare EVOLVE.json BASELINE.json     # may the two records be compared?

Per task, inside one wall-clock budget shared by both arms (Budget): the untouched tree is evaluated flaky_runs times
(a shipped test with unstable results is excluded and recorded); a plan turn asks for N distinct plans (the fixed
approach list fills what it does not give); one session of the existing harness's boxed agent (e2e1.run_task: Claude
Code --bare against the local server) per plan leaves a candidate tree; the evaluator (boxed too) byte-compiles it,
lints it and runs the tests the task ships and the tests the agent wrote. Proof (compile, lint, shipped tests) rejects;
a model-written test is a vote, counted only if it fails on the untouched tree, and never rejects; candidates are
ranked by proof, then votes, then agreement between distinct trees that behave alike, then diff size: tool outputs
only. At most max_refine_rounds rounds refine a candidate, and only one with a concrete failure to feed back. Decoding
is exact greedy: candidates differ only by the plan text in their prompt, and a (tree, prompt) pair is never run twice.

The hidden tests never enter the loop: run_loop receives a PublicTask (name, prompt, files); they are written by
e2e1.check_hidden into copies under <work>/score/ after the last task's loop has ended.
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[5]
E2E1_PY = ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py"


def _load(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


e2e1 = _load(E2E1_PY)  # the existing harness: the box, the agent session, the repository, the hidden-test step, the score


# ---------------------------------------------------------------- the config, the plan, the budget

@dataclass(frozen=True)
class Config:
    sha256: str
    frozen: bool
    budget_s: float
    tokens_per_candidate: float
    tokens_per_s: float
    tokens_per_plan: float
    eval_s_per_candidate: float
    max_refine_rounds: int
    candidates_min: int
    candidates_max: int
    flaky_runs: int
    min_session_s: float
    eval_timeout_s: float
    feedback_chars: int
    lint_select: str
    leak_line_min_chars: int
    approaches: tuple[tuple[str, str], ...]
    plan_prompt: str
    refine_failing: str
    refine_passing: str


SECTIONS = {"budget": ("s_per_task",),
            "measured": ("tokens_per_candidate", "tokens_per_s", "tokens_per_plan", "eval_s_per_candidate"),
            "constants": ("max_refine_rounds", "candidates_min", "candidates_max", "flaky_runs", "min_session_s",
                          "eval_timeout_s", "feedback_chars", "lint_select", "leak_line_min_chars")}
WHOLE = ("max_refine_rounds", "candidates_min", "candidates_max", "flaky_runs", "feedback_chars", "leak_line_min_chars")


def parse_config(text: str) -> Config:
    """Every figure is an entry {"value", "why"}: one without its reason, an unknown one or one out of range is refused."""
    raw = json.loads(text)
    v: dict[str, Any] = {}
    for section, keys in SECTIONS.items():
        unknown = set(raw[section]) - set(keys)
        if unknown:
            raise ValueError(f"config: unknown {section} entries {sorted(unknown)}")
        for key in keys:
            entry = raw[section][key]
            if not str(entry.get("why", "")).strip():
                raise ValueError(f"config: {section}.{key} has no why")
            x = v[key] = entry["value"]
            if key == "lint_select":
                continue
            least = 0 if key == "max_refine_rounds" else 1 if key in WHOLE else 0
            if isinstance(x, bool) or not isinstance(x, int if key in WHOLE else (int, float)) or x < least or \
                    (x == 0 and key != "max_refine_rounds"):
                raise ValueError(f"config: {section}.{key} is out of range: {x!r}")
    if v["candidates_min"] > v["candidates_max"]:
        raise ValueError("config: candidates_min is above candidates_max")
    if v["flaky_runs"] < 2:
        raise ValueError("config: flaky_runs below 2 cannot show an unstable test")
    approaches = tuple((a["name"], a["text"]) for a in raw["approaches"])
    if not approaches or len({n for n, _ in approaches}) != len(approaches) or \
            len({t for _, t in approaches}) != len(approaches) or not all(n and t for n, t in approaches):
        raise ValueError("config: at least one approach, each with its own name and its own text")
    p = raw["prompts"]
    if "{n}" not in p["plan"] or "PLAN" not in p["plan"]:
        raise ValueError("config: prompts.plan must ask for {n} lines of the form 'PLAN k: ...'")
    if not p["refine_failing"] or not p["refine_passing"] or p["refine_failing"] == p["refine_passing"]:
        raise ValueError("config: prompts.refine_failing and prompts.refine_passing must be two texts")
    return Config(sha256=hashlib.sha256(text.encode()).hexdigest(), frozen=raw["frozen"] is True,
                  budget_s=float(v["s_per_task"]), tokens_per_candidate=float(v["tokens_per_candidate"]),
                  tokens_per_s=float(v["tokens_per_s"]), tokens_per_plan=float(v["tokens_per_plan"]),
                  eval_s_per_candidate=float(v["eval_s_per_candidate"]), max_refine_rounds=v["max_refine_rounds"],
                  candidates_min=v["candidates_min"], candidates_max=v["candidates_max"], flaky_runs=v["flaky_runs"],
                  min_session_s=float(v["min_session_s"]), eval_timeout_s=float(v["eval_timeout_s"]),
                  feedback_chars=v["feedback_chars"], lint_select=str(v["lint_select"]),
                  leak_line_min_chars=v["leak_line_min_chars"], approaches=approaches, plan_prompt=p["plan"],
                  refine_failing=p["refine_failing"], refine_passing=p["refine_passing"])


def load_config(path: Path) -> Config:
    return parse_config(path.read_text())


def require_frozen(cfg: Config, engine: str) -> None:
    """A row on a real model runs on a frozen config only (the fake engine's dry run needs none)."""
    if engine != "fake" and not cfg.frozen:
        raise SystemExit("the config is not frozen: set \"frozen\": true once its figures are final (before the first "
                         "real run), then both arms run on that file")


@dataclass(frozen=True)
class Arm:
    name: str
    approaches: tuple[tuple[str, str], ...]  # generation 0 when no plan turn gives its own: (name, text for the prompt)
    select_best: bool  # answer with the best-ranked candidate (evolve) or the latest finished attempt (baseline)
    slice: bool  # a session's limit: its slice of the budget (evolve) or all that is left (baseline)
    plans: bool  # a first turn asks the model for the distinct approaches
    refine_rounds: int | None  # refinement rounds at most; None: further attempts until the budget is spent


def arm_of(name: str, cfg: Config) -> Arm:
    if name == "evolve":
        return Arm("evolve", cfg.approaches, True, True, True, cfg.max_refine_rounds)
    if name == "baseline":  # the plain agent: its first attempt is the plain row's prompt, byte for byte
        return Arm("baseline", (("plain", ""),), False, False, False, None)
    raise ValueError(f"unknown arm {name!r}")


@dataclass(frozen=True)
class Plan:
    slots: int  # sessions the budget pays for at the measured cost of one candidate
    candidates: int  # generation 0: one candidate per approach
    refine_rounds: int
    s_per_candidate: float
    plan_s: float


def plan(cfg: Config, arm: Arm) -> Plan:
    """Candidate and round counts are derived, never set: the budget (less the plan turn) over one candidate's
    measured cost gives the slots; breadth first, so all of them but the refinement rounds are distinct candidates,
    held inside the config's range. The baseline's slots are one plain attempt and its further attempts."""
    evals = 2 if arm.select_best else 1  # a candidate's own evaluation, and its cross-run on the model-written tests
    s = cfg.tokens_per_candidate / cfg.tokens_per_s + evals * cfg.eval_s_per_candidate
    plan_s = cfg.tokens_per_plan / cfg.tokens_per_s if arm.plans else 0.0
    slots = max(1, int((cfg.budget_s - plan_s) // s))
    if arm.refine_rounds is None:
        return Plan(slots, 1, slots - 1, round(s, 3), 0.0)
    n = min(cfg.candidates_max, max(cfg.candidates_min, slots - arm.refine_rounds))
    return Plan(slots, n, arm.refine_rounds, round(s, 3), round(plan_s, 3))


class Budget:
    """One task's wall-clock budget: the one account both arms draw every session and every evaluation from."""

    def __init__(self, total_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.total, self.clock, self.t0 = total_s, clock, clock()

    def spent(self) -> float:
        return self.clock() - self.t0

    def left(self) -> float:
        return max(0.0, self.total - self.spent())

    def share(self, slots_left: int, floor_s: float = 0.0, held_s: float = 0.0) -> float:
        """One session's limit: an even share of what is left (less held_s, kept for later evaluations) for each slot
        still planned, at least floor_s (the measured cost of one: a budget too short for the plan runs fewer
        sessions, not shorter ones), never more than is left."""
        left = max(0.0, self.left() - held_s)
        return min(left, max(left / max(1, slots_left), floor_s))


# ---------------------------------------------------------------- what the loop may see of a task

@dataclass(frozen=True)
class PublicTask:
    name: str
    prompt: str
    files: Mapping[str, str]


def public(task: dict) -> PublicTask:
    """The task without its hidden tests and its solution: all the loop is ever given."""
    return PublicTask(task["name"], task["prompt"], dict(task["files"]))


def hidden_needles(tasks: list[dict], min_line_chars: int, strict: bool) -> list[bytes]:
    """What must never be seen in a loop directory or a prompt: every hidden test file, whole; strict (the unit
    tests, where no model writes anything): also each line of one that no task shows anywhere else."""
    texts = [v for t in tasks for v in t["hidden"].values() if v is not None]
    needles = {v.encode() for v in texts}
    if strict:
        shown = "\n".join([x for t in tasks for x in [t["prompt"], *t["files"].values(), *t["solution"].values()]])
        for v in texts:
            needles |= {ln.strip().encode() for ln in v.splitlines()
                        if len(ln.strip()) >= min_line_chars and ln.strip() not in shown}
    return sorted(needles)


def hidden_leaks(root: Path, tasks: list[dict], min_line_chars: int, strict: bool) -> list[str]:
    """Every path under root that carries a hidden test's file name or content ('<relative path>: <which>')."""
    names = {k for t in tasks for k, v in t["hidden"].items() if v is not None}
    needles = hidden_needles(tasks, min_line_chars, strict)
    found = []
    for p in sorted(root.rglob("*")) if root.exists() else []:
        rel = p.relative_to(root)
        if p.name in names or p.name.startswith("test_hidden_"):
            found.append(f"{rel}: a hidden test's file name")
        elif p.is_file() and not p.is_symlink():
            data = p.read_bytes()
            if any(n in data for n in needles):
                found.append(f"{rel}: a hidden test's content")
    return found


def hidden_from_box(path: Path) -> bool:
    """Is the path under one of the roots every box replaces by an empty mount (e2e1.HIDDEN)? The rest of the host is
    readable in a box."""
    p = path.resolve()
    return any(p != h and p.is_relative_to(h) for h in e2e1.HIDDEN)


def check_layout(work: Path, suite_file: Path) -> None:
    """The task set (hidden tests and solutions, in clear) and the work directory (the other candidates, the
    evaluator's copies, the scoring copies) must be invisible in the agent's box."""
    if not hidden_from_box(suite_file):
        raise SystemExit(f"{suite_file.name} is readable in the agent's box: this checkout must be under one of "
                         f"{sorted(map(str, e2e1.HIDDEN))}")
    if not hidden_from_box(work):
        raise SystemExit(f"the work directory must be under one of {sorted(map(str, e2e1.HIDDEN))}: elsewhere every "
                         "box could read it")


# ---------------------------------------------------------------- trees and diffs

SKIP = (".git", "__pycache__")


def read_tree(repo: Path) -> dict[str, bytes]:
    """The working tree: every regular file but git's and the bytecode caches; a symlink is its target's name."""
    out = {}
    for p in sorted(repo.rglob("*")):
        rel = p.relative_to(repo)
        if set(SKIP) & set(rel.parts):
            continue
        if p.is_symlink():
            out[str(rel)] = b"<symlink> " + os.readlink(p).encode()
        elif p.is_file():
            out[str(rel)] = p.read_bytes()
    return out


def tree_sha256(tree: Mapping[str, bytes]) -> str:
    h = hashlib.sha256()
    for name in sorted(tree):
        h.update(f"{name}\0{len(tree[name])}\0".encode() + tree[name])
    return h.hexdigest()


def diff_of(a: Mapping[str, bytes], b: Mapping[str, bytes]) -> tuple[str, int]:
    """The unified diff a -> b and its size: lines added + lines removed."""
    out, size = [], 0
    for name in sorted(set(a) | set(b)):
        if a.get(name) == b.get(name):
            continue
        x = a.get(name, b"").decode("utf-8", "replace").splitlines(keepends=True)
        y = b.get(name, b"").decode("utf-8", "replace").splitlines(keepends=True)
        out += [ln if ln.endswith("\n") else ln + "\n" for ln in
                difflib.unified_diff(x, y, f"a/{name}" if name in a else "/dev/null", f"b/{name}" if name in b else "/dev/null")]
        size += sum((i2 - i1) + (j2 - j1) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, False).get_opcodes()
                    if tag != "equal")
    return "".join(out), size


# ---------------------------------------------------------------- the evaluator (boxed: it runs the candidate's code)

# Runs in the evaluated copy. Line 1 of stdout: the files that do not byte-compile (compile() only, nothing is run
# and no .pyc is written). Last line: "<nonce> <[module, test id, status] per test>", the nonce read from stdin only
# after the run, as e2e1.HIDDEN_RUNNER does: code that ends the interpreter early leaves no such line.
EVAL_RUNNER = r'''import json, pathlib, re, sys, unittest
bad = []
for p in sorted(pathlib.Path(".").rglob("*.py")):
    if p.is_file():
        try:
            compile(p.read_bytes(), str(p), "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as e:
            bad.append([str(p), f"{type(e).__name__}: {e}"])
print(json.dumps({"compile_errors": bad}), flush=True)
out = {}
if not bad:
    def flat(s):
        for t in s:
            if isinstance(t, unittest.TestSuite):
                yield from flat(t)
            else:
                yield t
    def module(t):
        if type(t).__name__ == "_FailedTest":
            return t._testMethodName
        if isinstance(t, unittest.TestCase):
            return type(t).__module__
        m = re.search(r"\(([\w.]+)\)", str(t))  # a setUpClass / setUpModule error: "setUpClass (module.Class)"
        return m.group(1).rsplit(".", 1)[0] if m and "." in m.group(1) else m.group(1) if m else "?"
    def mark(t, status):
        out[t.id()] = [module(t), status]
    suite = unittest.defaultTestLoader.discover(".", pattern="test*.py")
    tests = list(flat(suite))
    r = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(suite)
    for t in tests:
        mark(t, "pass")
    for t, _ in r.skipped:
        mark(t, "skip")
    for t in [x for x, _ in r.failures] + list(r.unexpectedSuccesses):
        mark(t, "fail")
    for t, _ in r.errors:
        mark(t, "error")
print(sys.stdin.readline().strip(), json.dumps(out), flush=True)
'''
RUFF_IN_BOX = "/tmp/evolve-ruff"  # where the host's ruff is bound in the lint box (its own path may be under /home)
READ_CAP = 1 << 20  # bytes of an evaluator log read back: the verdict is in its first and last lines
VOTE = "test_vote_"  # the name a model-written test file has in a cross-run: <VOTE><sha of its content>.py


def find_ruff() -> Path | None:
    r = shutil.which("ruff")
    return Path(os.path.realpath(r)) if r else None


def stable(text: str) -> str:
    """Evaluator output as a prompt may carry it: no run time and no address, so the same tree gives the same text
    (and, decoding being greedy, the same refinement)."""
    return re.sub(r"0x[0-9a-fA-F]+", "0x?", re.sub(r"(Ran \d+ tests?) in [0-9.]+s", r"\1", text))


def _ends(path: Path) -> tuple[str, str]:
    with path.open("rb") as f:
        head = f.read(READ_CAP)
        size = f.seek(0, os.SEEK_END)
        f.seek(max(0, size - READ_CAP))
        tail = f.read()
    return head.decode("utf-8", "replace"), tail.decode("utf-8", "replace")


def lint(dest: Path, cfg: Config, ruff: Path | None) -> dict:
    if ruff is None:
        return {"tool": None, "errors": 0, "messages": [], "note": "no ruff on this host: byte-compile only"}
    cmd = [*e2e1.box([], [dest]), "--ro-bind", str(ruff), RUFF_IN_BOX, RUFF_IN_BOX, "check", "--isolated", "--no-cache",
           "--select", cfg.lint_select, "--output-format", "json", "."]
    try:
        r = subprocess.run(cmd, cwd=dest, capture_output=True, text=True, errors="replace", timeout=cfg.eval_timeout_s)
        rows = json.loads(r.stdout) if r.returncode in (0, 1) else None
    except (subprocess.TimeoutExpired, ValueError):
        rows = None
    if not isinstance(rows, list):
        return {"tool": "ruff", "errors": 0, "messages": [], "note": "ruff gave no result: byte-compile only"}
    msgs = [f"{os.path.relpath(x['filename'], dest)}:{x['location']['row']}:{x['location']['column']} "
            f"{x.get('code') or 'syntax'} {x['message']}" for x in rows]
    return {"tool": "ruff", "select": cfg.lint_select, "errors": len(msgs), "messages": sorted(msgs)}


def evaluate(repo: Path, dest: Path, shipped: frozenset[str], cfg: Config, ruff: Path | None,
             extra: Mapping[str, bytes] | None = None, exclude: frozenset[str] = frozenset()) -> dict:
    """Byte-compile, lint and test a copy of repo's working tree at dest (kept, with the run's logs beside it): the
    candidate itself is not touched. shipped: the test files the task came with; any other test module is the model's.
    extra: files added to the copy (the model-written tests of a cross-run). exclude: test ids left out of every
    count (the unstable ones)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(repo, dest, symlinks=True, ignore=shutil.ignore_patterns(*SKIP))
    for name, data in (extra or {}).items():
        (dest / name).write_bytes(data)
    out_log, err_log = dest.with_name(dest.name + ".out"), dest.with_name(dest.name + ".err")
    nonce, t0, timed_out, rc = os.urandom(16).hex(), time.monotonic(), False, None
    cmd = [*e2e1.box([dest], [Path(sys.base_prefix), Path(sys.prefix)]), sys.executable, "-I", "-B", "-c", EVAL_RUNNER]
    with out_log.open("wb") as fo, err_log.open("wb") as fe:
        try:
            rc = subprocess.run(cmd, cwd=dest, stdout=fo, stderr=fe, input=(nonce + "\n").encode(),
                                timeout=cfg.eval_timeout_s).returncode
        except subprocess.TimeoutExpired:
            timed_out = True
    head, tail = _ends(out_log)
    try:
        compile_errors = json.loads(head.splitlines()[0])["compile_errors"]
    except (IndexError, ValueError, KeyError, TypeError):
        compile_errors = [["?", "the byte-compile step gave no result"]]
    last = (tail.strip().splitlines() or [""])[-1]
    finished = last.startswith(nonce + " ")
    try:
        ran = json.loads(last[len(nonce) + 1:]) if finished else {}
    except ValueError:
        ran, finished = {}, False
    groups = {k: {"run": 0, "passed": 0, "bad": 0, "skipped": 0} for k in ("shipped", "written")}
    results = {}
    for tid, (mod, status) in sorted(ran.items()):
        if tid in exclude:
            continue
        group = "shipped" if mod.replace(".", "/") + ".py" in shipped else "written"
        results[tid] = [group, status]
        g = groups[group]
        g["run"] += 1
        g["passed" if status == "pass" else "skipped" if status == "skip" else "bad"] += 1
    text = stable(_ends(err_log)[1].replace(str(dest) + "/", "").replace(str(dest), "."))
    return {"compile_errors": compile_errors, "finished": finished, "timeout": timed_out, "rc": rc,
            "tests": {**groups, "results": results, "excluded": sorted(set(ran) & exclude)}, "lint": lint(dest, cfg, ruff),
            "output": text[-cfg.feedback_chars:], "output_chars": len(text), "wall_s": round(time.monotonic() - t0, 2)}


def unstable(runs: list[dict]) -> list[str]:
    """The test ids whose result is not the same in every run of one tree."""
    seen = [{tid: status for tid, (_, status) in ev["tests"]["results"].items()} for ev in runs]
    return sorted(tid for tid in set().union(*seen) if len({s.get(tid) for s in seen}) > 1)


def evaluator_class(ev: dict, votes: dict | None = None) -> str:
    """What judged a tree: the task's own tests, tests the model wrote, or neither."""
    if ev["tests"]["shipped"]["run"]:
        return "visible tests"
    if ev["tests"]["written"]["run"] or (votes or {}).get("valid"):
        return "model-written tests"
    return "byte-compile and lint only"


def verdict(ev: dict, base_lint_errors: int, diff_lines: int, session_timeout: bool) -> tuple[bool, list[str]]:
    """Kept or rejected, and why, by what counts as proof: the byte-compile, the lint, the task's own tests. A test
    the model wrote is a vote in the ranking (cross_votes), never a reason to reject."""
    if diff_lines == 0:
        return False, ["no change to the task's files"]
    why = []
    if session_timeout:
        why.append("the session did not finish within its time")
    if ev["compile_errors"]:
        why.append(f"byte-compile: {len(ev['compile_errors'])} file(s) do not compile")
    elif ev["timeout"]:
        why.append("tests: no result within the evaluator's limit")
    elif not ev["finished"]:
        why.append("tests: the run did not finish")
    t = ev["tests"]["shipped"]
    if t["bad"]:
        why.append(f"tests: {t['bad']} of the task's {t['run']} not passed")
    if ev["lint"]["errors"] > base_lint_errors:
        why.append(f"lint: {ev['lint']['errors']} findings, {base_lint_errors} in the original tree")
    return not why, why


def clean(c: dict) -> bool:
    """Kept, and no test of its own writing fails either: nothing to feed back."""
    return c["kept"] and not c["eval"]["tests"]["written"]["bad"]


def concrete(c: dict, base_lint_errors: int) -> bool:
    """Is there a compiler, lint or test failure in the candidate's evaluation that a refinement prompt can carry?"""
    ev, t = c["eval"], c["eval"]["tests"]
    return bool(ev["compile_errors"] or not ev["finished"] or t["shipped"]["bad"] or t["written"]["bad"]
                or ev["lint"]["errors"] > base_lint_errors)


NO_VOTES: dict = {"valid": 0, "passed": 0, "results": {}}


def rank_key(c: dict) -> tuple:
    """The order of trust: byte-compile and lint and the task's own tests (kept), the task's tests passed, the votes
    of the model-written tests, the agreement between candidates, then the smaller diff and the earlier candidate.
    Among the rejected: a tree that ran before one left unchanged before one that did not compile or finish."""
    ev, t = c["eval"], c["eval"]["tests"]["shipped"]
    broken = bool(ev["compile_errors"]) or not ev["finished"] or c["session"]["timeout"]
    return (not c["kept"], 2 if broken else 1 if c["diff_lines"] == 0 else 0, -t["passed"], t["bad"],
            -c.get("votes", NO_VOTES)["passed"], -c.get("agreement", 0), c["diff_lines"], c["index"])


def feedback(ev: dict) -> str:
    """The evaluator's output as the next prompt carries it."""
    t, n = ev["tests"], len(ev["compile_errors"])
    lines = ["byte-compile: ok" if not n else "byte-compile: " + "; ".join(f"{f}: {m}" for f, m in ev["compile_errors"])]
    if ev["lint"]["tool"]:
        lines.append(f"lint ({ev['lint']['tool']}): {ev['lint']['errors']} findings" + "".join(f"\n  {m}" for m in ev["lint"]["messages"]))
    if ev["timeout"]:
        lines.append("tests: no result within the time limit")
    elif not n and not ev["finished"]:
        lines.append("tests: the run ended before it reported (the code exited the interpreter)")
    elif not n:
        run, bad = t["shipped"]["run"] + t["written"]["run"], t["shipped"]["bad"] + t["written"]["bad"]
        lines.append(f"tests (python3 -m unittest): {run} run, {bad} not passed")
    return "\n".join(lines) + ("\n\n" + ev["output"].strip() if ev["output"].strip() else "")


# ---------------------------------------------------------------- the votes and the agreement between candidates

def cross_votes(cands: list[dict], repos: list[Path], base: Path, original: Mapping[str, bytes], shipped: frozenset[str],
                cfg: Config, evals: Path, exclude: frozenset[str]) -> dict:
    """Every test file a candidate wrote, run on the untouched tree and on every candidate (one boxed run per distinct
    tree). A test counts only if it does not pass on the untouched tree, and then as a vote: it sets c["votes"] and
    the ranking, never a rejection. Returns what was pooled and each test's status."""
    pool: dict[str, bytes] = {}
    files: dict[str, list] = {}
    for c, repo in zip(cands, repos, strict=True):
        for name, data in read_tree(repo).items():
            if re.fullmatch(r"test.*\.py", Path(name).name) and name not in original and not (repo / name).is_symlink():
                vote = f"{VOTE}{hashlib.sha256(data).hexdigest()[:12]}.py"
                pool[vote] = data
                files.setdefault(vote, []).append([c["index"], name])
    for c in cands:
        c["votes"] = dict(NO_VOTES)
    if not pool:
        return {"files": {}, "tests": {}, "note": "no candidate wrote a test"}

    def votes_of(ev: dict) -> dict[str, str]:
        return {tid: status for tid, (_, status) in ev["tests"]["results"].items() if tid.startswith(VOTE)}

    ev0 = evaluate(base, evals / "votes_base", shipped, cfg, None, pool, exclude)
    on_original = votes_of(ev0) if ev0["finished"] else {}
    valid = sorted(tid for tid, status in on_original.items() if status in ("fail", "error"))
    tests = {tid: {"original": status, "status": "a vote" if tid in valid else "not counted: it does not fail on the "
                   "untouched tree"} for tid, status in sorted(on_original.items())}
    out = {"files": files, "tests": tests, "wall_s": ev0["wall_s"]}
    if not ev0["finished"]:
        return {**out, "note": "the cross-run on the untouched tree did not finish: no vote counted"}
    by_tree: dict[str, dict] = {}
    for c, repo in zip(cands, repos, strict=True):
        if not valid or c["eval"]["compile_errors"] or not c["eval"]["finished"]:
            continue
        if c["tree_sha256"] not in by_tree:
            ev = evaluate(repo, evals / f"votes_c{c['index']}", shipped, cfg, None, pool, exclude)
            got = votes_of(ev) if ev["finished"] else {}
            by_tree[c["tree_sha256"]] = {"valid": len(valid), "passed": sum(got.get(t) == "pass" for t in valid),
                                         "results": {t: got.get(t, "no result") for t in valid}, "run_on": c["index"]}
            out["wall_s"] = round(out["wall_s"] + ev["wall_s"], 2)
        c["votes"] = by_tree[c["tree_sha256"]]
    return out


def behaviour_of(c: dict) -> str:
    """What the tools saw of a candidate, whatever its text: compiles, finished, lint findings, the result of each
    of the task's tests and of each counted model-written test."""
    ev = c["eval"]
    own = sorted((tid, status) for tid, (group, status) in ev["tests"]["results"].items() if group == "shipped")
    return _sha(json.dumps([bool(ev["compile_errors"]), ev["finished"], ev["lint"]["errors"], own,
                            sorted(c.get("votes", NO_VOTES)["results"].items())]))


def agree(cands: list[dict]) -> None:
    """c["agreement"]: the number of distinct trees that behave as c does."""
    for c in cands:
        c["behaviour_sha256"] = behaviour_of(c)
    for c in cands:
        c["agreement"] = len({x["tree_sha256"] for x in cands if x["behaviour_sha256"] == c["behaviour_sha256"]})


# ---------------------------------------------------------------- the loop

class Sessions(Protocol):
    def run(self, name: str, prompt: str, repo: Path, timeout: float) -> dict:
        """One agent session in repo (edited in place): the row e2e1.run_task returns."""
        ...


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def refine_prompt(task: PublicTask, parent: dict, cfg: Config) -> str:
    return f"{task.prompt}\n\n{cfg.refine_passing if clean(parent) else cfg.refine_failing}\n\n{feedback(parent['eval'])}"


PLAN_LINE = re.compile(r"^\W*PLAN\s*\d+\s*[:.)\-]\s*(\S.*)$", re.IGNORECASE | re.MULTILINE)


def parse_plans(text: str, n: int) -> list[str]:
    """The 'PLAN k: ...' lines of the plan turn's answer, each plan once, n at most."""
    out, seen = [], set()
    for m in PLAN_LINE.finditer(text):
        plan_text = " ".join(m.group(1).split()).strip("*` ")
        key = re.sub(r"\W+", " ", plan_text.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append(plan_text)
    return out[:n]


def _session(s: dict) -> dict:
    turns = s.get("turns") or []
    return {"timeout": bool(s.get("timeout")), "rc": s.get("rc"), "turns": len(turns), "claude": s.get("claude") or {},
            "claude_stderr": s.get("claude_stderr", ""), "outside_connects": s.get("outside_connects") or [],
            "strace_present": s.get("strace_present", True)}


def _tokens(turns: list[dict]) -> dict[str, int]:
    return {"output": sum(t.get("output_tokens") or 0 for t in turns), "prompt": sum(t.get("prompt_tokens") or 0 for t in turns)}


def run_loop(task: PublicTask, arm: Arm, cfg: Config, sessions: Sessions, work: Path,
             clock: Callable[[], float] = time.monotonic, ruff: Path | None = None) -> tuple[dict, Path | None]:
    """One task in one arm: its record and the directory of its final tree (None: no candidate). Everything it
    writes stays: <work>/cand/<task>/c<i> (the candidate as the session left it) and <work>/eval/<task>/ (the
    evaluated copies and their logs). An error ends the task where it is; nothing is retried."""
    pl = plan(cfg, arm)
    row: dict[str, Any] = {"name": task.name, "arm": arm.name, "prompt": task.prompt,
                           "plan": {**dataclasses.asdict(pl), "budget_s": cfg.budget_s}, "plan_turn": None,
                           "candidates": [], "turns": [], "sessions": 0, "stop_reason": "", "final": None,
                           "timeout": False, "outside_connects": [], "strace_present": True, "first_kept_s": None,
                           "base_eval": None, "flaky_tests": [], "votes": None}
    budget = Budget(cfg.budget_s, clock)
    repos: list[Path] = []
    cands: list[dict] = row["candidates"]
    try:
        _loop(task, arm, cfg, sessions, work, ruff, pl, budget, row, repos)
    except Exception:  # the task stays in the output as a failure with what it had done; the run goes on
        row["error"], row["stop_reason"] = traceback.format_exc(), "error"
    final = None
    if cands and "error" not in row:
        done = [c for c in cands if not c["session"]["timeout"]]
        final = min(cands, key=rank_key) if arm.select_best else (done or cands)[-1]
        row["final"], row["timeout"] = final["index"], final["session"]["timeout"]
    row.update(candidate_count=len(cands), generations=1 + max((c["generation"] for c in cands), default=-1),
               distinct_diffs=len({c["diff_sha256"] for c in cands if c["diff_lines"]}),
               distinct_trees=len({c["tree_sha256"] for c in cands}),
               distinct_behaviours=len({c["behaviour_sha256"] for c in cands if "behaviour_sha256" in c}),
               tokens=_tokens(row["turns"]), wall_s=round(budget.spent(), 1),
               evaluator_class=evaluator_class(final["eval"], final.get("votes")) if final else None)
    return row, repos[final["index"]] if final else None


def _loop(task: PublicTask, arm: Arm, cfg: Config, sessions: Sessions, work: Path, ruff: Path | None, pl: Plan,
          budget: Budget, row: dict, repos: list[Path]) -> None:
    cands: list[dict] = row["candidates"]
    original = {k: v.encode() for k, v in task.files.items()}
    shipped = frozenset(n for n in task.files if re.fullmatch(r"test.*\.py", Path(n).name))
    evals = work / "eval" / task.name
    base = work / "cand" / task.name / "base"  # the task's repository, one commit: copied for every candidate
    e2e1.make_repo(base, dict(task.files))
    # the flakiness guard: the untouched tree, evaluated more than once; a test whose result moves judges nothing
    runs = [evaluate(base, evals / ("base" if i == 0 else f"base_{i + 1}"), shipped, cfg, ruff)
            for i in range(cfg.flaky_runs)]
    row["base_eval"], row["flaky_tests"] = runs[0], unstable(runs)
    exclude = frozenset(row["flaky_tests"])
    base_lint = runs[0]["lint"]["errors"]
    started: set[tuple[str, str]] = set()  # (tree, prompt) pairs already run: greedy decoding would repeat them

    def session(name: str, prompt: str, repo: Path, timeout: float) -> tuple[dict, float]:
        t0 = budget.spent()
        s = sessions.run(f"{task.name}_{name}", prompt, repo, timeout)
        row["sessions"] += 1
        row["turns"] += s.get("turns") or []
        row["outside_connects"] += s.get("outside_connects") or []
        row["strace_present"] = row["strace_present"] and s.get("strace_present", True)
        return s, budget.spent() - t0

    def launch(generation: int, parent: dict | None, approach: str, prompt: str) -> dict:
        index = len(cands)
        repo = work / "cand" / task.name / f"c{index}"
        shutil.copytree(repos[parent["index"]] if parent else base, repo, symlinks=True)
        before = read_tree(repo)
        started.add((tree_sha256(before), _sha(prompt)))
        timeout = budget.share(pl.candidates - index, pl.s_per_candidate, held()) if arm.slice else budget.left()
        s, wall = session(f"c{index}", prompt, repo, timeout)
        tree = read_tree(repo)
        diff, size = diff_of(original, tree)
        ev = evaluate(repo, evals / f"c{index}", shipped, cfg, ruff, None, exclude)
        kept, why = verdict(ev, base_lint, size, bool(s.get("timeout")))
        c = {"index": index, "generation": generation, "parent": parent["index"] if parent else None,
             "approach": approach, "prompt": prompt, "prompt_sha256": _sha(prompt),
             "parent_tree_sha256": tree_sha256(before), "tree_sha256": tree_sha256(tree),
             "step_changed": tree != before, "diff": diff, "diff_sha256": _sha(diff), "diff_lines": size,
             "timeout_s": round(timeout, 1), "wall_s": round(wall, 1), "tokens": _tokens(s.get("turns") or []),
             "session": _session(s), "eval": ev, "kept": kept, "why": why}
        repos.append(repo)
        cands.append(c)
        if kept and row["first_kept_s"] is None:
            row["first_kept_s"] = round(budget.spent(), 1)
        return c

    def halted() -> bool:
        if row["outside_connects"] or not row["strace_present"]:
            row["stop_reason"] = "a session connected outside loopback"
        elif budget.share(1, held_s=held()) < cfg.min_session_s:
            row["stop_reason"] = "budget spent"
        return bool(row["stop_reason"])

    def held() -> float:
        """The time the evolve arm keeps back from its sessions for its cross-runs (one per candidate and the base)."""
        return cfg.eval_s_per_candidate * (len(cands) + 2) if arm.select_best else 0.0

    try:
        _sessions(task, arm, cfg, pl, work, base, original, base_lint, started, cands, row, session, launch, halted, held, budget)
    finally:
        if arm.select_best and cands:
            row["votes"] = cross_votes(cands, repos, base, original, shipped, cfg, evals, exclude)
        agree(cands)


def _sessions(task: PublicTask, arm: Arm, cfg: Config, pl: Plan, work: Path, base: Path, original: Mapping[str, bytes],
              base_lint: int, started: set[tuple[str, str]], cands: list[dict], row: dict, session: Callable,
              launch: Callable, halted: Callable[[], bool], held: Callable[[], float], budget: Budget) -> None:
    approaches = list(arm.approaches)
    if arm.plans and not halted():  # diversity by idea: the model names the approaches, the fixed list is the fallback
        repo = work / "cand" / task.name / "plan"
        shutil.copytree(base, repo, symlinks=True)
        prompt = f"{task.prompt}\n\n{cfg.plan_prompt.replace('{n}', str(pl.candidates))}"
        timeout = budget.share(pl.candidates + 1, pl.plan_s, held())
        s, wall = session("plan", prompt, repo, timeout)
        answer = str((s.get("claude") or {}).get("result", ""))
        plans = [] if s.get("timeout") else parse_plans(answer, pl.candidates)
        texts = set(plans)
        fill = [a for a in arm.approaches if a[1] not in texts][:pl.candidates - len(plans)]
        approaches = [(f"plan {i + 1}", text) for i, text in enumerate(plans)] + fill
        source = "the model's plans" if len(plans) == pl.candidates else \
            f"{len(plans)} distinct plan(s) of the {pl.candidates} asked for" + \
            (" (the plan turn timed out)" if s.get("timeout") else "") + f": {len(fill)} from the fixed list"
        row["plan_turn"] = {"prompt": prompt, "timeout_s": round(timeout, 1), "wall_s": round(wall, 1),
                            "tokens": _tokens(s.get("turns") or []), "session": _session(s), "answer": answer,
                            "plans": plans, "source": source, "approaches": [n for n, _ in approaches],
                            "edited_the_tree": read_tree(repo) != original}
    for name, text in approaches[:pl.candidates]:  # generation 0: one candidate per approach named in its prompt
        if halted():
            return
        launch(0, None, name, f"{task.prompt}\n\nApproach: {text}" if text else task.prompt)

    if arm.refine_rounds is None:  # the baseline: a further attempt on its latest tree until the budget is spent
        while not halted():
            parent = cands[-1]
            prompt = refine_prompt(task, parent, cfg)
            if (parent["tree_sha256"], _sha(prompt)) in started:
                row["stop_reason"] = "no new state: the next attempt would repeat one already run"
                return
            c = launch(parent["generation"] + 1, parent, "refine", prompt)
            if clean(parent) and not c["step_changed"] and not c["session"]["timeout"]:
                row["stop_reason"] = "converged: all visible checks pass and an attempt changed nothing"
        return
    # breadth over repair: a bounded number of rounds, each candidate once, and only on a failure a prompt can carry
    for rnd in range(1, arm.refine_rounds + 1):
        for parent in sorted((c for c in cands if c["generation"] == rnd - 1 and concrete(c, base_lint)), key=rank_key):
            if any(clean(c) for c in cands) or halted():
                break
            prompt = refine_prompt(task, parent, cfg)
            if (parent["tree_sha256"], _sha(prompt)) not in started:
                launch(rnd, parent, "refine", prompt)
    if not row["stop_reason"]:
        row["stop_reason"] = "a candidate passes every check: nothing to refine" if any(clean(c) for c in cands) else \
            "no refinement left: the rounds are used or no candidate has a failure to feed back"


def _task_of(finding: str) -> str:
    """The task a leak finding belongs to: <kind>/<task>/... or rows/<task>.json ('' = none)."""
    parts = Path(finding.rsplit(": ", 1)[0]).parts
    return parts[1].removesuffix(".json") if len(parts) > 1 else ""


def run_arm(tasks: list[dict], arm: Arm, cfg: Config, sessions: Sessions, work: Path,
            clock: Callable[[], float] = time.monotonic, ruff: Path | None = None) -> list[dict]:
    """Every task, in the order given, through the arm's loop; then, the loops over, the hidden tests on a copy of
    each final tree, as the plain row scores it (e2e1.check_hidden; a timeout is a failure). A task that failed, broke
    or was not reached stays in the output."""
    rows: list[dict] = []
    finals: dict[str, Path | None] = {}
    stopped = False
    for t in tasks:
        if stopped:
            rows.append({"name": t["name"], "arm": arm.name, "skipped": "the run stopped"})
            continue
        row, finals[t["name"]] = run_loop(public(t), arm, cfg, sessions, work, clock, ruff)
        rows.append(row)
        (work / "rows").mkdir(parents=True, exist_ok=True)
        (work / "rows" / f"{t['name']}.json").write_text(json.dumps(row, indent=1) + "\n")
        print(f"evolve: {arm.name}: {t['name']}: {row['candidate_count']} candidates, {row['generations']} generations, "
              f"{row['distinct_diffs']} distinct diffs, {row['wall_s']} s: {row['stop_reason']}", flush=True)
        stopped = bool(row["outside_connects"]) or not row["strace_present"]
    # the loops are over: nothing below is seen by a session or an evaluation
    leaks = hidden_leaks(work, tasks, cfg.leak_line_min_chars, False)
    names = {t["name"] for t in tasks}
    stray = [f for f in leaks if _task_of(f) not in names]  # not in one task's directories: every task is suspect
    for t, row in zip(tasks, rows, strict=True):
        if "skipped" in row:
            continue
        own = [f for f in leaks if _task_of(f) == t["name"]] + stray
        final = finals[t["name"]]
        if own:
            row.update(success=False, why="hidden test material in the loop's directories: not scored", hidden_leak=own)
        elif row["outside_connects"] or not row["strace_present"]:
            row.update(success=False, why="a session connected outside loopback (or left no strace log)")
        elif final is None:
            row.update(success=False, why="loop error" if "error" in row else "no candidate")
        elif row["timeout"]:
            row.update(success=False, why="timeout")
        else:
            dest = work / "score" / t["name"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(final, dest, symlinks=True)
            ok, why = e2e1.check_hidden(t, dest)
            row.update(success=ok, why=why)
    return rows


# ---------------------------------------------------------------- the record

def header(arm: str, engine: str, cfg: Config, suite_sha256: str, task_order: list[str], variant: tuple[str, ...]) -> dict:
    return {"format": "carthage-evolve/1", "arm": arm, "engine": engine, "suite": "e2e2", "suite_sha256": suite_sha256,
            "task_order": list(task_order), "variant": list(variant), "config_sha256": cfg.sha256,
            "config": dataclasses.asdict(cfg), "plan": dataclasses.asdict(plan(cfg, arm_of(arm, cfg))),
            "decoding": "exact greedy: candidates differ by the approach text in their prompt only",
            "ranking": "tool outputs only: kept (byte-compile, lint, the task's tests), the task's tests passed, votes of "
                       "the model-written tests that fail on the untouched tree, agreement between candidates, diff "
                       "lines, order",
            "sandbox": "bwrap, own network namespace (e2e1.box): the agent's sessions, the evaluator, the hidden tests"}


def same_plan(a: dict, b: dict) -> list[str]:
    """Why two records are not the two arms of one comparison ([] = they are): same task set and order, same suite,
    config, engine and variant, and each record's rows are its whole plan in order."""
    why = [f"both records are the {a['arm']} arm"] if a["arm"] == b["arm"] else []
    for k in ("suite_sha256", "config_sha256", "engine", "variant", "task_order", "model_sha256", "server_sha256",
              "claude_version"):
        if a.get(k) != b.get(k):
            why.append(f"{k} differs")
    for r in (a, b):
        if "tasks" in r and [t["name"] for t in r["tasks"]] != r["task_order"]:
            why.append(f"the {r['arm']} record's rows are not its task_order")
    return why


def substitutions(work: Path, home: Path, email: str = "") -> list[tuple[str, str]]:
    """Local strings and their placeholders, longest first (as e2e1's SUBS, plus the dummy key and an address)."""
    subs = [(str(work), "<work>"), (str(ROOT), "<repo-root>"), (str(home), "<home>"), (home.name, "<user>"),
            (e2e1.KEY, "<key>"), (email, "<email>")]
    return sorted([s for s in subs if s[0]], key=lambda x: -len(x[0]))


def host_email() -> str:
    r = subprocess.run(["git", "config", "--global", "user.email"], capture_output=True, text=True)
    return r.stdout.strip()


def write_record(record: dict, out: Path, subs: list[tuple[str, str]], needles: list[str] | None = None) -> None:
    text = json.dumps(e2e1.scrub(record, subs), indent=1)
    found = e2e1.leaks(text, [a for a, _ in subs] if needles is None else needles)
    if found:
        raise SystemExit(f"refusing to write {out}: it still contains {len(found)} local string(s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")


# ---------------------------------------------------------------- the agent's sessions (the existing harness)

NO_HIDDEN: dict = {"hidden": {}, "files": {}}  # e2e1.run_task's check on it writes and runs no test: a session is not scored


class ClaudeSessions:
    """The local server, the recording proxy and the relay socket of e2e1.py's run, kept up for the whole arm; each
    session is e2e1.run_task with a throwaway HOME of its own."""

    def __init__(self, engine: str, work: Path, fake_text: str, variant: tuple[str, ...]) -> None:
        claude = shutil.which("claude")
        if not claude or not shutil.which("strace") or not shutil.which("bwrap"):
            raise SystemExit("needs claude, strace and bwrap on PATH")
        self.claude, self.engine, self.work, self.variant = os.path.realpath(claude), engine, work, variant
        port, t0 = e2e1.free_port(), time.monotonic()
        self.server, self.cmd, self.log = e2e1.start_server(engine, work, port, fake_text)
        self.load_s = time.monotonic() - t0
        self.proxy = e2e1.Proxy(port, work / "raw_turns.jsonl")
        shutil.copy(E2E1_PY.with_name("net_relay.py"), work / "net_relay.py")
        self.sock = Path(tempfile.mkdtemp(prefix="e2e1-"))
        self.unix = e2e1.beside("net_relay").serve_unix(str(self.sock / "proxy.sock"), self.proxy.port)
        self.vram = e2e1.VramSampler() if engine != "fake" else None
        self.peak_vram_mib = None

    def env(self, home: Path) -> dict[str, str]:
        return {**e2e1.claude_env(home, self.proxy.port, e2e1.max_len(self.engine)), **e2e1.variant_env(self.variant)}

    def run(self, name: str, prompt: str, repo: Path, timeout: float) -> dict:
        return e2e1.run_task(name, prompt, repo, self.work, self.env(self.work / "home" / name), self.claude,
                             self.proxy, self.sock, timeout, NO_HIDDEN, self.variant)

    def close(self) -> None:
        self.peak_vram_mib = self.vram.close() if self.vram else None
        self.unix.close()
        shutil.rmtree(self.sock, ignore_errors=True)
        self.proxy.close()
        self.server.terminate()
        try:
            self.server.wait(60)
        except subprocess.TimeoutExpired:
            self.server.kill()

    def facts(self) -> dict:
        """The run's reproducibility fields, as e2e1.py records them."""
        model = {"30b": e2e1.CBIN_30B, "7b": e2e1.CBIN, "llama30b": e2e1.GGUF_30B}.get(self.engine)
        binary = self.cmd[3] if self.cmd[0] == "setpriv" else self.cmd[0]
        env = self.env(self.work / "home" / "facts")
        return {"claude_version": subprocess.run([self.claude, "--version"], capture_output=True, text=True,
                                                 env=env).stdout.strip(),
                "model_file": model.name if model else None, "model_sha256": e2e1.file_sha256(model) if model else None,
                "server_cmd": self.cmd, "server_sha256": e2e1.file_sha256(Path(binary)),
                "server_load_s": round(self.load_s, 1), "peak_vram_mib": self.peak_vram_mib,
                "pinned_date": e2e1.PINNED_DATE,
                "claude_cmd": e2e1.claude_cmd("claude", "<prompt>", Path("<strace.log>"), self.variant),
                "claude_env": sorted(k for k in env if k not in ("PATH", "LANG", "TERM")),
                "proxy_requests": len(self.proxy.requests), "proxy_failures": self.proxy.failures,
                "server_stderr_tail": self.log.read_text().splitlines()[-40:]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=["evolve", "baseline"], required=True)
    r.add_argument("--engine", choices=["fake", "7b", "30b", "llama30b"], required=True)
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True, help="a fresh throwaway directory under /tmp or /var/tmp")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--fake-text", default="Done.")
    r.add_argument("--tasks", default="", help="comma-separated task names (default: the whole suite, in its order)")
    r.add_argument("--variant", default="", help=f"comma-separated, of {sorted(e2e1.VARIANTS)}")
    c = sub.add_parser("compare")
    c.add_argument("records", type=Path, nargs=2)
    a = ap.parse_args()
    if a.cmd == "compare":
        x, y = (json.loads(p.read_text()) for p in a.records)
        why = same_plan(x, y)
        for rec in (x, y):
            print(f"evolve: {rec['arm']}: {rec['score']['passed']} of {rec['score']['tasks']} passed, "
                  f"{rec['score']['wall_s']} s, {rec['score']['output_tokens']} output tokens")
        raise SystemExit("evolve: NOT comparable: " + "; ".join(why) if why else 0)
    cfg, variant = load_config(a.config), e2e1.parse_variant(a.variant)
    require_frozen(cfg, a.engine)
    suite = e2e1.e2e2_tasks()
    check_layout(a.work, Path(suite.__file__))
    wanted = [x for x in a.tasks.split(",") if x]
    if set(wanted) - {t["name"] for t in suite.TASKS}:
        raise SystemExit(f"unknown tasks: {sorted(set(wanted) - {t['name'] for t in suite.TASKS})}")
    tasks = [t for t in suite.TASKS if not wanted or t["name"] in wanted]  # the suite's order, whatever --tasks' is
    if a.work.exists():
        raise SystemExit(f"{a.work} exists: give a fresh throwaway directory")
    a.work.mkdir(parents=True)
    work = a.work.resolve()
    subs = substitutions(work, Path.home(), host_email())
    e2e1.SUBS[:] = subs  # e2e1.snippet() scrubs with it before it truncates
    sessions = ClaudeSessions(a.engine, work, a.fake_text, variant)
    try:
        rows = run_arm(tasks, arm_of(a.arm, cfg), cfg, sessions, work, ruff=find_ruff())
    finally:
        sessions.close()
    names = [t["name"] for t in tasks]
    record = {**header(a.arm, a.engine, cfg, suite.SUITE_SHA256, names, variant), **sessions.facts(),
              "lint_tool": str(find_ruff()) if find_ruff() else None,
              "score": e2e1.score(rows, e2e1.continuity_of(suite, names)),
              "totals": {k: sum(row.get(k) or 0 for row in rows) for k in ("candidate_count", "sessions", "distinct_diffs", "distinct_behaviours")},
              "tasks": rows}
    write_record(record, a.out, subs, [*(s for s, _ in subs), os.environ.get("USER", ""), str(work.parent)])
    print(f"evolve: {a.arm}: {record['score']['passed']} of {record['score']['tasks']} passed; wrote {a.out}")


if __name__ == "__main__":
    main()
