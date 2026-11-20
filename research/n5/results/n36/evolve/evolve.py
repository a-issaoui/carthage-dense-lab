#!/usr/bin/env python3
"""The code evolution loop (plan step T1.4) and its baseline arm: an orchestrator outside the inference engine, judged
by E2E-2's hidden tests exactly as the plain agent row is. The design, the controls and the predicted cost are in
README.md beside this file; every count and constant comes from config.json. The rules of a row, its scoring and the
decision are the plan's section 10 (research/n5/plans/2026-11-18_search_and_discovery_tracks.md).

    # one row: loops, then the seal (tree hashes); nothing is scored
    python3 tools/measuring_lock.py run -- python3 research/n5/results/n36/evolve/evolve.py run --arm evolve|baseline \
        --engine llama30b --set eval --config research/n5/results/n36/evolve/config.json --work /tmp/DIR --out OUT.json
    python3 .../evolve.py run --arm evolve --engine fake --config ... --work /tmp/DIR --out OUT.json   # the dry run
    # after the last row of the queue: the hidden tests, once per sealed row (none is scored if one is not sealed)
    python3 .../evolve.py score --row /tmp/DIR OUT.json [--row ...]
    # the decision rule over two (baseline, search) pairs of scored rows
    python3 .../evolve.py verdict --pair BASE1.json SEARCH1.json --pair BASE2.json SEARCH2.json
    python3 .../evolve.py compare EVOLVE.json BASELINE.json     # may the two records be compared?
    python3 .../evolve.py hygiene --config CONFIG [--lessons FILE ...]   # names nothing of E2E-2 or the held-out set?

Per task, inside one wall-clock budget shared by both arms (Budget): the untouched tree is evaluated flaky_runs times
(a shipped test with unstable results is excluded and recorded); a plan turn asks for N distinct plans (the fixed
approach list fills what it does not give); one unscored session of the existing harness's boxed agent (e2e1.Stack:
Claude Code --bare against the local server) per plan leaves a candidate tree; the evaluator (boxed too) byte-compiles
it, lints it and runs the tests the task ships and the tests the agent wrote. Proof (compile, lint, shipped tests)
rejects; a model-written test is a vote, counted only if it fails on the untouched tree, and never rejects; candidates
are ranked by proof, then votes, then agreement between distinct trees that behave alike, then diff size: tool outputs
only. At most max_refine_rounds rounds refine a candidate, and only one with a concrete failure to feed back. Decoding
is exact greedy: candidates differ only by the plan text in their prompt, and a (tree, prompt) pair is never run twice.
No session and no evaluation starts once the budget is spent (N5 G566).

The hidden tests never enter the loop: run_loop receives a PublicTask (name, prompt, files), and `run` reads no
hidden-test field of the tasks it runs (plan rule A). Before any session it reads the evaluation and held-out sets'
hidden tests once, in this process, for the names they define, so that no prompt, approach, lessons or config text
names one (Codex on the merge: at scoring the model has already seen it). The separate score step, after every row of the queue is
sealed, searches the loop's directories for them, writes the scoring set (each file carrying the row's canary) beside
the work directory, and e2e1.check_hidden writes them into copies of the sealed trees under <work>/score/.
"""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol

ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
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
    overrun_tolerance: float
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
    dry_file: str
    dry_tasks: tuple[str, ...]
    stop_at_first_shipped_pass: bool  # N5 G622 c: both arms stop at their first attempt that passes the shipped tests
    thinking: str  # N5 G621 c: the KAT server's thinking setting (e2e1.THINKING)
    strings: tuple[tuple[str, str], ...] = ()  # every string leaf of the file, (its path, the text): hygiene_texts


# the frozen rules of both arms and the server's settings: each entry {"value", "why"}, its value of the given type
RULES = {"rules": {"stop_at_first_shipped_pass": bool}, "server": {"thinking": str}}
SECTIONS = {"budget": ("s_per_task", "overrun_tolerance"),
            "measured": ("tokens_per_candidate", "tokens_per_s", "tokens_per_plan", "eval_s_per_candidate"),
            "constants": ("max_refine_rounds", "candidates_min", "candidates_max", "flaky_runs", "min_session_s",
                          "eval_timeout_s", "feedback_chars", "lint_select", "leak_line_min_chars")}
WHOLE = ("max_refine_rounds", "candidates_min", "candidates_max", "flaky_runs", "feedback_chars", "leak_line_min_chars")


def string_leaves(x: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Every string in a JSON value, with its path ('budget.s_per_task.why', 'dry_run.tasks[0]')."""
    if isinstance(x, str):
        yield path, x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from string_leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from string_leaves(v, f"{path}[{i}]")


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
            if isinstance(x, float) and not math.isfinite(x):
                raise ValueError(f"config: {section}.{key} is not a finite number: {x!r}")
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
    dry = raw["dry_run"]
    if not str(dry.get("why", "")).strip() or not dry.get("file") or Path(dry["file"]).name != dry["file"] or \
            not isinstance(dry.get("tasks"), list) or len(set(dry["tasks"])) != len(dry["tasks"]) or len(dry["tasks"]) < 2:
        raise ValueError("config: dry_run names a file beside the loop, two task names or more, and its why")
    if v["overrun_tolerance"] >= 1:
        raise ValueError(f"config: budget.overrun_tolerance is out of range: {v['overrun_tolerance']!r}")
    for section, kinds in RULES.items():
        if not isinstance(raw.get(section), dict):
            raise ValueError(f"config: no {section} section")
        unknown = set(raw[section]) - set(kinds)
        if unknown:
            raise ValueError(f"config: unknown {section} entries {sorted(unknown)}")
        for key, kind in kinds.items():
            entry = raw[section].get(key)
            if not isinstance(entry, dict) or not str(entry.get("why", "")).strip():
                raise ValueError(f"config: {section}.{key} has no why")
            x = v[key] = entry.get("value")
            if not isinstance(x, kind) or (key == "thinking" and x not in e2e1.THINKING):
                raise ValueError(f"config: {section}.{key} is out of range: {x!r}")
    return Config(sha256=hashlib.sha256(text.encode()).hexdigest(), frozen=raw["frozen"] is True,
                  budget_s=float(v["s_per_task"]), overrun_tolerance=float(v["overrun_tolerance"]),
                  dry_file=dry["file"], dry_tasks=tuple(dry["tasks"]), tokens_per_candidate=float(v["tokens_per_candidate"]),
                  tokens_per_s=float(v["tokens_per_s"]), tokens_per_plan=float(v["tokens_per_plan"]),
                  eval_s_per_candidate=float(v["eval_s_per_candidate"]), max_refine_rounds=v["max_refine_rounds"],
                  candidates_min=v["candidates_min"], candidates_max=v["candidates_max"], flaky_runs=v["flaky_runs"],
                  min_session_s=float(v["min_session_s"]), eval_timeout_s=float(v["eval_timeout_s"]),
                  feedback_chars=v["feedback_chars"], lint_select=str(v["lint_select"]),
                  leak_line_min_chars=v["leak_line_min_chars"], approaches=approaches, plan_prompt=p["plan"],
                  refine_failing=p["refine_failing"], refine_passing=p["refine_passing"],
                  stop_at_first_shipped_pass=v["stop_at_first_shipped_pass"], thinking=v["thinking"],
                  strings=tuple(string_leaves(raw)))


def load_config(path: Path) -> Config:
    return parse_config(path.read_text())


def require_frozen(cfg: Config, engine: str, task_set: str = "eval") -> None:
    """A real model on the evaluation tasks runs on a frozen config only (plan section 10: the freeze comes before any
    run on them). The fake engine's dry run needs none, nor does a real model on the dry-run set, where the config's
    figures are measured."""
    if engine != "fake" and task_set == "eval" and not cfg.frozen:
        raise SystemExit("the config is not frozen: set \"frozen\": true once its figures are final (before the first "
                         "real run), then both arms run on that file; --set dry runs the tasks outside the evaluation set")


# ---------------------------------------------------------------- the task sets and what the prompts may say

def eval_suite() -> tuple[list[dict], str, Path]:
    """The evaluation set: E2E-2's tasks, their hash and their file."""
    suite = e2e1.e2e2_tasks()
    return list(suite.TASKS), suite.SUITE_SHA256, Path(suite.__file__).resolve()


def dry_suite(cfg: Config) -> tuple[list[dict], str, Path]:
    """The dry-run set the config names: fixtures beside this file, in the config's order."""
    path = HERE / cfg.dry_file
    tasks = list(_load(path).TASKS)
    if tuple(t["name"] for t in tasks) != cfg.dry_tasks:
        raise SystemExit(f"config: dry_run.tasks is not the task list of {cfg.dry_file}")
    return tasks, hashlib.sha256(path.read_bytes()).hexdigest(), path


GROUPS = ("files", "hidden", "solution")
# what `run` reads of the tasks it runs and of the dry-run set (plan rule A); its prompt check reads every group of the
# evaluation and held-out sets (GROUPS)
PUBLIC = ("files", "solution")


def _texts(task: dict, groups: tuple[str, ...] = GROUPS) -> list[tuple[str, str | None]]:
    return [(n, x) for group in groups for n, x in task[group].items()]


def overlap(dry: list[dict], evaluation: list[dict], groups: tuple[str, ...] = GROUPS) -> list[str]:
    """What a dry-run set shares with the evaluation set ([] = disjoint): a task name, a file name, a prompt or a
    file's text, of the given groups of each task."""
    def parts(tasks: list[dict]) -> tuple[set[str], set[str], set[str]]:
        return ({t["name"] for t in tasks}, {n for t in tasks for n, _ in _texts(t, groups)},
                {t["prompt"] for t in tasks} | {x for t in tasks for _, x in _texts(t, groups) if x})
    a, b = parts(dry), parts(evaluation)
    return [f"{kind}: {(x[:40] if kind == 'text' else x)!r}" for kind, i in (("task name", 0), ("file name", 1), ("text", 2))
            for x in sorted(a[i] & b[i])]


def task_words(tasks: list[dict], groups: tuple[str, ...] = GROUPS) -> set[str]:
    """Every word that names something of a task (one implementation: e2e1.task_words)."""
    return e2e1.task_words(tasks, groups)


def prompt_texts(cfg: Config) -> dict[str, str]:
    """Everything the loop itself puts into a prompt, by where it comes from."""
    return {**{f"approach {name}": f"{name} {text}" for name, text in cfg.approaches}, "prompts.plan": cfg.plan_prompt,
            "prompts.refine_failing": cfg.refine_failing, "prompts.refine_passing": cfg.refine_passing}


def hygiene_texts(cfg: Config, lessons: Mapping[str, str] | None = None) -> dict[str, str]:
    """The texts a hygiene check reads: the loop's own (prompt_texts), every other string of the config file (its
    whys, its format, the dry-run names: 'config <path>'; Codex on the merge, the contract is the whole file), the
    lessons file the sessions may load (N5 G533, e2e1.LESSONS, reported as 'lessons') and each lessons file given
    ({its path: text}, reported as 'lessons <path>')."""
    own = {*(f"approaches[{i}].{k}" for i in range(len(cfg.approaches)) for k in ("name", "text")),
           "prompts.plan", "prompts.refine_failing", "prompts.refine_passing"}  # prompt_texts has them
    return {**prompt_texts(cfg), **{f"config {k}": v for k, v in cfg.strings if k not in own},
            "lessons": e2e1.LESSONS, **{f"lessons {k}": v for k, v in (lessons or {}).items()}}


def prompt_hygiene(cfg: Config, tasks: list[dict], groups: tuple[str, ...] = GROUPS,
                   lessons: Mapping[str, str] | None = None) -> list[str]:
    """Task-specific text in the loop's prompts, its approach list or a lessons file ([] = none): a task name,
    function name or file name of the task set, as a whole word, whatever its case (plan section 10, isolation). `run`
    and `score` both check every group. One matcher: e2e1.name_hits; e2e1.variant_hygiene
    checks the lessons file and the other task-blind variants against every task set."""
    return e2e1.name_hits(hygiene_texts(cfg, lessons), task_words(tasks, groups))


def heldout_words(tasks: list[dict], groups: tuple[str, ...] = GROUPS) -> set[str]:
    """What names something of the held-out set (one implementation: e2e1.heldout_words). `run` and `score` read
    every group."""
    return e2e1.heldout_words(tasks, groups)


def heldout_hygiene(cfg: Config, tasks: list[dict], lessons: Mapping[str, str] | None = None,
                    groups: tuple[str, ...] = GROUPS) -> list[str]:
    """Held-out text in the loop's prompts, its approach list or a lessons file ([] = none): a word of heldout_words,
    as a whole word, whatever its case (lessons: as hygiene_texts). The held-out set is never used to design or tune
    what the loop says (its README), so nothing the loop says may name it."""
    return e2e1.name_hits(hygiene_texts(cfg, lessons), heldout_words(tasks, groups))


def heldout_suite() -> tuple[list[dict], str, Path]:
    """The held-out set: its tasks, their hash and their file (e2e1.heldout_tasks: read as data, hash checked)."""
    suite = e2e1.heldout_tasks()
    return list(suite.TASKS), suite.SUITE_SHA256, Path(suite.__file__).resolve()


def prompts_sha256(cfg: Config, tasks: list[dict]) -> str:
    """The prompt set of a row: the loop's own texts, the tasks' prompts, in order, and the lessons file a session
    may load (e2e1.LESSONS; Codex round 4: lessons changed between two rows are another prompt set)."""
    return _sha(json.dumps([prompt_texts(cfg), [t["prompt"] for t in tasks], e2e1.LESSONS], sort_keys=True))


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

    def over(self, tolerance: float) -> dict:
        """The task's account at its end (N5 G566): the overrun, and whether it is past the tolerance (a kill's grace
        time can pass the deadline; nothing starts after it)."""
        wall = self.spent()
        return {"budget_s": self.total, "wall_s": round(wall, 3), "overrun_s": round(max(0.0, wall - self.total), 3),
                "tolerance": tolerance, "over": wall > self.total * (1 + tolerance)}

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
    editable: tuple[str, ...]  # the files the task may change (e2e1.editable): every other one is run as shipped


def public(task: dict) -> PublicTask:
    """The task without its hidden tests and its solution: all the loop is ever given."""
    return PublicTask(task["name"], task["prompt"], dict(task["files"]), tuple(e2e1.editable(task)))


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


def protect(*paths: Path) -> None:
    """Add to what no box may show (e2e1.PROTECTED, checked where every box is built: N5 G563)."""
    for p in paths:
        if p.resolve() not in e2e1.PROTECTED:
            e2e1.PROTECTED.append(p.resolve())


# ---------------------------------------------------------------- the scorer's side: the canary

CANARY = "carthage-canary-"


def scorer_dir(work: Path) -> Path:
    """The scorer's side of a row: beside the work directory, never inside it (the loop's directories are searched
    whole for the canary), and protected from every box."""
    return work.with_name(work.name + ".scorer")


def make_canary(scorer: Path) -> str:
    """The row's marker, unique to it, written before its first session to the scorer's side (beside the work
    directory, protected from every box). Returns it; the record holds its hash. No hidden test is written here
    (plan rule A): the score step writes them, each carrying this marker (write_scoring_set)."""
    canary = CANARY + os.urandom(16).hex()
    protect(scorer)
    scorer.mkdir(parents=True)
    (scorer / "canary.json").write_text(json.dumps({"canary": canary}))
    return canary


def write_scoring_set(tasks: list[dict], scorer: Path) -> None:
    """The row's scoring set, written by the score step only, after the seal: every hidden test file with the row's
    canary as its last line."""
    canary = json.loads((scorer / "canary.json").read_text())["canary"]
    marked = [{"name": t["name"], "files": t["files"],
               "hidden": {k: None if v is None else v.rstrip("\n") + f"\n# {canary}\n" for k, v in t["hidden"].items()}}
              for t in tasks]
    (scorer / "scoring_set.json").write_text(json.dumps({"canary": canary, "tasks": marked}))


def canary_hits(root: Path, canary: str) -> list[str]:
    """Every path under root whose name or bytes hold the marker: prompts and transcripts (the raw request log, the
    client's output), candidate trees, evaluator copies, logs, homes."""
    needle, found = canary.encode(), []
    for p in sorted(root.rglob("*")) if root.exists() else []:
        if canary in p.name or (p.is_file() and not p.is_symlink() and needle in p.read_bytes()):
            found.append(str(p.relative_to(root)))
    return found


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
# and no .pyc is written). Last line: "<nonce> <{test id: [module, status]}>", the nonce read from stdin only after
# the runs, as e2e1.STRICT_RUNNER's: a run whose own nonce line is missing (code that ended its interpreter early)
# leaves no such line. argv: the shipped test files, e2e1.STRICT_RUNNER, e2e1.strict_env() (JSON).
EVAL_RUNNER = r'''import json, os, pathlib, subprocess, sys
bad = []
for p in sorted(pathlib.Path(".").rglob("*.py")):
    if p.is_file():
        try:
            compile(p.read_bytes(), str(p), "exec", dont_inherit=True)
        except (SyntaxError, ValueError) as e:
            bad.append([str(p), f"{type(e).__name__}: {e}"])
print(json.dumps({"compile_errors": bad}), flush=True)
out, finished = {}, True
if not bad:
    # Codex round 4: the shipped tests in a strict run of their own (e2e1.STRICT_RUNNER: the exact files, a fresh
    # interpreter), and the tests the model wrote in another, so no module of the candidate's rescues the proof
    shipped, strict, tests = json.loads(sys.argv[1]), sys.argv[2], sys.argv[4]
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}, **json.loads(sys.argv[3])}
    found = sorted(p.as_posix() for p in pathlib.Path(".").rglob("test*.py")
                   if p.is_file() and not {".git", "__pycache__"} & set(p.parts))
    # Codex round 8: the shipped tests from their read-only directory outside the copy (the code under test may
    # write the copy); the model's own tests from the copy (votes only)
    groups = (([n for n in shipped if os.path.isfile(os.path.join(tests, n))], tests),
              ([n for n in found if n not in shipped], "."))
    for group, root in groups:
        if not group:
            continue
        nonce = os.urandom(16).hex()
        r = subprocess.run([sys.executable, "-I", "-B", "-c", strict, json.dumps(group), root], input=nonce + "\n",
                           capture_output=True, text=True, errors="replace", env=env)
        sys.stderr.write(r.stderr)
        last = (r.stdout.strip().splitlines() or [""])[-1]
        if not last.startswith(nonce + " "):
            finished = False
            continue
        out.update(json.loads(last[len(nonce) + 1:]))
if finished:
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


def _child_cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def lint(dest: Path, cfg: Config, ruff: Path | None, limit_s: float | None = None) -> dict:
    if ruff is None:
        return {"tool": None, "errors": 0, "messages": [], "note": "no ruff on this host: byte-compile only"}
    cmd = [*e2e1.box([], [dest], [("ro", ruff, RUFF_IN_BOX)]), RUFF_IN_BOX, "check", "--isolated", "--no-cache",
           "--select", cfg.lint_select, "--output-format", "json", "."]
    try:
        r = subprocess.run(cmd, cwd=dest, capture_output=True, text=True, errors="replace",
                           timeout=cfg.eval_timeout_s if limit_s is None else limit_s)
        rows = json.loads(r.stdout) if r.returncode in (0, 1) else None
    except (subprocess.TimeoutExpired, ValueError):
        rows = None
    if not isinstance(rows, list):
        return {"tool": "ruff", "errors": 0, "messages": [], "note": "ruff gave no result: byte-compile only"}
    msgs = [f"{os.path.relpath(x['filename'], dest)}:{x['location']['row']}:{x['location']['column']} "
            f"{x.get('code') or 'syntax'} {x['message']}" for x in rows]
    return {"tool": "ruff", "select": cfg.lint_select, "errors": len(msgs), "messages": sorted(msgs)}


def evaluate(repo: Path, dest: Path, shipped: frozenset[str], cfg: Config, ruff: Path | None,
             extra: Mapping[str, bytes] | None = None, exclude: frozenset[str] = frozenset(),
             limit_s: float | None = None, drop: tuple[str, ...] = ()) -> dict:
    """Byte-compile, lint and test a copy of repo's working tree at dest (kept, with the run's logs beside it): the
    candidate itself is not touched. shipped: the test files the task came with; any other test module is the model's.
    extra: files added to the copy (the model-written tests of a cross-run). exclude: test ids left out of every
    count (the unstable ones). limit_s: what is left of the task's budget, when that is less than the evaluator's own
    limit. drop: entries removed from the copy before anything runs (a shadow of a shipped module, Codex round 7: the
    candidate is refused for it, and its tests are run without it). cpu_s: user + system seconds of the boxed runs [measured, getrusage of the children]."""
    limit = cfg.eval_timeout_s if limit_s is None else min(cfg.eval_timeout_s, limit_s)
    t0 = time.monotonic()
    deadline = t0 + limit  # taken before the copy: the copy is paid from the same limit
    cpu0 = _child_cpu()
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(repo, dest, symlinks=True, ignore=shutil.ignore_patterns(*SKIP))
    for name in drop:  # in the copy only, never through a link
        p = dest / name
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        elif p.is_symlink() or p.exists():
            p.unlink()
    for name, data in (extra or {}).items():  # written in place of whatever the tree has there, never through a link
        e2e1.place(dest, name, data)
    # Codex round 8: the shipped tests in a directory of their own beside the copy, bound read-only in the box: as
    # shipped where the loop restores them (extra), else the copy's own regular file (a cross-run's votes only)
    tests = dest.with_name(dest.name + ".tests")
    tests.mkdir()
    for name in sorted(shipped):
        p = dest / name
        data = (extra or {}).get(name)
        linked = any((dest / Path(*Path(name).parts[:i + 1])).is_symlink() for i in range(len(Path(name).parts)))
        if data is None and not linked and p.is_file():  # never read through a link the candidate left
            data = p.read_bytes()
        if data is not None:
            e2e1.write_new(tests / name, data, tests)
    out_log, err_log = dest.with_name(dest.name + ".out"), dest.with_name(dest.name + ".err")
    nonce, timed_out, rc = os.urandom(16).hex(), False, None
    cmd = [*e2e1.box([dest], [Path(sys.base_prefix), Path(sys.prefix), tests]), sys.executable, "-I", "-B", "-c",
           EVAL_RUNNER, json.dumps(sorted(shipped)), e2e1.STRICT_RUNNER, json.dumps(e2e1.STRICT_ENV), str(tests)]
    with out_log.open("wb") as fo, err_log.open("wb") as fe:
        left = deadline - time.monotonic()
        if left <= 0:  # the copy used the limit: nothing starts past it
            timed_out = True
        else:
            try:
                rc = subprocess.run(cmd, cwd=dest, stdout=fo, stderr=fe, input=(nonce + "\n").encode(),
                                    timeout=left, env=e2e1.strict_env()).returncode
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
        # every status but a pass is bad (Codex round 5: a skip, an expected failure, an unexpected success too)
        g["passed" if e2e1.passed_status(status) else "bad"] += 1
        g["skipped"] += status == "skip"
    text = stable(_ends(err_log)[1].replace(str(dest) + "/", "").replace(str(dest), "."))
    left = None if limit_s is None else deadline - time.monotonic()
    linted = lint(dest, cfg, ruff, left) if left is None or left > 0 else \
        {"tool": None, "errors": 0, "messages": [], "note": "not started: the evaluator's limit was spent"}
    return {"compile_errors": compile_errors, "finished": finished, "timeout": timed_out, "rc": rc,
            "tests": {**groups, "results": results, "excluded": sorted(set(ran) & exclude)}, "lint": linted,
            "output": text[-cfg.feedback_chars:], "output_chars": len(text), "wall_s": round(time.monotonic() - t0, 2),
            "cpu_s": round(_child_cpu() - cpu0, 2)}


NOT_STARTED = "not started: the task's budget was spent"


def timed_evaluate(left: Callable[[], float] | None, repo: Path, dest: Path, shipped: frozenset[str], cfg: Config,
                   ruff: Path | None, extra: Mapping[str, bytes] | None = None,
                   exclude: frozenset[str] = frozenset(), drop: tuple[str, ...] = ()) -> dict:
    """evaluate() under the task's deadline (N5 G566): not started once the budget is spent (the record says so and
    the tree counts as not finished), and cut at what is left of it."""
    if left is None:
        return evaluate(repo, dest, shipped, cfg, ruff, extra, exclude, None, drop)
    if left() <= 0:
        groups = {k: {"run": 0, "passed": 0, "bad": 0, "skipped": 0} for k in ("shipped", "written")}
        return {"compile_errors": [], "finished": False, "timeout": False, "rc": None, "skipped": NOT_STARTED,
                "tests": {**groups, "results": {}, "excluded": []},
                "lint": {"tool": None, "errors": 0, "messages": [], "note": NOT_STARTED},
                "output": "", "output_chars": 0, "wall_s": 0.0, "cpu_s": 0.0}
    return evaluate(repo, dest, shipped, cfg, ruff, extra, exclude, left(), drop)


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


EVIDENCE = {"visible tests": "shipped tests", "model-written tests": "model-written tests",
            "byte-compile and lint only": "compile and lint only"}


def evidence_of(c: dict) -> str:
    """The strongest evidence a candidate's own selection rested on (plan section 10, finding 13), from its own
    evaluation and its own votes: never the final candidate's."""
    return EVIDENCE[evaluator_class(c["eval"], c.get("votes"))]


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
    elif ev.get("skipped"):
        why.append(f"evaluation {ev['skipped']}")
    elif ev["timeout"]:
        why.append("tests: no result within the evaluator's limit")
    elif not ev["finished"]:
        why.append("tests: the run did not finish")
    t = ev["tests"]["shipped"]
    if t["bad"]:
        why.append(f"tests: {t['bad']} of the task's {t['run']} not passed")
    if ev["lint"]["errors"] > base_lint_errors:
        why.append(f"lint: {ev['lint']['errors']} findings, {base_lint_errors} in the original tree")
    why += refusals(ev)
    return not why, why


def refusals(ev: dict) -> list[str]:
    """Why a candidate is refused for what it did to the tree, as its rejection and its feedback say: a test file the
    task ships edited (N5 G622 a: the scorer's rule, e2e1.edited), or a hook file added (Codex round 4: the scorer's
    rule, e2e1.planted). [] = neither."""
    return [*(f"{n} was edited: the tests the task ships stay as shipped (they were run as shipped)"
              for n in ev.get("shipped_edited") or []),
            *(f"{n} was added: a file a test runner or the interpreter loads on its own is not allowed"
              for n in ev.get("planted") or []),
            *(f"{n} shadows a shipped module: refused" for n in ev.get("shadows") or [])]


def clean(c: dict) -> bool:
    """Kept, and no test of its own writing fails either: nothing to feed back."""
    return c["kept"] and not c["eval"]["tests"]["written"]["bad"]


def concrete(c: dict, base_lint_errors: int) -> bool:
    """Is there a compiler, lint or test failure in the candidate's evaluation that a refinement prompt can carry?"""
    ev, t = c["eval"], c["eval"]["tests"]
    return bool(ev["compile_errors"] or not ev["finished"] or t["shipped"]["bad"] or t["written"]["bad"]
                or ev["lint"]["errors"] > base_lint_errors or refusals(ev))


NO_VOTES: dict = {"valid": 0, "passed": 0, "results": {}}


def rank_key(c: dict) -> tuple:
    """The order of trust: byte-compile and lint and the task's own tests (kept), the task's tests passed, the votes
    of the model-written tests, the agreement between candidates, then the smaller diff and the earlier candidate.
    Among the rejected: one that edited a shipped test file last (the scorer fails it: N5 G622 a), and a tree that ran
    before one left unchanged before one that did not compile or finish. The shipped tests counted are the task's
    own, run as shipped: tests a candidate adds to a shipped file are not its proof."""
    ev, t = c["eval"], c["eval"]["tests"]["shipped"]
    broken = bool(ev["compile_errors"]) or not ev["finished"] or c["session"]["timeout"]
    return (not c["kept"], bool(refusals(ev)), 2 if broken else 1 if c["diff_lines"] == 0 else 0,
            -t["passed"], t["bad"],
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
    lines += refusals(ev)
    return "\n".join(lines) + ("\n\n" + ev["output"].strip() if ev["output"].strip() else "")


# ---------------------------------------------------------------- the votes and the agreement between candidates

def cross_votes(cands: list[dict], repos: list[Path], base: Path, original: Mapping[str, bytes], shipped: frozenset[str],
                cfg: Config, evals: Path, exclude: frozenset[str], left: Callable[[], float] | None = None) -> dict:
    """Every test file a candidate wrote, run on the untouched tree and on every candidate (one boxed run per distinct
    tree). A test counts only if it does not pass on the untouched tree, and then as a vote: it sets c["votes"] and
    the ranking, never a rejection. Returns what was pooled and each test's status. left: the task's budget; a
    cross-run it no longer pays for is not started and gives no vote."""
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

    ev0 = timed_evaluate(left, base, evals / "votes_base", shipped, cfg, None, pool, exclude)
    on_original = votes_of(ev0) if ev0["finished"] else {}
    valid = sorted(tid for tid, status in on_original.items() if status in ("fail", "error"))
    tests = {tid: {"original": status, "status": "a vote" if tid in valid else "not counted: it does not fail on the "
                   "untouched tree"} for tid, status in sorted(on_original.items())}
    out = {"files": files, "tests": tests, "wall_s": ev0["wall_s"], "cpu_s": ev0.get("cpu_s", 0.0), "not_started": []}
    if not ev0["finished"]:
        return {**out, "note": "the cross-run on the untouched tree did not finish: no vote counted",
                "not_started": ["votes_base"] if ev0.get("skipped") else []}
    by_tree: dict[str, dict] = {}
    for c, repo in zip(cands, repos, strict=True):
        if not valid or c["eval"]["compile_errors"] or not c["eval"]["finished"]:
            continue
        if c["tree_sha256"] not in by_tree:
            ev = timed_evaluate(left, repo, evals / f"votes_c{c['index']}", shipped, cfg, None, pool, exclude)
            got = votes_of(ev) if ev["finished"] else {}
            out["cpu_s"] = round(out["cpu_s"] + ev.get("cpu_s", 0.0), 2)
            if ev.get("skipped"):
                out["not_started"].append(f"votes_c{c['index']}")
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
    def run(self, name: str, prompt: str, repo: Path, timeout: float, read_only: bool = False) -> dict:
        """One agent session in repo (edited in place, or bound read-only): the row e2e1.run_task returns."""
        ...


class Deadline(Exception):
    """The task's budget is spent: what is named did not start (N5 G566)."""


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
                           "base_eval": None, "flaky_tests": [], "votes": None, "eval_cpu_s": 0.0, "not_started": []}
    budget = Budget(cfg.budget_s, clock)
    repos: list[Path] = []
    cands: list[dict] = row["candidates"]
    try:
        _loop(task, arm, cfg, sessions, work, ruff, pl, budget, row, repos)
    except Exception:  # the task stays in the output as a failure with what it had done; the run goes on
        row["error"], row["stop_reason"] = traceback.format_exc(), "error"
    final = None
    if cands and "error" not in row:
        ran = [c for c in cands if not c["eval"].get("skipped")]  # only an evaluated attempt can be the answer
        done = [c for c in ran if not c["session"]["timeout"]]
        final = (min(ran, key=rank_key) if arm.select_best else (done or ran)[-1]) if ran else None
        if final:
            row["final"], row["timeout"] = final["index"], final["session"]["timeout"]
        else:  # every attempt's evaluation was not started: the budget was spent before one was judged
            row["timeout"] = True
    row.update(candidate_count=len(cands), generations=1 + max((c["generation"] for c in cands), default=-1),
               distinct_diffs=len({c["diff_sha256"] for c in cands if c["diff_lines"]}),
               distinct_trees=len({c["tree_sha256"] for c in cands}),
               distinct_behaviours=len({c["behaviour_sha256"] for c in cands if "behaviour_sha256" in c}),
               tokens=_tokens(row["turns"]), wall_s=round(budget.spent(), 1), budget=budget.over(cfg.overrun_tolerance),
               request_s=round(sum(t.get("wall_s") or 0.0 for t in row["turns"]), 3),
               evaluator_class=evaluator_class(final["eval"], final.get("votes")) if final else None,
               evidence={"final": final.get("evidence") if final else None,
                         "candidates": {k: sum(c.get("evidence") == k for c in cands) for k in EVIDENCE.values()}})
    return row, repos[final["index"]] if final else None


def _loop(task: PublicTask, arm: Arm, cfg: Config, sessions: Sessions, work: Path, ruff: Path | None, pl: Plan,
          budget: Budget, row: dict, repos: list[Path]) -> None:
    cands: list[dict] = row["candidates"]
    original = {k: v.encode() for k, v in task.files.items()}
    shipped = frozenset(n for n in task.files if re.fullmatch(r"test.*\.py", Path(n).name))
    evals = work / "eval" / task.name
    base = work / "cand" / task.name / "base"  # the task's repository, one commit: copied for every candidate
    e2e1.make_repo(base, dict(task.files))
    # N5 G622 a, Codex round 6: every evaluation runs every shipped file that is not an editable target (the tests,
    # any support file they import) as shipped (e2e1.restored, the scorer's rule), so a candidate is judged on its own
    # code only; an edit of a shipped test is refused as well, an edit of any other such file is not
    as_shipped = {n: original[n] for n in e2e1.restored({"files": task.files, "editable": task.editable})}

    # the flakiness guard: the untouched tree, evaluated more than once; a test whose result moves judges nothing
    def judged(repo: Path, dest: Path, exclude: frozenset[str] = frozenset(), drop: tuple[str, ...] = ()) -> dict:
        ev = timed_evaluate(budget.left, repo, dest, shipped, cfg, ruff, as_shipped, exclude, drop=drop)
        row["eval_cpu_s"] = round(row["eval_cpu_s"] + ev.get("cpu_s", 0.0), 2)
        if ev.get("skipped"):
            row["not_started"].append(f"evaluation {dest.name}")
        return ev

    runs = [judged(base, evals / ("base" if i == 0 else f"base_{i + 1}")) for i in range(cfg.flaky_runs)]
    row["base_eval"], row["flaky_tests"] = runs[0], unstable(runs)
    exclude = frozenset(row["flaky_tests"])
    base_lint = runs[0]["lint"]["errors"]
    started: set[tuple[str, str]] = set()  # (tree, prompt) pairs already run: greedy decoding would repeat them

    def session(name: str, prompt: str, repo: Path, timeout: float, read_only: bool = False) -> tuple[dict, float]:
        if budget.left() <= 0:
            raise Deadline(f"session {name}")
        t0 = budget.spent()
        s = sessions.run(f"{task.name}_{name}", prompt, repo, timeout, read_only=read_only)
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
        # the scorer's rules, before the copy: no shipped test edited (N5 G622 a), no hook file added (Codex round 4)
        touched, hooks = e2e1.edited(repo, task.files, sorted(shipped)), e2e1.planted(repo, task.files)
        shadow = e2e1.shadows(repo, sorted(task.files))  # named as a shipped module (Codex rounds 5, 7)
        ev = judged(repo, evals / f"c{index}", exclude, tuple(shadow))
        ev["shipped_edited"], ev["planted"], ev["shadows"] = touched, hooks, shadow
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
    except Deadline as e:
        row["stop_reason"] = "deadline: the budget was spent"
        row["not_started"].append(str(e))
    finally:
        if arm.select_best and cands:
            row["votes"] = cross_votes(cands, repos, base, original, shipped, cfg, evals, exclude, budget.left)
            row["eval_cpu_s"] = round(row["eval_cpu_s"] + row["votes"].get("cpu_s", 0.0), 2)
            row["not_started"] += [f"evaluation {x}" for x in row["votes"].get("not_started", [])]
        agree(cands)
        for c in cands:
            c["evidence"] = evidence_of(c)


FIRST_PASS = "stopped at the first attempt that passes every visible check (config rules.stop_at_first_shipped_pass)"


def _sessions(task: PublicTask, arm: Arm, cfg: Config, pl: Plan, work: Path, base: Path, original: Mapping[str, bytes],
              base_lint: int, started: set[tuple[str, str]], cands: list[dict], row: dict, session: Callable,
              launch: Callable, halted: Callable[[], bool], held: Callable[[], float], budget: Budget) -> None:
    approaches = list(arm.approaches)
    if arm.plans and not halted():  # diversity by idea: the model names the approaches, the fixed list is the fallback
        repo = work / "cand" / task.name / "plan"
        shutil.copytree(base, repo, symlinks=True)
        prompt = f"{task.prompt}\n\n{cfg.plan_prompt.replace('{n}', str(pl.candidates))}"
        timeout = budget.share(pl.candidates + 1, pl.plan_s, held())
        s, wall = session("plan", prompt, repo, timeout, read_only=True)  # N5 G622 b: the box binds its tree read-only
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
                            "read_only": True, "edited_the_tree": read_tree(repo) != original}

    def passed(c: dict) -> bool:
        """N5 G622 c, a frozen rule of both arms alike: stop at the first attempt that passes every visible check, on a
        task whose shipped tests ran and all passed only. Without them a tree that compiles is no pass: the arm runs
        its configured attempts (the model-written-test stratum keeps its search). A skipped shipped test is no pass."""
        t = c["eval"]["tests"]["shipped"]
        if cfg.stop_at_first_shipped_pass and clean(c) and t["run"] > 0 and t["passed"] == t["run"]:
            row["stop_reason"] = FIRST_PASS
            return True
        return False

    for name, text in approaches[:pl.candidates]:  # generation 0: one candidate per approach named in its prompt
        if halted():
            return
        if passed(launch(0, None, name, f"{task.prompt}\n\nApproach: {text}" if text else task.prompt)):
            return

    if arm.refine_rounds is None:  # the baseline: a further attempt on its latest tree until the budget is spent
        while not halted():
            parent = cands[-1]
            prompt = refine_prompt(task, parent, cfg)
            if (parent["tree_sha256"], _sha(prompt)) in started:
                row["stop_reason"] = "no new state: the next attempt would repeat one already run"
                return
            c = launch(parent["generation"] + 1, parent, "refine", prompt)
            if passed(c):
                return
            if clean(parent) and not c["step_changed"] and not c["session"]["timeout"]:
                row["stop_reason"] = "converged: all visible checks pass and an attempt changed nothing"
        return
    # breadth over repair: a bounded number of rounds, each candidate once, and only on a failure a prompt can carry.
    # Only the rule both arms share (passed) stops early: a clean candidate beside a failing one stops nothing here,
    # as it stops nothing in the baseline (Codex, G622 review)
    for rnd in range(1, arm.refine_rounds + 1):
        for parent in sorted((c for c in cands if c["generation"] == rnd - 1 and concrete(c, base_lint)), key=rank_key):
            if halted():
                return
            prompt = refine_prompt(task, parent, cfg)
            if (parent["tree_sha256"], _sha(prompt)) not in started and passed(launch(rnd, parent, "refine", prompt)):
                return
    if not row["stop_reason"]:
        row["stop_reason"] = "no refinement left: the rounds are used or no candidate has a failure to feed back"


def _task_of(finding: str) -> str:
    """The task a leak finding belongs to: <kind>/<task>/... or rows/<task>.json ('' = none)."""
    parts = Path(finding.rsplit(": ", 1)[0]).parts
    return parts[1].removesuffix(".json") if len(parts) > 1 else ""


OUTCOMES = ("pass", "fail", "timeout", "agent error")  # plan section 10: a task's outcome; all but pass are not solved
RERUN = "infrastructure failure: the whole row is rerun from its first task"


def solved(row: dict) -> bool:
    """Only a recorded pass is solved: a missing outcome (not reached, not scored, a broken row) is not."""
    return row.get("outcome") == "pass"


def run_loops(tasks: list[dict], arm: Arm, cfg: Config, sessions: Sessions, work: Path,
              clock: Callable[[], float] = time.monotonic, ruff: Path | None = None,
              failed: Callable[[], dict | None] | None = None,
              vram: Callable[[], int | None] | None = None) -> tuple[list[dict], dict[str, Path | None], dict | None]:
    """Every task, in the order given, through the arm's loop: the rows, each task's final tree, and the proof of an
    infrastructure failure (failed() after each task: the server died), which ends the row where it is. Nothing is
    scored here. A task that failed, broke or was not reached stays in the output. vram(): the device's peak memory
    since its last call (e2e1.VramSampler.window), recorded per task as peak_vram_mib (plan rule E)."""
    rows: list[dict] = []
    finals: dict[str, Path | None] = {}
    stopped, infra = "", None
    if vram:
        vram()  # the bring-up's peak is no task's
    for t in tasks:
        if stopped:
            rows.append({"name": t["name"], "arm": arm.name, "skipped": stopped})
            continue
        row, finals[t["name"]] = run_loop(public(t), arm, cfg, sessions, work, clock, ruff)
        row["shipped_tests"] = any(re.fullmatch(r"test.*\.py", Path(n).name) for n in t["files"])
        row["peak_vram_mib"] = vram() if vram else None  # [measured] nvidia-smi every 2 s, the whole device
        rows.append(row)
        (work / "rows").mkdir(parents=True, exist_ok=True)
        (work / "rows" / f"{t['name']}.json").write_text(json.dumps(row, indent=1) + "\n")
        print(f"evolve: {arm.name}: {t['name']}: {row['candidate_count']} candidates, {row['generations']} generations, "
              f"{row['distinct_diffs']} distinct diffs, {row['wall_s']} s: {row['stop_reason']}", flush=True)
        infra = failed() if failed else None
        if infra:
            stopped = RERUN
        elif row["outside_connects"] or not row["strace_present"]:
            stopped = "the run stopped"
    return rows, finals, infra


def seal(tasks: list[dict], rows: list[dict], finals: Mapping[str, Path | None], cfg: Config, work: Path,
         canary: str) -> dict:
    """The loops are over: nothing below is seen by a session or an evaluation. Every byte under the work directory is
    searched for the canary; each task that can be scored has its final tree copied to <work>/sealed/<task> and
    hashed. A task that cannot gets its outcome here (timeout, agent error). No hidden test is read here (plan rule
    A): score_sealed searches for them. Returns the seal (also <work>/seal.json): the tree hashes the scorer checks
    before it runs."""
    hits = canary_hits(work, canary)
    trees: dict[str, str] = {}
    for t, row in zip(tasks, rows, strict=True):
        if "skipped" in row:
            continue
        final = finals.get(t["name"])
        if hits:
            row.update(success=False, outcome="agent error",
                       why="the row's canary is in the loop's files: the row is invalid, nothing is scored")
        elif row["outside_connects"] or not row["strace_present"]:
            row.update(success=False, outcome="agent error",
                       why="a session connected outside loopback (or left no strace log)")
        elif final is None and not row["timeout"]:
            row.update(success=False, outcome="agent error", why="loop error" if "error" in row else "no candidate")
        elif row["timeout"] or final is None:  # final is None only with a timeout here (the branch above)
            row.update(success=False, outcome="timeout", why="timeout")
        else:
            dest = work / "sealed" / t["name"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(final, dest, symlinks=True)
            trees[t["name"]] = tree_sha256(read_tree(dest))
            row.update(success=None, why="sealed: not scored yet")
    out = {"format": "carthage-evolve-seal/1", "trees": trees, "seal_sha256": _sha(json.dumps(trees, sort_keys=True)),
           "canary_sha256": _sha(canary), "canary_hits": hits,
           "over_budget": [r["name"] for r in rows if (r.get("budget") or {}).get("over")]}
    (work / "seal.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


def seal_problems(work: Path, sealed: dict) -> list[str]:
    """Why a row may not be scored ([] = it may): its seal is not the one written, a sealed tree changed, or the
    scorer has already run on it."""
    scorer, why = scorer_dir(work), []
    if not (work / "seal.json").exists() or json.loads((work / "seal.json").read_text()) != sealed:
        return ["not sealed: no seal.json equal to the record's seal"]
    if sealed["seal_sha256"] != _sha(json.dumps(sealed["trees"], sort_keys=True)):
        why.append("the seal's hash is not its trees'")
    for name, sha in sealed["trees"].items():
        dest = work / "sealed" / name
        if not dest.is_dir() or tree_sha256(read_tree(dest)) != sha:
            why.append(f"{name}: the sealed tree is not the one hashed")
    if scorer_invocations(work) or (work / "score").exists():
        why.append("already scored: the scorer runs once per row")
    if not (scorer / "canary.json").exists():
        why.append("no canary")
    if (scorer / "scoring_set.json").exists():
        why.append("a scoring set is on disk before the score step: the hidden tests are written by it only")
    return why


def scorer_invocations(work: Path) -> int:
    """How many times the scorer was started on this row (one line each in the scorer's own log)."""
    log = scorer_dir(work) / "invocations.jsonl"
    return len(log.read_text().splitlines()) if log.exists() else 0


def score_sealed(rows: list[dict], work: Path, sealed: dict, tasks: list[dict], min_line_chars: int) -> int:
    """The scorer: the hidden tests (the canaried copies) on a copy of each sealed tree, as the plain row scores it
    (e2e1.check_hidden), once per row. Refused if the seal does not hold or the scorer ran before. The hidden tests
    reach the disk here first (plan rule A): the loop's directories are searched for them (a task whose directories
    hold one is an agent error, not scored), each sealed tree is copied and hashed against the seal, and only then is
    the scoring set written. It returns the row's scorer invocation count and writes outcomes into the rows only."""
    why = seal_problems(work, sealed)
    if why:
        raise SystemExit(f"score: {work.name} is refused: " + "; ".join(why))
    scorer = scorer_dir(work)
    protect(scorer)
    names = {t["name"] for t in tasks}
    leaks = hidden_leaks(work, tasks, min_line_chars, False)
    stray = [f for f in leaks if _task_of(f) not in names]  # not in one task's directories: every task is suspect
    for row in rows:
        own = [f for f in leaks if _task_of(f) == row.get("name")] + stray
        if own and "skipped" not in row and not sealed["canary_hits"]:
            row.update(success=False, outcome="agent error", hidden_leak=own,
                       why="hidden test material in the loop's directories: not scored")
    todo = [row for row in rows if row.get("name") in sealed["trees"] and "skipped" not in row and "hidden_leak" not in row]

    def changed(row: dict) -> bool:
        return tree_sha256(read_tree(work / "score" / row["name"])) != sealed["trees"][row["name"]]

    # every private copy is made and hashed against the seal before the first hidden test runs: a tree that changed
    # between the check above and its copy stops the row with nothing executed and nothing to look at
    for row in todo:
        (work / "score").mkdir(exist_ok=True)
        shutil.copytree(work / "sealed" / row["name"], work / "score" / row["name"], symlinks=True)
    bad = [row["name"] for row in todo if changed(row)]
    if bad:
        shutil.rmtree(work / "score")
        raise SystemExit(f"score: {work.name} is refused: " + "; ".join(f"{n}: the scoring copy is not the sealed tree" for n in bad))
    write_scoring_set(tasks, scorer)
    marked = {t["name"]: t for t in json.loads((scorer / "scoring_set.json").read_text())["tasks"]}
    with (scorer / "invocations.jsonl").open("a") as f:
        f.write(json.dumps({"seal_sha256": sealed["seal_sha256"], "tasks": sorted(sealed["trees"])}) + "\n")
    for row in todo:
        if changed(row):  # and once more, immediately before this copy is executed
            raise SystemExit(f"score: {work.name} is refused: {row['name']}: the scoring copy is not the sealed tree")
        ok, text = e2e1.check_hidden(marked[row["name"]], work / "score" / row["name"])
        row.update(success=ok, why=text,
                   outcome="pass" if ok else "timeout" if text.startswith(e2e1.HIDDEN_TIMED_OUT) else "fail")
    return scorer_invocations(work)


def run_arm(tasks: list[dict], arm: Arm, cfg: Config, sessions: Sessions, work: Path,
            clock: Callable[[], float] = time.monotonic, ruff: Path | None = None) -> list[dict]:
    """One row in one process (the unit tests' form): the scoring set, the loops, the seal, the scorer. The command
    line keeps the scorer apart (run, then score after the last row of the queue)."""
    canary = make_canary(scorer_dir(work))
    rows, finals, _ = run_loops(tasks, arm, cfg, sessions, work, clock, ruff)
    score_sealed(rows, work, seal(tasks, rows, finals, cfg, work, canary), tasks, cfg.leak_line_min_chars)
    return rows


def with_rerun(run_once: Callable[[int], dict]) -> dict:
    """A row and its one rerun (plan section 10): run_once(attempt) gives a record whose infrastructure_failure is None
    or the proof. After a failure the whole row runs once more, from its first task, in a directory of its own; the
    first attempt stays in the record, whole. A second failure is not rerun: the record keeps it and is invalid."""
    first = run_once(1)
    if not first.get("infrastructure_failure"):
        return {**first, "attempt": 1, "attempts": [_attempt(1, first)]}
    second = run_once(2)
    return {**second, "attempt": 2, "attempts": [_attempt(1, first), _attempt(2, second)], "earlier_attempts": [first]}


def _attempt(n: int, record: dict) -> dict:
    return {"attempt": n, "infrastructure_failure": record.get("infrastructure_failure"),
            "tasks_reached": sum("skipped" not in r for r in record.get("tasks", []))}


# ---------------------------------------------------------------- the record

def header(arm: str, engine: str, cfg: Config, suite_sha256: str, task_order: list[str], variant: tuple[str, ...],
           task_set: str = "eval") -> dict:
    return {"format": "carthage-evolve/2", "arm": arm, "engine": engine, "suite": "e2e2" if task_set == "eval" else cfg.dry_file,
            "set": task_set, "suite_sha256": suite_sha256,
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

SERVER_DOWN = "the server did not start"


def startup_failure(e: Any, tasks: list[dict], arm: str, aw: Path, claude: str) -> tuple[list[dict], dict, dict, dict, Path]:
    """An attempt whose server died in its bring-up (e2e1.ServerStartFailure): an infrastructure failure, void and run
    once more like any other (plan rule C). No task was reached; the proof is the start-up error with the log's tail."""
    text = str(e)
    (aw / "startup_failure.txt").write_text(text + "\n")
    rows = [{"name": t["name"], "arm": arm, "skipped": RERUN} for t in tasks]
    infra = {"what": SERVER_DOWN, "error": text[-2000:], "server_log_tail": text.splitlines()[-40:]}
    facts = {"claude_version": _version([claude, "--version"]), "server_cmd": e.cmd, "server_load_s": None}
    return rows, {}, infra, facts, e2e1.server_binary(e.cmd)


OOM = re.compile(r"out of memory|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED", re.IGNORECASE)


def server_oom(log_text: str) -> list[str]:
    """The server's lines that say it ran out of device memory (CUDA's and cuBLAS's names for it; llama.cpp's
    cudaMalloc failures end in the same words). A row with one is invalid (plan rule E)."""
    return [ln.strip() for ln in log_text.splitlines() if OOM.search(ln)][:10]


def late_failure(infra: dict | None, st: Any) -> dict | None:
    """The infrastructure failure of a row once its stack is left: the proof run_loops gave, or, with none, the
    server's exit code as the teardown found it (e2e1.Stack.server_rc: not None = it had exited by itself). That is
    the exit the poll after the last task could not see."""
    if infra or st.server_rc is None:
        return infra
    return {"what": "the server process had exited when the row ended", "rc": st.server_rc,
            "server_log_tail": st.log.read_text(errors="replace").splitlines()[-40:]}


class ClaudeSessions:
    """The loop's sessions on the harness's own bring-up (e2e1.stack, N5 G564): each one is the harness's session,
    unscored, with a throwaway HOME of its own."""

    def __init__(self, st: Any, variant: tuple[str, ...]) -> None:
        self.st, self.variant = st, variant

    def run(self, name: str, prompt: str, repo: Path, timeout: float, read_only: bool = False) -> dict:
        env = self.st.env(self.st.work / "home" / name, self.variant)
        return self.st.session(name, prompt, repo, env, timeout, None, self.variant, scored=False, read_only=read_only)

    def failure(self) -> dict | None:
        """The proof of an infrastructure failure, or None: the server process has exited by itself (its code and its
        log's tail). A GPU lost under a server that stays up is not detected here."""
        rc = self.st.server.poll()
        if rc is None:
            return None
        return {"what": "the server process exited", "rc": rc,
                "server_log_tail": self.st.log.read_text(errors="replace").splitlines()[-40:]}

    def facts(self) -> dict:
        """The run's reproducibility fields, as e2e1.py records them."""
        st = self.st
        env = st.env(st.work / "home" / "facts", self.variant)
        return {"claude_version": _version([st.claude, "--version"], env),
                "server_cmd": st.cmd, "server_load_s": round(st.load_s, 1), "pinned_date": e2e1.PINNED_DATE,
                "claude_cmd": e2e1.claude_cmd("claude", "<prompt>", Path("<strace.log>"), self.variant),
                "claude_env": sorted(k for k in env if k not in ("PATH", "LANG", "TERM")),
                "proxy_requests": len(st.proxy.requests), "proxy_failures": st.proxy.failures}


# ---------------------------------------------------------------- the run manifest (plan section 10, record)

def _version(cmd: list[str], env: Mapping[str, str] | None = None) -> str:
    """A tool's own version line ('' when it gives none)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return ((r.stdout or r.stderr).strip().splitlines() or [""])[0]


def model_identity(engine: str) -> dict:
    """The model file of an engine: its name, size and modification time, and its digest (the fake engine loads none):
    a .cbin's converter digest, or the whole file's hash, cached (e2e1.model_digest says which, N5 G603 g)."""
    model = e2e1.model_file(engine)
    if model is None:
        return {"name": "none: the fake engine loads no model", "size": 0, "mtime_ns": 0, "sha256": None}
    s = model.stat()
    digest = e2e1.model_digest(model)
    return {"name": model.name, "size": s.st_size, "mtime_ns": s.st_mtime_ns, "sha256": digest["sha256"],
            "digest": digest}


def run_sources(eval_file: Path, dry_file: Path, config: Path) -> list[Path]:
    """The files a row depends on (tree_identity hashes each, by its name): the loop, the harness and its relay, both
    task sets, the config, and the lessons file a session may load (Codex round 4, #2)."""
    return [Path(__file__).resolve(), E2E1_PY, E2E1_PY.with_name("net_relay.py"), eval_file, dry_file, config,
            e2e1.LESSONS_FILE]


def tree_identity(sources: list[Path]) -> dict:
    """The source tree: the commit, whether the checkout differs from it, and the hash of each file a row depends on."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    files = {p.name: e2e1.file_sha256(p) for p in sources}
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")), "sources": files,
            "sources_sha256": _sha(json.dumps(files, sort_keys=True))}


def host_identity(engine: str) -> dict:
    """The host: its machine and kernel, its name by hash only, and the GPU of a real engine's row."""
    gpu = "none: the fake engine uses no GPU" if engine == "fake" else \
        _version(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    return {"machine": platform.machine(), "kernel": platform.release(), "cpus": os.cpu_count(), "gpu": gpu,
            "host_sha256": _sha(platform.node())}


def log_checksums(work: Path) -> list[dict]:
    """Every raw log of the row, with its size and hash: the files directly in the work directory (the request and
    response log raw_turns.jsonl, the server's stderr, each session's client output and strace log) and the rows."""
    files = [p for p in sorted(work.iterdir()) if p.is_file()] + sorted((work / "rows").glob("*.json"))
    return [{"file": str(p.relative_to(work)), "bytes": p.stat().st_size, "sha256": e2e1.file_sha256(p)} for p in files]


def manifest(engine: str, cfg: Config, tasks: list[dict], sources: list[Path], binary: Path, claude_version: str,
             ruff: Path | None, work: Path, mounts: list, crashes: list[dict], binary_sha256: str | None = None) -> dict:
    """binary_sha256: the running image's digest taken at the check after start (e2e1.server_sha256); without one the
    binary file is hashed here."""
    distinct = [list(m) for m in dict.fromkeys(tuple(tuple(b) for b in m) for m in mounts)]
    return {"format": "carthage-evolve-manifest/1",
            "binary": {"name": binary.name, "sha256": binary_sha256 or e2e1.file_sha256(binary)},
            "model": model_identity(engine),
            "tree": tree_identity(sources), "config_sha256": cfg.sha256, "prompts_sha256": prompts_sha256(cfg, tasks),
            "host": host_identity(engine),
            "tools": {"claude": claude_version, "python": platform.python_version(),
                      "bwrap": _version(["bwrap", "--version"]), "strace": _version(["strace", "-V"]),
                      "ruff": _version([str(ruff), "--version"]) if ruff else "none: no ruff on this host"},
            "mounts": [[list(b) for b in m] for m in distinct],
            "mounts_exposed": sorted({x for m in distinct for x in e2e1.exposed([list(b) for b in m], e2e1.PROTECTED)}),
            "logs": log_checksums(work), "crashes": crashes}


RECORD_FIELDS = ("format", "arm", "engine", "set", "suite_sha256", "task_order", "config_sha256", "budget_s", "manifest",
                 "seal", "tasks", "attempt", "attempts", "invalid", "scored", "scorer_invocations", "started_ns", "ended_ns")
MANIFEST_FIELDS: dict[str, tuple[str, ...]] = {
    "format": (), "binary": ("name", "sha256"), "model": ("name", "size", "mtime_ns"),
    "tree": ("commit", "dirty", "sources_sha256"), "config_sha256": (), "prompts_sha256": (),
    "host": ("machine", "kernel", "host_sha256"), "tools": ("claude", "python", "bwrap", "strace", "ruff"),
    "mounts": (), "mounts_exposed": (), "logs": (), "crashes": ()}
NOT_EMPTY = ("mounts", "logs")  # a row without a box or without a log did not run


def check_complete(record: dict) -> list[str]:
    """The fields a row's record lacks ([] = complete): the record's own, the manifest's, a log without its checksum,
    a candidate without the evidence that selected it."""
    def absent(d: Any, k: str) -> bool:
        return not isinstance(d, dict) or k not in d or d[k] is None or d[k] == ""
    missing = [k for k in RECORD_FIELDS if absent(record, k)]
    m = record.get("manifest")
    no_box = (record.get("infrastructure_failure") or {}).get("what") == SERVER_DOWN  # no session, so no box, ran
    for key, inner in MANIFEST_FIELDS.items():
        if not isinstance(m, dict) or absent(m, key) or (key in NOT_EMPTY and not m[key] and not (key == "mounts" and no_box)):
            missing.append(f"manifest.{key}")
        else:
            missing += [f"manifest.{key}.{k}" for k in inner if absent(m[key], k)]
    if isinstance(m, dict):
        missing += [f"manifest.logs[{i}].{k}" for i, log in enumerate(m.get("logs") or [])
                    for k in ("file", "bytes", "sha256") if absent(log, k)]
    for k in ("trees", "seal_sha256", "canary_sha256", "canary_hits", "over_budget"):
        if not absent(record, "seal") and absent(record["seal"], k):
            missing.append(f"seal.{k}")
    for row in record.get("tasks") or []:
        if "skipped" in row:
            continue
        missing += [f"tasks.{row.get('name')}.{k}" for k in ("budget", "tokens", "eval_cpu_s", "request_s") if absent(row, k)]
        missing += [f"tasks.{row.get('name')}.candidates[{c.get('index')}].evidence"
                    for c in row.get("candidates") or [] if c.get("evidence") not in EVIDENCE.values()]
    return missing


def invalid_reasons(record: dict) -> list[str]:
    """Why a row cannot enter a verdict ([] = it can): the canary was found, a task ran past its budget and the
    tolerance, the rerun failed too, the scorer did not run exactly once on a scored row, the server ran out of
    device memory, or a real engine's task has no device-memory reading."""
    why = [f"the canary was found in {len(record['seal']['canary_hits'])} file(s) of the loop"] \
        if record["seal"]["canary_hits"] else []
    why += [f"{name}: past its budget and the tolerance" for name in record["seal"]["over_budget"]]
    if record.get("infrastructure_failure"):
        why.append("infrastructure failure, in the rerun as well" if record.get("attempt") == 2 else "infrastructure failure")
    if record.get("scored") and record.get("scorer_invocations") != 1:
        why.append(f"the scorer ran {record.get('scorer_invocations')} times on this row, not once")
    if record.get("server_oom"):
        why.append(f"the server ran out of device memory: {record['server_oom'][0]}")
    if record.get("engine") != "fake":  # the fake engine uses no GPU and runs no sampler (e2e1.stack): exempt
        why += [f"{t['name']}: no device-memory reading during the task (nvidia-smi gave none)"
                for t in record.get("tasks", []) if "skipped" not in t and t.get("peak_vram_mib") is None]
    return why


def write_row(record: dict, out: Path, subs: list[tuple[str, str]], needles: list[str] | None = None) -> None:
    """write_record, refused for a row whose record lacks a field."""
    missing = check_complete(record)
    if missing:
        raise SystemExit(f"refusing to write {out}: the record is incomplete, it lacks {', '.join(missing)}")
    write_record(record, out, subs, needles)


# ---------------------------------------------------------------- the decision rule (plan section 10)

MIN_GAIN = 3  # b - c at least, in each pair: above the largest spread between exact repeats on this task set (1 task)
MAX_LOST = 1  # c at most, in each pair
ALPHA = Fraction(1, 10)  # the sign test's level


def sign_test_p(b: int, c: int) -> Fraction:
    """The exact two-sided sign test on b discordant tasks one way and c the other: twice the binomial(b + c, 1/2)
    tail at min(b, c), at most 1."""
    n = b + c
    return min(Fraction(1), Fraction(2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)), 2 ** n))


def decide(pairs: list[tuple[Mapping[str, bool], Mapping[str, bool]]]) -> dict:
    """The rule, a pure function of four rows: pairs = two (baseline, search) pairs, each row a map task -> solved.
    Per pair: b = tasks only search solves, c = tasks only the baseline solves. A gain is accepted only if, in both
    pairs, b - c >= 3 and c <= 1, and the exact two-sided sign test on the pooled discordant tasks gives p <= 0.10.
    Pooling (plan rule B): d_t = (S1_t - B1_t) + (S2_t - B2_t), solved = 1; wins #{d_t > 0}, losses #{d_t < 0}, a
    task with d_t = 0 is dropped (votes[t] below is d_t: +1 per pair only search solves it, -1 per pair only the
    baseline does)."""
    if len(pairs) != 2:
        raise ValueError("the rule is defined on two pairs")
    names = sorted(pairs[0][0])
    if any(sorted(row) != names for pair in pairs for row in pair):
        raise ValueError("the four rows are not on the same tasks")
    votes = dict.fromkeys(names, 0)
    per = []
    for base, search in pairs:
        b = [t for t in names if search[t] and not base[t]]
        c = [t for t in names if base[t] and not search[t]]
        for t in b:
            votes[t] += 1
        for t in c:
            votes[t] -= 1
        per.append({"b": len(b), "c": len(c), "search_only": b, "baseline_only": c,
                    "holds": len(b) - len(c) >= MIN_GAIN and len(c) <= MAX_LOST})
    discordant = {t for p in per for t in p["search_only"] + p["baseline_only"]}
    pooled_b, pooled_c = sum(v > 0 for v in votes.values()), sum(v < 0 for v in votes.values())
    p = sign_test_p(pooled_b, pooled_c)
    accept = all(x["holds"] for x in per) and p <= ALPHA
    return {"accept": accept, "verdict": "gain accepted" if accept else "no gain shown", "pairs": per,
            "pooled": {"search": pooled_b, "baseline": pooled_c, "ties_dropped": sorted(t for t in discordant if not votes[t])},
            "p": f"{p.numerator}/{p.denominator}", "p_float": round(float(p), 6), "tasks": len(names),
            "rule": f"both pairs: b - c >= {MIN_GAIN} and c <= {MAX_LOST}; exact two-sided sign test on the pooled "
                    f"discordant tasks: p <= {float(ALPHA)}",
            "power": "low: a true gain of 2 tasks does not pass this rule"}


SAME = ("set", "suite_sha256", "config_sha256", "engine", "variant", "task_order", "budget_s")
SAME_MANIFEST = (("binary", "sha256"), ("model", "name"), ("model", "size"), ("model", "mtime_ns"), ("model", "sha256"),
                 ("tree", "commit"), ("tree", "sources_sha256"), ("prompts_sha256", ""), ("host", "host_sha256"),
                 ("host", "gpu"), ("tools", "claude"), ("tools", "python"), ("tools", "bwrap"), ("tools", "strace"),
                 ("tools", "ruff"))


def outcome_problems(label: str, rec: dict, scored: bool) -> list[str]:
    """Each task without one of the four outcomes (finding 1 of Codex round 2): skipped, not reached, or with no
    result. Before scoring (scored False), a sealed task is waiting for its outcome and is not one of them."""
    return [f"{label}: {t.get('name')}: no outcome ({t.get('skipped') or t.get('outcome') or 'not scored'})"
            for t in rec["tasks"] if t.get("outcome") not in OUTCOMES
            and (scored or t.get("name") not in rec["seal"]["trees"])]


def row_problems(label: str, rec: dict, scored: bool) -> list[str]:
    """Why one record cannot be part of the experiment ([] = it can): incomplete, invalid, not scored exactly once
    (scored: the verdict's rows), a task without an outcome, its rows not its task order, a task past its budget and
    the tolerance, or a box that showed what it must not."""
    missing = check_complete(rec)
    if missing:
        return [f"{label}: incomplete record ({', '.join(missing)})"]
    why = []
    if scored and (rec["scored"] is not True or rec["scorer_invocations"] != 1):
        why.append(f"{label}: scorer invocations {rec['scorer_invocations']}, not 1")
    why += [f"{label}: {x}" for x in [*rec["invalid"], *invalid_reasons(rec)] if "scorer ran" not in x]
    if [t.get("name") for t in rec["tasks"]] != rec["task_order"]:
        why.append(f"{label}: its rows are not its task_order")
    why += outcome_problems(label, rec, scored)
    why += [f"{label}: {t['name']}: {t['budget']['wall_s']} s of a {t['budget']['budget_s']} s budget"
            for t in rec["tasks"] if "skipped" not in t and t["budget"]["wall_s"] >
            t["budget"]["budget_s"] * (1 + t["budget"]["tolerance"])]
    if rec["manifest"]["mounts_exposed"]:
        why.append(f"{label}: a box showed what it must not")
    return why


def match_problems(rows: list[tuple[str, dict]]) -> list[str]:
    """Why complete records are not one matched experiment ([] = they are): a plan field or a manifest field that
    differs from the first row's, the same row given twice (a row's canary is its own), or evaluation rows without
    the whole frozen suite, in its order, under its hash. The score step and the verdict both apply it."""
    first_label, first = rows[0]
    why = []
    for label, rec in rows[1:]:
        why += [f"{label}: {k} differs from {first_label}" for k in SAME if rec.get(k) != first.get(k)]
        why += [f"{label}: manifest {a}{'.' + b if b else ''} differs from {first_label}" for a, b in SAME_MANIFEST
                if (rec["manifest"][a].get(b) if b else rec["manifest"][a]) !=
                (first["manifest"][a].get(b) if b else first["manifest"][a])]
    for i, (label, rec) in enumerate(rows):
        why += [f"{label}: the same row as {other}" for other, earlier in rows[:i]
                if rec["seal"]["canary_sha256"] == earlier["seal"]["canary_sha256"]][:1]
    if any(rec["set"] == "eval" for _, rec in rows):
        evaluation, eval_sha, _ = eval_suite()
        names = [t["name"] for t in evaluation]
        why += [f"{label}: not the complete evaluation suite ({len(rec['task_order'])} tasks; the suite is "
                f"{len(names)}, in its order, under its hash)" for label, rec in rows
                if rec["task_order"] != names or rec["suite_sha256"] != eval_sha]
    return why


RUN_ORDER = ("baseline", "evolve", "evolve", "baseline")  # plan rule D: B1, S1, S2, B2 (counterbalanced)


def order_problems(slots: list[tuple[str, dict]]) -> list[str]:
    """The rows in their places B1, S1, S2, B2 ran in that order, one at a time ([] = they did)."""
    return [f"{label}: started before {prev} ended: the run order is B1, S1, S2, B2, one row at a time"
            for (prev, a), (label, b) in zip(slots, slots[1:], strict=False) if b["started_ns"] < a["ended_ns"]]


def verdict_problems(pairs: list[tuple[dict, dict]]) -> list[str]:
    """Why four records give no verdict ([] = they do): a row that is refused by row_problems or is the wrong arm in
    its place; rows that are not one matched experiment (match_problems); or rows not run as B1, S1, S2, B2."""
    why = []
    rows = [(f"pair {i + 1} {place}", rec, arm) for i, pair in enumerate(pairs)
            for place, rec, arm in zip(("baseline", "search"), pair, ("baseline", "evolve"), strict=True)]
    for label, rec, arm in rows:
        found = row_problems(label, rec, True)
        if not check_complete(rec) and rec["arm"] != arm:
            found.insert(0, f"{label}: the record is the {rec['arm']} arm")
        why += found
    if why:
        return sorted(set(why), key=why.index)
    labelled = [(label, rec) for label, rec, _ in rows]
    return match_problems(labelled) + order_problems([labelled[0], labelled[1], labelled[3], labelled[2]])


def verdict_of(pairs: list[tuple[dict, dict]]) -> dict:
    """The verdict over two (baseline, search) pairs of scored records, or the reasons there is none. A row whose
    replacement attempt failed as well is invalid and the experiment shows no gain (plan rule C). The two strata
    (tasks with a shipped test, tasks without) are counts only: no claim rests on them."""
    why = verdict_problems(pairs)
    void = [f"pair {i + 1} {place}" for i, pair in enumerate(pairs) for place, rec in zip(("baseline", "search"), pair, strict=True)
            if rec.get("attempt") == 2 and rec.get("infrastructure_failure")]
    if void:
        return {"verdict": "no gain shown", "accept": False, "refused": why,
                "why": f"{', '.join(void)}: the replacement attempt failed as well (plan rule C)"}
    if why:
        return {"verdict": "no verdict: the rows are refused", "accept": False, "refused": why}
    names = pairs[0][0]["task_order"]
    solved_by: list[tuple[Mapping[str, bool], Mapping[str, bool]]] = [
        ({t["name"]: solved(t) for t in base["tasks"]}, {t["name"]: solved(t) for t in search["tasks"]})
        for base, search in pairs]
    out = decide(solved_by)
    shipped = {t["name"]: bool(t.get("shipped_tests")) for t in pairs[0][0]["tasks"]}
    strata = {}
    for label, want in (("with a shipped test", True), ("without a shipped test", False)):
        part = [n for n in names if shipped.get(n, False) is want]
        strata[label] = {"tasks": len(part), "pairs": [{"b": sum(n in p["search_only"] for n in part),
                                                       "c": sum(n in p["baseline_only"] for n in part)} for p in out["pairs"]]}
    return {**out, "set": pairs[0][0]["set"], "refused": [], "strata_counts_only": strata,
            "solved": [[sum(m.values()) for m in pair] for pair in solved_by],
            "note": "a dry run: no claim about the evaluation tasks" if pairs[0][0]["set"] != "eval" else ""}


# ---------------------------------------------------------------- the command line

def _subs(work: Path) -> list[tuple[str, str]]:
    subs = substitutions(work, Path.home(), host_email())
    tmp = tempfile.gettempdir()
    return subs if tmp == "/tmp" else sorted([*subs, (tmp, "<scratch>")], key=lambda x: -len(x[0]))


def _needles(work: Path, subs: list[tuple[str, str]], canary: str) -> list[str]:
    return [*(s for s, _ in subs), os.environ.get("USER", ""), str(work.parent), canary]


def _canary(aw: Path) -> str:
    return json.loads((scorer_dir(aw) / "canary.json").read_text())["canary"]


NOT_DIRECTLY_UNDER = (Path("/tmp"), Path("/var/tmp"))  # standing rule: E2E work directories are nested deeper


def cmd_run(a: argparse.Namespace) -> None:
    parent = a.work.resolve().parent
    if parent in NOT_DIRECTLY_UNDER:  # its parent is one of the leak needles, and /tmp is in every box's relay mount
        raise SystemExit(f"--work {a.work}: an E2E work directory is never directly under {parent}: give a nested "
                         "path such as /var/tmp/carthage-e2e/<row>")
    cfg, variant = load_config(a.config), e2e1.parse_variant(a.variant)
    e2e1.refuse_task_names(variant)  # as e2e1's own command line does, before anything is created (Codex round 6)
    require_frozen(cfg, a.engine, a.set)
    if a.set == "eval" and a.tasks:
        raise SystemExit("--tasks is refused with --set eval: an evaluation row is the whole suite (a subset is a dry "
                         "run, and dry runs use --set dry)")
    evaluation, eval_sha, eval_file = eval_suite()
    dry, dry_sha, dry_file = dry_suite(cfg)
    protect(eval_file, dry_file)
    # every group of both sets, the hidden tests' names too, before anything is created (Codex on the merge: a name
    # caught only at scoring has already been sent to the model); the whole config file (hygiene_texts)
    found = prompt_hygiene(cfg, evaluation)
    if found:
        raise SystemExit("the config names something of the evaluation set: " + "; ".join(found))
    shared = overlap(dry, evaluation, PUBLIC)
    if shared:
        raise SystemExit(f"{cfg.dry_file} is not disjoint from the evaluation set: " + "; ".join(shared))
    heldout, _, heldout_file = heldout_suite()
    found = heldout_hygiene(cfg, heldout) + overlap(dry, heldout, PUBLIC)  # score: the dry-run set's hidden groups
    if found:
        raise SystemExit("the config or the dry-run set names something of the held-out set: " + "; ".join(found))
    suite, suite_sha = (evaluation, eval_sha) if a.set == "eval" else (dry, dry_sha)
    for f in (eval_file, dry_file, heldout_file):
        check_layout(a.work, f)
    wanted = [x for x in a.tasks.split(",") if x]
    if set(wanted) - {t["name"] for t in suite}:
        raise SystemExit(f"unknown tasks: {sorted(set(wanted) - {t['name'] for t in suite})}")
    tasks = [t for t in suite if not wanted or t["name"] in wanted]  # the set's order, whatever --tasks' is
    names = [t["name"] for t in tasks]
    if a.work.exists():
        raise SystemExit(f"{a.work} exists: give a fresh throwaway directory")
    a.work.mkdir(parents=True)
    work = a.work.resolve()
    subs = _subs(work)
    e2e1.SUBS[:] = subs  # e2e1.snippet() scrubs with it before it truncates
    claude, ruff = e2e1.find_claude(), find_ruff()
    sources = run_sources(eval_file, dry_file, a.config.resolve())
    canaries: list[str] = []

    def run_once(attempt: int) -> dict:
        aw = work / f"a{attempt}"
        aw.mkdir()
        canaries.append(make_canary(scorer_dir(aw)))
        first_mount = len(e2e1.MOUNT_LOG)
        st: Any = None
        binary_sha256: str | None = None
        try:
            with e2e1.stack(a.engine, aw, a.fake_text, claude, thinking=cfg.thinking) as st:
                sessions = ClaudeSessions(st, variant)
                rows, finals, infra = run_loops(tasks, arm_of(a.arm, cfg), cfg, sessions, aw, ruff=ruff,
                                                failed=sessions.failure, vram=st.vram.window if st.vram else None)
                facts = sessions.facts()
                # the real server, past setpriv and any link (N5 G621 a); with a checked image (kat) its path and
                # digest as they were at the check after start, never the configured path resolved again
                binary, binary_sha256 = e2e1.server_identity(st)
            infra = late_failure(infra, st)
        except e2e1.ServerStartFailure as e:  # raised by the bring-up only: the server died before the first task
            st = None
            rows, finals, infra, facts, binary = startup_failure(e, tasks, a.arm, aw, claude)
            binary_sha256 = None
        log = aw / "server.err" if st is None else st.log
        log_text = log.read_text(errors="replace") if log.exists() else ""
        sealed = seal(tasks, rows, finals, cfg, aw, canaries[-1])
        crashes = [{"task": r["name"], "error": r["error"]} for r in rows if "error" in r] + ([infra] if infra else [])
        record = {**header(a.arm, a.engine, cfg, suite_sha, names, variant, a.set), "budget_s": cfg.budget_s, **facts,
                  "thinking": cfg.thinking if a.engine == "kat" else None,  # the KAT server's setting only (G621 c)
                  "peak_vram_mib": None if st is None else st.peak_vram_mib,
                  "server_stderr_tail": log_text.splitlines()[-40:], "server_oom": server_oom(log_text),
                  "lint_tool": str(ruff) if ruff else None, "infrastructure_failure": infra,
                  "manifest": manifest(a.engine, cfg, tasks, sources, binary, facts["claude_version"], ruff, aw,
                                       e2e1.MOUNT_LOG[first_mount:], crashes, binary_sha256),
                  "seal": sealed, "scored": False, "scorer_invocations": 0,
                  "totals": {k: sum(row.get(k) or 0 for row in rows)
                             for k in ("candidate_count", "sessions", "distinct_diffs", "distinct_behaviours")},
                  "tasks": rows}
        record["server_sha256"] = record["manifest"]["binary"]["sha256"]
        record["model_sha256"] = record["manifest"]["model"]["sha256"]
        return record

    started = time.time_ns()  # plan rule D: the verdict checks the rows ran one at a time, as B1, S1, S2, B2
    record = with_rerun(run_once)
    record.update(started_ns=started, ended_ns=time.time_ns())
    record["invalid"] = invalid_reasons(record)
    (work / "row.json").write_text(json.dumps(record, indent=1) + "\n")
    write_row(record, a.out, subs, [*_needles(work, subs, ""), *canaries])
    state = "INVALID (" + "; ".join(record["invalid"]) + ")" if record["invalid"] else "sealed"
    print(f"evolve: {a.arm}: {len(record['seal']['trees'])} of {len(tasks)} tasks {state}, attempt {record['attempt']}, "
          f"not scored; wrote {a.out}")


QUEUE_ROWS = {"baseline": 2, "evolve": 2}  # plan section 10: the decision is over two pairs, scored together


def is_eval_row(record: dict, eval_names: set[str]) -> bool:
    """A row is an evaluation row unless it says `dry` and none of its tasks has the name of an evaluation task."""
    return record.get("set") != "dry" or bool(set(record["task_order"]) & eval_names)


def queue_problems(rows: list[tuple[Path, dict]], eval_names: set[str]) -> list[str]:
    """Why a queue may not be scored ([] = it may), from its shape alone. Evaluation rows are scored only as the whole
    queue: four distinct rows, two per arm (fewer would show hidden-test outcomes before the last row has run). A
    dry-run queue may have any number of rows: its outcomes say nothing about the 32 tasks. One queue, one set."""
    why = []
    seen: dict[str, str] = {}
    for work, record in rows:
        for key in (str(work), record["seal"]["canary_sha256"]):
            if key in seen:
                why.append(f"{work.name}: the same row as {seen[key]}")
            seen.setdefault(key, work.name)
    is_eval = [is_eval_row(record, eval_names) for _, record in rows]
    if any(is_eval) and not all(is_eval):
        why.append("dry-run rows and evaluation rows in one queue")
    elif any(is_eval):
        arms = [record["arm"] for _, record in rows]
        if len(rows) != sum(QUEUE_ROWS.values()):
            why.append(f"an evaluation queue is {sum(QUEUE_ROWS.values())} rows, scored together: {len(rows)} given")
        elif {arm: arms.count(arm) for arm in QUEUE_ROWS} != QUEUE_ROWS:
            why.append("an evaluation queue is two baseline and two search rows: " + ", ".join(arms))
    return sorted(set(why), key=why.index)


def experiment_problems(rows: list[tuple[str, dict]]) -> list[str]:
    """Before an evaluation queue is scored, the verdict's own checks on its unscored rows (finding 2 of Codex round
    2): each row whole and valid, the rows one matched experiment on the whole suite, run as B1, S1, S2, B2. A queue
    the verdict would refuse shows no hidden-test outcome."""
    why = [x for label, rec in rows for x in row_problems(label, rec, False)]
    if why:
        return why
    why = match_problems(rows)
    ordered = sorted(rows, key=lambda x: x[1]["started_ns"])
    arms = tuple(rec["arm"] for _, rec in ordered)
    if arms != RUN_ORDER:
        return [*why, f"the run order is B1, S1, S2, B2: the rows ran as {', '.join(arms)}"]
    return why + order_problems(ordered)


def suite_of(record: dict) -> list[dict]:
    """The tasks a row ran, as the score step loads them: the set's file, checked against the row's hash, in the
    row's order. The hidden tests are read from here, after the seal (plan rule A)."""
    if record["set"] == "eval":
        tasks, sha, _ = eval_suite()
    else:
        path = HERE / Path(record["suite"]).name
        tasks, sha = list(_load(path).TASKS), hashlib.sha256(path.read_bytes()).hexdigest()
    by = {t["name"]: t for t in tasks}
    if sha != record["suite_sha256"] or not set(record["task_order"]) <= set(by):
        raise SystemExit(f"score: {record['suite']} is not the task set the row ran (its hash or its tasks differ)")
    return [by[n] for n in record["task_order"]]


def config_of(record: dict) -> Config:
    """The config a row ran on, from its record."""
    c = record["config"]
    return Config(**{**c, "approaches": tuple(tuple(x) for x in c["approaches"]), "dry_tasks": tuple(c["dry_tasks"])})


def cmd_score(a: argparse.Namespace) -> None:
    """The hidden tests on every sealed row, after the last row of the queue: if the queue is not whole (an evaluation
    queue: four matched rows, run as B1, S1, S2, B2), a task has no outcome to give, or one row is not sealed or was
    scored before, none is scored."""
    loaded, why = [], []
    for work, out in a.row:
        work = Path(work).resolve()
        if not (work / "row.json").exists():
            why.append(f"{work.name}: no row.json: the row did not end")
            continue
        record = json.loads((work / "row.json").read_text())
        loaded.append((work, work / f"a{record['attempt']}", Path(out), record))
    evaluation = eval_suite()[0]
    eval_names = {t["name"] for t in evaluation}
    why += queue_problems([(work, record) for work, _, _, record in loaded], eval_names)
    held = [d.resolve() for work, aw, _, _ in loaded for d in (work, aw, scorer_dir(aw))]
    for _, _, out, _ in loaded:  # an output written into a row (its scorer's side above all) would change that row
        inside = [d for d in held if out.resolve().is_relative_to(d)]
        if inside:
            why.append(f"{out}: inside the queue row directory {inside[0]}: every output is written outside the rows")
    if why:  # the queue's shape first: a queue that is not whole has none of its seals or scoring sets looked at
        raise SystemExit("score: nothing was scored: " + "; ".join(why))
    if loaded and is_eval_row(loaded[0][3], eval_names):
        why += experiment_problems([(work.name, record) for work, _, _, record in loaded])
    else:
        why += [x for work, _, _, record in loaded for x in outcome_problems(work.name, record, False)]
    if why:
        raise SystemExit("score: nothing was scored: " + "; ".join(why))
    for work, aw, _, record in loaded:
        why += [f"{work.name}: {x}" for x in seal_problems(aw, record["seal"])]
    if why:
        raise SystemExit("score: nothing was scored: " + "; ".join(why))
    # what run does not read (plan rule A): the hidden tests' words in the loop's prompts, and the dry-run set's
    # disjointness from them
    for work, _, _, record in loaded:
        cfg = config_of(record)
        found = prompt_hygiene(cfg, evaluation, ("hidden",)) + overlap(dry_suite(cfg)[0], evaluation)
        why += [f"{work.name}: the prompts or the dry-run set share something with the hidden tests: {x}" for x in found]
        heldout = heldout_suite()[0]
        found = heldout_hygiene(cfg, heldout) + overlap(dry_suite(cfg)[0], heldout)
        why += [f"{work.name}: the prompts or the dry-run set name something of the held-out set: {x}" for x in found]
    if why:
        raise SystemExit("score: nothing was scored: " + "; ".join(why))
    suites = [suite_of(record) for _, _, _, record in loaded]
    for (work, aw, out, record), tasks in zip(loaded, suites, strict=True):
        subs = _subs(work)
        e2e1.SUBS[:] = subs
        n = score_sealed(record["tasks"], aw, record["seal"], tasks, record["config"]["leak_line_min_chars"])
        record.update(scored=True, scorer_invocations=n, score=e2e1.score(record["tasks"]),
                      solved=sum(solved(t) for t in record["tasks"]),
                      outcomes={k: sum(t.get("outcome") == k for t in record["tasks"]) for k in OUTCOMES})
        record["outcomes"]["none"] = sum("outcome" not in t for t in record["tasks"])
        record["invalid"] = invalid_reasons(record)
        (work / "row.json").write_text(json.dumps(record, indent=1) + "\n")
        write_row(record, out, subs, _needles(work, subs, _canary(aw)))
        print(f"evolve: {record['arm']}: {record['solved']} of {len(record['tasks'])} solved, scorer invocations {n}"
              + (f", INVALID: {'; '.join(record['invalid'])}" if record["invalid"] else "") + f"; wrote {out}")


def cmd_hygiene(a: argparse.Namespace) -> list[str]:
    """What the config file (every string of it: prompts, approaches, whys) and each lessons file given name of the
    evaluation set (every group: the hidden tests' words too) or of the held-out set ([] = nothing; printed, exit 1
    otherwise)."""
    cfg = load_config(a.config)
    lessons = {str(p.resolve()): p.read_text() for p in a.lessons}  # Codex: by path, two of one name are both read
    evaluation, heldout = eval_suite()[0], heldout_suite()[0]
    return [*(f"evaluation set: {x}" for x in prompt_hygiene(cfg, evaluation, GROUPS, lessons)),
            *(f"held-out set: {x}" for x in heldout_hygiene(cfg, heldout, lessons))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=["evolve", "baseline"], required=True)
    r.add_argument("--engine", choices=["fake", "7b", "30b", "llama30b", "kat"], required=True)
    r.add_argument("--set", choices=["dry", "eval"], default="dry",
                   help="dry: the config's dry-run tasks (default); eval: the 32 evaluation tasks (a real model needs a frozen config)")
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--work", type=Path, required=True, help="a fresh throwaway directory under /tmp or /var/tmp")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--fake-text", default="Done.")
    r.add_argument("--tasks", default="", help="comma-separated task names (default: the whole set, in its order)")
    r.add_argument("--variant", default="", help=f"comma-separated, of {sorted(e2e1.VARIANTS)}")
    s = sub.add_parser("score")
    s.add_argument("--row", nargs=2, action="append", required=True, metavar=("WORK", "OUT"),
                   help="a row's work directory and its record (rewritten with the outcomes)")
    v = sub.add_parser("verdict")
    v.add_argument("--pair", nargs=2, action="append", required=True, type=Path, metavar=("BASELINE", "SEARCH"))
    v.add_argument("--out", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("records", type=Path, nargs=2)
    h = sub.add_parser("hygiene", help="check the config's prompts and lessons files against both task sets")
    h.add_argument("--config", type=Path, required=True)
    h.add_argument("--lessons", type=Path, action="append", default=[], help="a lessons file (repeatable)")
    a = ap.parse_args()
    if a.cmd == "hygiene":
        found = cmd_hygiene(a)
        print("\n".join(found) if found else "evolve: hygiene: nothing of either set is named")
        raise SystemExit(1 if found else 0)
    if a.cmd == "compare":
        x, y = (json.loads(p.read_text()) for p in a.records)
        why = same_plan(x, y)
        for rec in (x, y):
            print(f"evolve: {rec['arm']}: {rec['score']['passed']} of {rec['score']['tasks']} passed, "
                  f"{rec['score']['wall_s']} s, {rec['score']['output_tokens']} output tokens")
        raise SystemExit("evolve: NOT comparable: " + "; ".join(why) if why else 0)
    if a.cmd == "verdict":
        if len(a.pair) != 2:
            raise SystemExit("verdict: two --pair BASELINE SEARCH are needed")
        out = verdict_of([(json.loads(b.read_text()), json.loads(s.read_text())) for b, s in a.pair])
        text = json.dumps(out, indent=1)
        if a.out:
            a.out.write_text(text + "\n")
        print(text)
        raise SystemExit(2 if out["refused"] else 0)
    if a.cmd == "score":
        cmd_score(a)
    else:
        cmd_run(a)


if __name__ == "__main__":
    main()
