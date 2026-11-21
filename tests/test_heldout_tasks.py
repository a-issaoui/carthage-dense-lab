"""The held-out task set (research/n5/results/n37/heldout/: the Python exercises of the Aider Polyglot benchmark, in
E2E-2's shape): loaded as data, pinned by its hash, hidden from every box, and judged by the same scorer. CPU only; the
fake-engine rows need build/carthage-server (or E2E1_SERVER), the Qwen2.5 tokenizer, claude, bwrap and strace."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
E2E1_PY = ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py"
SPEC = importlib.util.spec_from_file_location("e2e1", E2E1_PY)
assert SPEC and SPEC.loader
e2e1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e2e1)
HELDOUT = e2e1.heldout_tasks()
TASKS = HELDOUT.TASKS
MANIFEST = json.loads((ROOT / "research/n5/results/n37/heldout/MANIFEST.json").read_text())
BOX = pytest.mark.skipif(not shutil.which("bwrap"), reason="the scorer's box needs bubblewrap")
CLIENT = pytest.mark.skipif(not (e2e1.SERVER.exists() and e2e1.TOKDIR.exists() and shutil.which("claude")
                                 and shutil.which("bwrap") and shutil.which("strace")),
                            reason="needs build/carthage-server (or E2E1_SERVER), the Qwen2.5 tokenizer, claude, bwrap, "
                                   "strace")


def test_the_set_is_loaded_as_data_and_pinned_by_its_manifest():
    names = [t["name"] for t in TASKS]
    assert len(names) == len(set(names)) == len(MANIFEST["tasks"]) >= 30
    assert names == [t["name"] for t in MANIFEST["tasks"]]
    assert HELDOUT.SUITE_SHA256 == MANIFEST["suite_sha256"] == e2e1.HELDOUT_SHA256 == e2e1.heldout_sha256(TASKS)
    assert HELDOUT.SUITE_SHA256 != e2e1.e2e2_tasks().SUITE_SHA256 and HELDOUT.CONTINUITY == ()
    assert e2e1.file_sha256(Path(HELDOUT.__file__)) == MANIFEST["file_sha256"]
    for t in TASKS:
        mod = t["name"].replace("-", "_")
        assert t["editable"] == [f"{mod}.py"] == sorted(t["solution"]) and f"{mod}.py" in t["files"]
        assert list(t["hidden"]) == [f"{mod}_test.py"] and not set(t["hidden"]) & set(t["files"])
        assert t["prompt"].endswith(f"\n\nWrite your solution in {mod}.py.")
        for text in [*t["files"].values(), t["prompt"]]:  # neither the hidden test nor the reference is shown
            assert t["hidden"][f"{mod}_test.py"] not in text and t["solution"][f"{mod}.py"] not in text


def test_the_set_is_hidden_from_every_box():
    assert Path(HELDOUT.__file__).resolve() in e2e1.PROTECTED
    with pytest.raises(SystemExit, match="would show"):
        e2e1.box([Path(HELDOUT.__file__).parent])


EDITS = {"name": lambda t: "other", "prompt": lambda t: t["prompt"] + " Hint: sort first.",
         "files": lambda t: {**t["files"], "extra.py": "x = 1\n"},
         "hidden": lambda t: {k: v + "\n# edited\n" for k, v in t["hidden"].items()},
         "solution": lambda t: {k: v + "\n# edited\n" for k, v in t["solution"].items()},
         "editable": lambda t: [*t["editable"], "extra.py"]}


@pytest.mark.parametrize("field", e2e1.HELDOUT_FIELDS)
def test_an_edit_of_any_field_is_refused_even_with_the_embedded_digest_recomputed(field, tmp_path, monkeypatch):
    """Codex P0 (both): the trusted digest is the code's constant, not the file's own field, and it covers every
    field the harness uses."""
    assert set(EDITS) == set(e2e1.HELDOUT_FIELDS)
    data = json.loads(Path(HELDOUT.__file__).read_text())
    data["tasks"][0][field] = EDITS[field](data["tasks"][0])
    data["suite_sha256"] = e2e1.heldout_sha256(data["tasks"])  # the file vouches for itself: not enough
    assert data["suite_sha256"] != e2e1.HELDOUT_SHA256
    bad = tmp_path / "heldout_tasks.json"
    bad.write_text(json.dumps(data))
    monkeypatch.setattr(e2e1, "HELDOUT_TASKS", bad)
    with pytest.raises(SystemExit, match="not the frozen set"):
        e2e1.heldout_tasks()


def test_a_task_missing_a_field_is_refused(tmp_path, monkeypatch):
    data = json.loads(Path(HELDOUT.__file__).read_text())
    data["tasks"][0].pop("editable")
    bad = tmp_path / "heldout_tasks.json"
    bad.write_text(json.dumps(data))
    monkeypatch.setattr(e2e1, "HELDOUT_TASKS", bad)
    with pytest.raises(SystemExit, match="editable"):
        e2e1.heldout_tasks()


def test_a_task_with_an_extra_field_is_refused(tmp_path, monkeypatch):
    """Codex on the merge (#6): the digest is taken over HELDOUT_FIELDS, so a field outside them would ride along
    unhashed. A task's keys are exactly HELDOUT_FIELDS."""
    data = json.loads(Path(HELDOUT.__file__).read_text())
    data["tasks"][0]["hint"] = "sort first"
    assert e2e1.heldout_sha256(data["tasks"]) == e2e1.HELDOUT_SHA256  # the digest alone does not see it
    bad = tmp_path / "heldout_tasks.json"
    bad.write_text(json.dumps(data))
    monkeypatch.setattr(e2e1, "HELDOUT_TASKS", bad)
    with pytest.raises(SystemExit, match="hint"):
        e2e1.heldout_tasks()


@BOX
@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["name"])
def test_hidden_tests_fail_on_the_stub_and_pass_on_the_reference(task, tmp_path):
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, task["files"])
    ok, why = e2e1.check_hidden(task, repo)
    assert not ok, why
    for name, text in task["solution"].items():
        (repo / name).write_text(text)
    ok, why = e2e1.check_hidden(task, repo)
    assert ok, why


def test_the_cli_offers_the_suite():
    """Codex P2: the parser's own choices, from `run --help`."""
    r = subprocess.run([sys.executable, str(E2E1_PY), "run", "--help"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    m = re.search(r"--suite \{([\w,]+)\}", r.stdout)
    assert m and m.group(1).split(",") == ["e2e1", "e2e2", "heldout", "devset2"], r.stdout


@CLIENT
def test_a_reference_solution_passes_the_scorer_through_a_fake_engine_session():
    """The real client on the fake engine: a tree holding the reference is judged a success by the hidden scorer,
    the untouched stub a failure."""
    task = next(t for t in TASKS if t["name"] == "poker")
    work = Path(tempfile.mkdtemp(prefix="heldout-", dir="/var/tmp"))
    try:
        e2e1.make_repo(work / "ref", {**task["files"], **task["solution"]})
        e2e1.make_repo(work / "stub", task["files"])
        with e2e1.stack("fake", work, "Done.", e2e1.find_claude()) as st:
            rows = {k: st.session(f"{task['name']}_{k}", task["prompt"], work / k, st.env(work / "home" / k), 120.0,
                                  task) for k in ("ref", "stub")}
        assert rows["ref"]["turns"] and rows["ref"]["success"] is True, rows["ref"]["why"]
        assert rows["stub"]["success"] is False and rows["stub"]["why"].startswith("hidden tests:"), rows["stub"]["why"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


@CLIENT
def test_the_harness_runs_the_suite_on_the_fake_engine():
    """`e2e1.py run --suite heldout` end to end on the fake engine: the record names the suite and its hash, and the
    task is judged by its hidden tests (the fake engine writes nothing, so it fails)."""
    work = Path(tempfile.mkdtemp(prefix="heldout-run-", dir="/var/tmp"))
    try:
        out = work / "out.json"
        r = subprocess.run([sys.executable, str(E2E1_PY), "run", "--engine", "fake", "--suite", "heldout", "--tasks",
                            "poker", "--task-timeout", "120", "--work", str(work / "w"), "--out", str(out)],
                           capture_output=True, text=True, timeout=600, env={**os.environ})
        assert r.returncode == 0, r.stderr[-2000:]
        rec = json.loads(out.read_text())
        assert (rec["suite"], rec["suite_sha256"]) == ("heldout", HELDOUT.SUITE_SHA256)
        assert [t["name"] for t in rec["tasks"]] == ["poker"]
        assert rec["tasks"][0]["success"] is False and rec["tasks"][0]["why"].startswith("hidden tests:")
    finally:
        shutil.rmtree(work, ignore_errors=True)
