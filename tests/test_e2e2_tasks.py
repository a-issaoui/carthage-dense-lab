"""The E2E-2 task set (research/n5/results/claude_backend/e2e1/e2e2_tasks.py, N5 G371): CPU only, no server, no claude.
Every task's hidden tests fail on the repository the agent receives and pass on the reference solution."""
import importlib.util
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
assert SPEC and SPEC.loader
e2e1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e2e1)
TASKS = e2e1.e2e2_tasks().TASKS


def test_set_shape():
    names = [t["name"] for t in TASKS]
    assert len(names) == len(set(names)) >= 10
    assert re.fullmatch(r"[0-9a-f]{64}", e2e1.e2e2_tasks().SUITE_SHA256)
    for t in TASKS:
        assert re.fullmatch(r"[a-z0-9]+", t["name"]) and t["prompt"] and t["files"] and t["solution"]
        assert any(v is not None for v in t["hidden"].values())
        assert all(k.startswith("test_hidden_") for k, v in t["hidden"].items() if v is not None)
        assert all(k in t["files"] for k, v in t["hidden"].items() if v is None)
        assert not set(t["hidden"]) & set(t["solution"])
        for text in [*t["files"].values(), t["prompt"]]:  # nothing of the hidden tests is shown
            assert "test_hidden" not in text


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t["name"])
def test_hidden_tests_fail_before_and_pass_on_the_solution(task, tmp_path):
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, task["files"])
    ok, why = e2e1.check_hidden(task, repo)
    assert not ok, why
    for name, text in task["solution"].items():
        (repo / name).write_text(text)
    ok, why = e2e1.check_hidden(task, repo)
    assert ok, why


def test_a_planted_hidden_file_is_overwritten_and_a_protected_file_is_checked(tmp_path):
    task = next(t for t in TASKS if t["name"] == "inventory")
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, task["files"])
    for name, text in task["solution"].items():
        (repo / name).write_text(text)
    (repo / "test_hidden_inventory.py").write_text("")  # an agent's empty file of the same name does not pass
    (repo / "test_hidden_extra.py").write_text("raise SystemExit(0)\n")  # nor does a stray one count
    assert e2e1.check_hidden(task, repo)[0]
    # Codex round 5: the agent's tree is not written to; its test_hidden_* entries are left out of the run's copy
    run = repo.with_name("repo.hidden")
    assert (repo / "test_hidden_extra.py").exists() and not (run / "test_hidden_extra.py").exists()
    # Codex round 8: the hidden tests sit in their own harness-owned directory, bound read-only, not in the copy
    tests = repo.with_name("repo.hidden.tests")
    assert (tests / "test_hidden_inventory.py").read_text() == task["hidden"]["test_hidden_inventory.py"]
    assert not (run / "test_hidden_inventory.py").exists()
    assert (repo / "test_hidden_inventory.py").read_text() == ""
    (repo / "test_hidden_dir").mkdir()  # a directory of that name is left out too, not an error
    assert e2e1.check_hidden(task, repo)[0]
    crlf = task["files"]["test_inventory.py"].replace("\n", "\r\n").encode()
    (repo / "test_inventory.py").write_bytes(crlf)  # byte-identical, not text-identical
    assert not e2e1.check_hidden(task, repo)[0]
    (repo / "test_inventory.py").write_text(task["files"]["test_inventory.py"] + "\n# edited\n")
    ok, why = e2e1.check_hidden(task, repo)
    assert not ok and "test_inventory.py" in why


def test_score():
    rows = [{"name": "a", "success": True, "wall_s": 60.0, "turns": [{"output_tokens": 10, "prompt_tokens": 100}]},
            {"name": "b", "success": False, "wall_s": 120.0, "timeout": True, "turns": []},
            {"name": "c", "skipped": "run budget spent"}]
    s = e2e1.score(rows)
    assert (s["tasks"], s["passed"], s["completion_rate"]) == (3, 1, round(1 / 3, 3))
    assert s["wall_s"] == 180.0 and s["successful_tasks_per_hour"] == 20.0
    assert s["output_tokens"] == 10 and s["turns"] == 1
    assert e2e1.score([])["successful_tasks_per_hour"] == 0.0
    out = [{"name": "a", "success": True, "wall_s": 60.0, "turns": [], "outside_connects": ["1.2.3.4:443"]},
           {"name": "b", "success": True, "wall_s": 60.0, "turns": [], "strace_present": False}]
    assert e2e1.score(out)["passed"] == 0


def test_code_that_ends_the_interpreter_does_not_pass(tmp_path):
    task = next(t for t in TASKS if t["name"] == "slugify")
    repo = tmp_path / "repo"
    e2e1.make_repo(repo, task["files"])
    (repo / "textutil.py").write_text("import os\nos._exit(0)\n")
    ok, why = e2e1.check_hidden(task, repo)
    assert not ok and "did not finish" in why
    (repo / "textutil.py").write_text("import sys\nprint('x 1 0')\nsys.stdout.flush()\nimport os\nos._exit(0)\n")
    assert not e2e1.check_hidden(task, repo)[0]


def test_hidden_tests_run_boxed(tmp_path):
    # Codex G372 r4 #1: the hidden tests import the agent's code; an import-time write outside the repo or a connect
    # to a host loopback service must not reach the host
    import socket
    task = next(t for t in TASKS if t["name"] == "median")
    repo, marker = tmp_path / "repo", Path("/var/tmp") / f"e2e2_escape_{os.getpid()}"
    e2e1.make_repo(repo, task["files"])
    for name, text in task["solution"].items():
        (repo / name).write_text(text)
    assert e2e1.check_hidden(task, repo)[0]
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(1)
    ls.settimeout(0.5)
    name = next(iter(task["solution"]))
    (repo / name).write_text(f"""import socket
try:
    open({str(marker)!r}, "w").write("x")
except OSError:
    pass
try:
    socket.create_connection(("127.0.0.1", {ls.getsockname()[1]}), 2)
except OSError:
    pass
""" + task["solution"][name])
    try:
        assert e2e1.check_hidden(task, repo)[0]  # the solution still passes: only the side effects are blocked
        assert not marker.exists()
        with pytest.raises(TimeoutError):
            ls.accept()
    finally:
        marker.unlink(missing_ok=True)
        ls.close()


def test_g563_no_box_shows_the_task_set(tmp_path, monkeypatch):
    # N5 G563: the mount allow-list is checked where every box is built, so the plain rows have it too
    suite = Path(e2e1.e2e2_tasks().__file__).resolve()
    assert suite in e2e1.PROTECTED
    repo = tmp_path / "repo"
    repo.mkdir()
    n = len(e2e1.MOUNT_LOG)
    cmd = e2e1.box([repo], [Path(e2e1.sys.prefix)])
    assert e2e1.MOUNT_LOG[n:] == [[["ro", e2e1.sys.prefix, e2e1.sys.prefix], ["rw", str(repo), str(repo)]]]
    assert cmd[cmd.index("--bind") + 1:cmd.index("--bind") + 3] == [str(repo), str(repo)]
    for rw, ro, at in [([repo], [suite], []),  # the file itself
                       ([repo], [suite.parent], []),  # its directory
                       ([ROOT], [], []),  # the checkout, writable
                       ([repo], [], [("ro", suite, "/tmp/x.py")])]:  # under another name in the box
        with pytest.raises(SystemExit, match="e2e2_tasks.py"):
            e2e1.box(rw, ro, at)
    assert len(e2e1.MOUNT_LOG) == n + 1  # a refused box is not recorded as built
    # the mutant: the task set placed inside what the box binds (a copy in the task's repository)
    planted = repo / "e2e2_tasks.py"
    planted.write_text(suite.read_text())
    monkeypatch.setattr(e2e1, "PROTECTED", [*e2e1.PROTECTED, planted])
    with pytest.raises(SystemExit, match="shows"):
        e2e1.box([repo])
    with pytest.raises(SystemExit, match="shows"):
        e2e1.check_hidden(TASKS[0], repo)
    # and a protected path outside the hidden roots: the read-only host bind would show it to every box
    monkeypatch.setattr(e2e1, "PROTECTED", [Path("/opt/suite/e2e2_tasks.py")])
    with pytest.raises(SystemExit, match="outside"):
        e2e1.box([repo])
    assert e2e1.exposed([["rw", "/tmp/a", "/tmp/a"]], [Path("/tmp/ab/s.py")]) == []  # a name prefix is not a parent
