"""tools/codex_task.py: task validation, the scope check, the result contract and the commands it would run (CPU only:
git and codex are injected)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import codex_task  # noqa: E402


def task(**kw):
    t = {"task_id": "demo-1", "objective": "add a docstring", "constraints": ["no numerics change"],
         "acceptance_criteria": ["pytest tests/test_x.py passes"], "files_allowed": ["tools/x.py", "tests/"]}
    t.update(kw)
    return t


@pytest.mark.parametrize("bad", [{"task_id": "../x"}, {"task_id": "A B"}, {"objective": ""}, {"constraints": []},
                                 {"files_allowed": []}, {"files_allowed": ["../etc"]}, {"files_allowed": ["/abs"]},
                                 {"files_allowed": [".git/config"]}, {"bogus": 1}, {"timeout_s": 0},
                                 {"base": "--upload-pack=x"}])
def test_invalid_tasks_are_refused(bad):
    with pytest.raises(codex_task.TaskError):
        codex_task.validate({**task(), **bad})


def test_scope_is_exact_paths_or_directories():
    allowed = ["tools/x.py", "tests/"]
    assert codex_task.out_of_scope(["tools/x.py", "tests/test_x.py"], allowed) == []
    assert codex_task.out_of_scope(["tools/x.pyc", "tools/y.py", "testsX/a"], allowed) == ["testsX/a", "tools/x.pyc",
                                                                                         "tools/y.py"]


def test_porcelain_paths_include_renames_and_untracked():
    out = " M tools/x.py\0?? tests/new.py\0R  tools/y.py\0old.py\0?? a -> b\0"
    assert codex_task.changed_paths(out) == ["a -> b", "old.py", "tests/new.py", "tools/x.py", "tools/y.py"]


def test_prompt_carries_the_contract():
    p = codex_task.prompt(codex_task.validate(task()))
    for s in ("add a docstring", "no numerics change", "pytest tests/test_x.py passes", "tools/x.py", "Do not commit",
              "GPU"):
        assert s in p


def test_the_codex_command_is_isolated():
    argv = codex_task.codex_argv(Path("/w"), Path("/s.json"), Path("/r.json"), "gpt-x", "high")
    assert argv[:2] == ["codex", "exec"] and "--ignore-user-config" in argv and "--json" in argv
    assert argv[argv.index("--sandbox") + 1] == "workspace-write" and argv[-1] == "-"
    assert "--dangerously-bypass-approvals-and-sandbox" not in argv


def test_result_is_pending_verification_and_flags_scope():
    r = codex_task.result(task_id="demo-1", report={"status": "completed", "summary": "s"}, changed=["tools/z.py"],
                          allowed=["tools/x.py"], events_ok=True, meta={})
    assert r["status"] == "out_of_scope" and r["verification"] == "pending" and r["out_of_scope"] == ["tools/z.py"]
    r = codex_task.result(task_id="demo-1", report={"status": "completed", "summary": "s"}, changed=["tools/x.py"],
                          allowed=["tools/x.py"], events_ok=True, meta={})
    assert r["status"] == "worker_completed"
    r = codex_task.result(task_id="demo-1", report=None, changed=[], allowed=["tools/x.py"], events_ok=False, meta={})
    assert r["status"] == "worker_failed"
    json.dumps(r)  # always serialisable


def test_minimal_environment(monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    monkeypatch.setenv("CARTHAGE_KTUNE", "off")
    env = codex_task.worker_env()
    assert "AWS_SECRET_ACCESS_KEY" not in env and "CARTHAGE_KTUNE" not in env and "HOME" in env and "PATH" in env


def test_a_failed_git_step_is_never_completed():  # via result(): events_ok False -> worker_failed
    r = codex_task.result(task_id="d", report={"status": "completed"}, changed=[], allowed=["a"], events_ok=False,
                          meta={})
    assert r["status"] == "worker_failed"


def test_usage_errors_emit_json(capsys):
    import pytest as _p
    with _p.raises(SystemExit):
        codex_task.main(["--bogus"])
    import json as _j
    assert _j.loads(capsys.readouterr().out)["status"] == "error"


def test_cleanup_with_dry_run_is_refused(capsys):  # Codex worker r2 #2: cleanup is destructive
    assert codex_task.main(["--cleanup", "x", "--dry-run"]) == 2
    import json as _j
    assert _j.loads(capsys.readouterr().out)["status"] == "error"
