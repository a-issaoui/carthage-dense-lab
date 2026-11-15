"""ROADMAP V7: tools/run_suite.py (one pytest process per test file), GPU-free."""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import run_suite as rs  # noqa: E402


def test_counts_read_every_outcome():
    assert rs.counts("1 failed, 3 passed, 2 skipped, 1 error in 0.5s") == {"failed": 1, "passed": 3, "skipped": 2,
                                                                          "error": 1}
    assert rs.counts("2 errors in 0.1s") == {"error": 2}


def suite(tmp_path, monkeypatch, tests, timeout=60):
    (tmp_path / "tests").mkdir(exist_ok=True)
    for name, body in tests.items():
        (tmp_path / "tests" / name).write_text(body)
    monkeypatch.setattr(rs, "ROOT", tmp_path)
    monkeypatch.setattr(rs, "TIMEOUT", timeout)
    monkeypatch.setattr(sys, "argv", ["run_suite.py", str(tmp_path / "out")])
    with pytest.raises(SystemExit) as e:
        rs.main()
    return e.value.code, json.loads((tmp_path / "out/summary.json").read_text())


def test_a_failing_file_fails_the_suite_and_the_others_still_run(tmp_path, monkeypatch):
    code, s = suite(tmp_path, monkeypatch, {
        "test_a.py": "def test_ok():\n    pass\n",
        "test_b.py": "def test_bad():\n    assert False\n",
        "test_c.py": "import pytest\n\n@pytest.mark.skip(reason='x')\ndef test_skip():\n    pass\n"})
    assert code == 1 and s["bad_files"] == ["test_b.py"]
    assert s["total"] == {"passed": 1, "failed": 1, "error": 0, "skipped": 1}
    assert (tmp_path / "out/test_b.py.log").read_text().count("assert False")


def test_a_collection_error_and_a_hang_fail_the_suite(tmp_path, monkeypatch):
    code, s = suite(tmp_path, monkeypatch, {
        "test_a.py": "import no_such_module\n",
        "test_b.py": "import time\n\ndef test_hang():\n    time.sleep(60)\n"}, timeout=3)
    assert code == 1 and s["bad_files"] == ["test_a.py", "test_b.py"]
    assert s["files"]["test_b.py"]["rc"] == "timeout"


def test_a_clean_suite_passes(tmp_path, monkeypatch):
    code, s = suite(tmp_path, monkeypatch, {"test_a.py": "def test_ok():\n    pass\n"})
    assert code == 0 and s["bad_files"] == []


def test_nested_files_run_and_inherited_pytest_options_do_not_hide_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    (tmp_path / "tests/sub").mkdir(parents=True)
    (tmp_path / "tests/sub/test_bad.py").write_text("def test_bad():\n    assert False\n")
    code, s = suite(tmp_path, monkeypatch, {"test_a.py": "def test_ok():\n    pass\n"})
    assert code == 1 and s["bad_files"] == ["sub/test_bad.py"]


def test_collect_only_is_refused(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    monkeypatch.setattr(rs, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_suite.py", str(tmp_path / "out"), "--", "--co"])
    with pytest.raises(SystemExit, match="collect-only"):
        rs.main()


@pytest.mark.parametrize("args", [["--help"], ["-h"], ["out", "more"]])
def test_an_option_is_not_taken_for_the_output_directory(tmp_path, monkeypatch, args):
    """N5 G404: `run_suite.py --help` started the whole suite into a directory named --help."""
    (tmp_path / "tests").mkdir()
    monkeypatch.setattr(rs, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_suite.py", *args])
    with pytest.raises(SystemExit, match="usage"):
        rs.main()
    assert sorted(x.name for x in tmp_path.iterdir()) == ["tests"]


def test_logs_of_nested_and_flat_names_do_not_collide(tmp_path, monkeypatch):
    (tmp_path / "tests/sub").mkdir(parents=True)
    (tmp_path / "tests/sub/test_x.py").write_text("def test_n():\n    assert False, 'nested'\n")
    code, s = suite(tmp_path, monkeypatch, {"test_x.py": "def test_f():\n    assert False, 'flat'\n"})
    assert "nested" in (tmp_path / "out/sub/test_x.py.log").read_text()
    assert "flat" in (tmp_path / "out/test_x.py.log").read_text() and code == 1


def test_files_runs_only_the_named_files_one_process_each(tmp_path, monkeypatch):
    """N5 E54: a queue's area tests through run_suite (one process per file), not one pytest process."""
    (tmp_path / "tests").mkdir()
    for n, body in {"test_a.py": "def test_ok():\n    pass\n", "test_b.py": "def test_bad():\n    assert False\n",
                    "test_c.py": "import os\n\ndef test_pid():\n    open(os.environ['PIDS'], 'a').write(f'{os.getpid()}\\n')\n",
                    "test_d.py": "import os\n\ndef test_pid():\n    open(os.environ['PIDS'], 'a').write(f'{os.getpid()}\\n')\n"}.items():
        (tmp_path / "tests" / n).write_text(body)
    monkeypatch.setattr(rs, "ROOT", tmp_path)
    monkeypatch.setenv("PIDS", str(tmp_path / "pids"))
    monkeypatch.setattr(sys, "argv", ["run_suite.py", str(tmp_path / "out"), "--files", "tests/test_a.py", "test_c.py",
                                      "test_d.py"])
    with pytest.raises(SystemExit) as e:
        rs.main()
    s = json.loads((tmp_path / "out/summary.json").read_text())
    assert e.value.code == 0 and sorted(s["files"]) == ["test_a.py", "test_c.py", "test_d.py"]  # test_b not run
    assert len(set((tmp_path / "pids").read_text().split())) == 2  # a process per file


def test_files_refuses_an_unknown_or_empty_selection(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text("def test_ok():\n    pass\n")
    monkeypatch.setattr(rs, "ROOT", tmp_path)
    for sel in (["test_nope.py"], []):
        monkeypatch.setattr(sys, "argv", ["run_suite.py", str(tmp_path / "out"), "--files", *sel])
        with pytest.raises(SystemExit, match="no such test file"):
            rs.main()


def test_a_timeout_kills_the_tests_own_subprocesses(tmp_path, monkeypatch):
    """Queue 68b: a timed-out file's GPU subprocess outlived pytest and held VRAM through the next files."""
    pid = tmp_path / "pid"
    body = ("import subprocess, sys\n\ndef test_hang():\n"
            f"    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            f"    open({str(pid)!r}, 'w').write(str(p.pid))\n    p.wait()\n")
    code, s = suite(tmp_path, monkeypatch, {"test_b.py": body}, timeout=3)
    assert code == 1 and s["files"]["test_b.py"]["rc"] == "timeout"
    child = int(pid.read_text())
    for _ in range(50):  # reaped by init shortly after the kill
        try:
            if "Z" in Path(f"/proc/{child}/stat").read_text().split(")")[-1][:3]:
                return
        except FileNotFoundError:
            return
        time.sleep(0.1)
    raise AssertionError(f"subprocess {child} survived the timeout")


def test_a_sigterm_kills_the_running_files_subprocesses(tmp_path):
    """`timeout` SIGTERMs the suite (a queue's cap): the running file's own session must not outlive it (G348 r1)."""
    (tmp_path / "tests").mkdir()
    pid = tmp_path / "pid"
    (tmp_path / "tests/test_b.py").write_text(
        "import subprocess, sys\n\ndef test_hang():\n"
        "    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"    open({str(pid)!r}, 'w').write(str(p.pid))\n    p.wait()\n")
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'tools')!r}); import run_suite as rs; from pathlib import Path; "
            f"rs.ROOT = Path({str(tmp_path)!r}); sys.argv = ['run_suite.py', {str(tmp_path / 'out')!r}]; rs.main()")
    p = subprocess.Popen([sys.executable, "-c", code])
    for _ in range(200):
        if pid.exists() and pid.read_text():
            break
        time.sleep(0.1)
    child = int(pid.read_text())
    p.terminate()
    assert p.wait(timeout=20) == 143
    for _ in range(50):
        try:
            if "Z" in Path(f"/proc/{child}/stat").read_text().split(")")[-1][:3]:
                return
        except FileNotFoundError:
            return
        time.sleep(0.1)
    raise AssertionError(f"subprocess {child} survived the suite's SIGTERM")


def test_a_measured_slow_file_gets_its_recorded_budget(tmp_path, monkeypatch):
    """N5 G291: the KV8V engine file runs 6,990 s alone [measured]; its budget is above the default cap."""
    assert rs.BUDGET["test_bpts_kv8v_engine.py"] > 6990 > rs.TIMEOUT
    assert all((rs.ROOT / "tests" / f).exists() for f in rs.BUDGET)
    seen = []

    class P:
        returncode = 0

        def __init__(self, *a, **k):
            pass

        def communicate(self, timeout=None):
            seen.append(timeout)
            return "1 passed in 0.1s\n", ""

    budget = dict(rs.BUDGET)
    (tmp_path / "tests").mkdir()
    for name in ("test_a.py", "test_bpts_kv8v_engine.py"):
        (tmp_path / "tests" / name).write_text("def test_ok():\n    pass\n")
    monkeypatch.setattr(rs, "ROOT", tmp_path)
    monkeypatch.setattr(rs.subprocess, "Popen", P)
    monkeypatch.setattr(sys, "argv", ["run_suite.py", str(tmp_path / "out")])
    with pytest.raises(SystemExit):
        rs.main()
    assert seen == [rs.TIMEOUT, budget["test_bpts_kv8v_engine.py"]]


def test_g445_each_file_records_its_time_and_load_and_the_next_cap_follows_it(tmp_path, monkeypatch):
    """N5 G445: summary.json keeps each file's seconds, cap and load average; the next run's cap is the recorded time x
    MARGIN when that is above TIMEOUT and the file's BUDGET."""
    code, s = suite(tmp_path, monkeypatch, {"test_a.py": "def test_ok():\n    pass\n"}, timeout=3600)
    f = s["files"]["test_a.py"]
    assert code == 0 and f["seconds"] >= 0 and f["cap"] == 3600 and len(f["load"]) == 2
    s["files"]["test_a.py"]["seconds"] = 10_000.0
    (tmp_path / "out/summary.json").write_text(json.dumps(s))
    code, s = suite(tmp_path, monkeypatch, {"test_a.py": "def test_ok():\n    pass\n"}, timeout=3600)
    assert s["files"]["test_a.py"]["cap"] == round(rs.MARGIN * 10_000)
    assert rs.recorded_seconds(tmp_path / "nowhere") == {}
