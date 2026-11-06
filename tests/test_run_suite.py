"""ROADMAP V7: tools/run_suite.py (one pytest process per test file), GPU-free."""
import json
import sys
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
