"""tools/pyright_check.py: the baseline comparison (no pyright run: `current` is replaced)."""
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pyright_check as pc  # noqa: E402

A = ("tools/a.py", "reportArgumentType", "Argument of type x")
B = ("tools/b.py", "reportCallIssue", "No overloads")


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pc, "BASELINE", tmp_path / "baseline.json")

    def go(now, base=None, argv=()):
        if base is not None:
            pc.BASELINE.write_text(json.dumps([{"file": f, "rule": r, "message": m, "count": n}
                                               for (f, r, m), n in base.items()]))
        monkeypatch.setattr(pc, "current", lambda: (Counter(now), {k: [7] * n for k, n in now.items()}))
        monkeypatch.setattr(sys, "argv", ["pyright_check.py", *argv])
        try:
            pc.main()
            rc = 0
        except SystemExit as e:
            rc = e.code
        return rc, capsys.readouterr().out
    return go


def test_baselined_errors_pass(run):
    rc, out = run({A: 2, B: 1}, {A: 2, B: 1})
    assert rc == 0 and "no new errors (3 baselined)" in out


def test_a_new_error_fails_with_its_location(run):
    rc, out = run({A: 1, B: 1}, {A: 1})
    assert rc == 1 and "tools/b.py:7: reportCallIssue: No overloads" in out


def test_a_higher_count_of_a_baselined_error_fails(run):
    rc, out = run({A: 3}, {A: 2})
    assert rc == 1 and "(3 now, 2 baselined)" in out


def test_fixed_errors_pass_and_are_reported(run):
    rc, out = run({A: 1}, {A: 2, B: 1})
    assert rc == 0 and "2 fixed: run --update" in out


def test_no_baseline_file_means_every_error_is_new(run):
    rc, _ = run({A: 1})
    assert rc == 1


def test_update_writes_the_current_errors(run):
    rc, _ = run({A: 2, B: 1}, argv=["--update"])
    assert rc == 0
    rows = json.loads(pc.BASELINE.read_text())
    assert {(r["file"], r["rule"], r["message"]): r["count"] for r in rows} == {A: 2, B: 1}
    assert run({A: 2, B: 1})[0] == 0


def test_the_committed_baseline_parses():
    rows = json.loads((Path(pc.ROOT) / "tools/pyright_baseline.json").read_text())
    assert rows and all(set(r) == {"file", "rule", "message", "count"} and r["count"] >= 1 for r in rows)
