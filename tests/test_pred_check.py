"""tools/pred_check.py (N5 E12): a prediction within its tolerance is OK; a miss is a MODEL BUG; a missing or
unparsable measurement is UNMEASURED; both fail the queue. CPU only."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import pred_check  # noqa: E402


def wlong_run(tmp, name, dt, first):
    d = tmp / name
    d.mkdir()
    t = [first + i * dt for i in range(9)]
    rows = [{"kind": "info"}] + [{"kind": "wlong", "run": r, "t": t} for r in range(3)]
    (d / "driver.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return str(d)


def test_judge_ranges_bounds_and_exact():
    v, miss = pred_check.judge({"predicted": 100}, 114)
    assert v == "OK" and miss is not None and abs(miss - 0.14) < 1e-12
    assert pred_check.judge({"predicted": 100}, 116)[0] == "MODEL BUG"
    assert pred_check.judge({"predicted": [78, 86]}, 81) == ("OK", 0.0)  # inside the range: no miss
    assert pred_check.judge({"predicted": [78, 86]}, 60)[0] == "MODEL BUG"  # 60 / 78 - 1 = -23%
    assert pred_check.judge({"predicted": 7, "tol": 0}, 7) == ("OK", 0.0)
    assert pred_check.judge({"predicted": 7, "tol": 0}, 8)[0] == "MODEL BUG"
    assert pred_check.judge({"bound": "<= 0.05"}, 0.004) == ("OK", None)
    assert pred_check.judge({"bound": "<= 0.05"}, 0.06) == ("MODEL BUG", None)
    # N5 E30: a missed prediction of exactly 0 is a MODEL BUG with an absolute miss, not a ZeroDivisionError
    assert pred_check.judge({"predicted": 0, "tol": 0}, 1) == ("MODEL BUG", 1)
    assert pred_check.judge({"predicted": 0, "tol": 0}, 0) == ("OK", 0.0)
    assert pred_check.judge({"predicted": [-1, 0]}, 0.5)[0] == "MODEL BUG"


def test_measures_wlong_and_every_corpus(tmp_path):
    run = wlong_run(tmp_path, "r", 0.0125, 66.5)  # 80 tok/s, TTFT 66.5 s
    assert abs(pred_check.measure({"kind": "wlong_tps", "run": run}) - 80.0) < 1e-6
    assert pred_check.measure({"kind": "wlong_ttft", "run": run}) == 66.5
    base = wlong_run(tmp_path, "b", 0.025, 66.5)  # 40 tok/s
    assert abs(pred_check.measure({"kind": "ratio", "run": run, "base": base}) - 2.0) < 1e-9
    log = tmp_path / "delta.log"
    log.write_text("wt2: 4 windows, delta +0.00187 [-0.00053, +0.00427], greedy agreement 0.98\n"
                   "src: 4 windows, delta +0.00063 [-0.00011, +0.00143], greedy agreement 0.99\n")
    assert pred_check.measure({"kind": "delta_upper", "file": str(log)}) == 0.00427  # the worst corpus, not the last
    (tmp_path / "s.json").write_text(json.dumps({"nonattn_ms": 5.9, "kernels": {"k": {"cv": 0.01}}}))
    assert pred_check.measure({"kind": "json", "file": str(tmp_path / "s.json"), "key": "kernels.k.cv"}) == 0.01
    (tmp_path / "n.json").write_text(json.dumps({"dt1": {"gpu__time_duration.sum": 10.31}}))  # E42: a dotted metric
    assert pred_check.measure({"kind": "json", "file": str(tmp_path / "n.json"), "key": "dt1.gpu__time_duration.sum"}) == 10.31
    with pytest.raises(KeyError):
        pred_check.measure({"kind": "json", "file": str(tmp_path / "n.json"), "key": "dt1.gpu__time_duration"})
    with pytest.raises(KeyError):  # Codex: a path through a number is unmeasured, not a crash
        pred_check.measure({"kind": "json", "file": str(tmp_path / "s.json"), "key": "nonattn_ms.x"})
    py = tmp_path / "py.log"  # E33: pytest omits a zero count; the last summary line wins; no summary is unmeasured
    py.write_text("....                [100%]\n190 passed in 69.85s (0:01:09)\n")
    assert pred_check.measure({"kind": "pytest", "file": str(py), "field": "failed"}) == 0
    assert pred_check.measure({"kind": "pytest", "file": str(py), "field": "passed"}) == 190
    py.write_text("== 9 passed in 1.0s ==\n==== 2 failed, 187 passed, 3 errors, 1 warning in 70.10s ====\n")
    assert pred_check.measure({"kind": "pytest", "file": str(py), "field": "failed"}) == 2
    assert pred_check.measure({"kind": "pytest", "file": str(py), "field": "errors"}) == 3
    py.write_text("....F               [ 75%]\n")
    with pytest.raises(ValueError):
        pred_check.measure({"kind": "pytest", "file": str(py), "field": "failed"})
    py.write_text("test_a.py   rc=0 2 passed in 1.67s\n"  # E74: a run_suite.py log, its per-file lines ignored
                  "SUITE: {'passed': 1591, 'failed': 0, 'error': 0, 'skipped': 7} - 0 file(s) with failures: []\n")
    assert pred_check.measure({"kind": "pytest", "file": str(py), "field": "failed"}) == 0
    assert pred_check.measure({"kind": "pytest", "file": str(py), "field": "passed"}) == 1591


def test_a_miss_or_a_lost_measurement_fails_the_queue(tmp_path):
    run = wlong_run(tmp_path, "r", 0.0125, 1.0)
    rows = [{"key": "hit", "predicted": 82, "measure": {"kind": "wlong_tps", "run": run}},
            {"key": "miss", "predicted": 120, "measure": {"kind": "wlong_tps", "run": run}},
            {"key": "lost", "predicted": 1, "measure": {"kind": "wlong_tps", "run": str(tmp_path / "absent")}}]
    out, bad = pred_check.check(rows)
    assert [v for _, _, v, _, _ in out] == ["OK", "MODEL BUG", "UNMEASURED"] and bad == 2
    f = tmp_path / "p.json"
    f.write_text(json.dumps(rows))
    r = subprocess.run([sys.executable, str(ROOT / "tools/pred_check.py"), str(f)], capture_output=True, text=True)
    assert r.returncode == 1 and "1 / 3 OK" in r.stdout
    rows[1]["drill"] = "nsys: profile the miss"
    f.write_text(json.dumps(rows))
    r = subprocess.run([sys.executable, str(ROOT / "tools/pred_check.py"), str(f)], capture_output=True, text=True)
    assert "drill down" in r.stdout and "- miss: nsys: profile the miss" in r.stdout  # D11
    f.write_text(json.dumps(rows[:1]))
    assert subprocess.run([sys.executable, str(ROOT / "tools/pred_check.py"), str(f)]).returncode == 0


def test_json_diff_is_the_difference_of_two_values(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"kernels": {"k.x": {"ms": 0.378}}}))
    (tmp_path / "b.json").write_text(json.dumps({"kernels": {"k.x": {"ms": 0.301}}}))
    m = {"kind": "json_diff", "file": str(tmp_path / "a.json"), "key": "kernels.k.x.ms",
         "file2": str(tmp_path / "b.json"), "key2": "kernels.k.x.ms"}
    assert abs(pred_check.measure(m) - 0.077) < 1e-12
    with pytest.raises(KeyError):
        pred_check.measure({**m, "key2": "kernels.nope"})


def test_json_ratio_is_the_quotient_of_two_values(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps({"aggregate": {"-7:0:3": {"tok_s": 130.0}}}))
    (tmp_path / "b.json").write_text(json.dumps({"aggregate": {"-7:0:3": {"tok_s": 125.0}}}))
    m = {"kind": "json_ratio", "file": str(tmp_path / "a.json"), "key": "aggregate.-7:0:3.tok_s",
         "file2": str(tmp_path / "b.json"), "key2": "aggregate.-7:0:3.tok_s"}
    assert abs(pred_check.measure(m) - 1.04) < 1e-12
