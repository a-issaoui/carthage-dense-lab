"""tools/perf_stat.py (FIXES G328): parsing perf's CSV, the derived ratios, and one real run when perf is installed."""
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import perf_stat as ps  # noqa: E402

CSV = """# started on Thu Nov 13 14:00:00 2026

1000,,cycles:u,500,100.00,,
800,,instructions:u,500,100.00,0.80,insn per cycle
<not supported>,,dtlb_load_misses.walk_active,0,100.00,,
50,,LLC-loads,500,100.00,,
5,,LLC-load-misses,500,100.00,10.00,of all LL-cache accesses
"""


def test_parse_and_derive():
    c = ps.parse(CSV)
    assert c == {"cycles": 1000.0, "instructions": 800.0, "dtlb_load_misses.walk_active": None, "LLC-loads": 50.0,
                 "LLC-load-misses": 5.0}
    d = ps.derived(c)
    assert d["ipc"] == 0.8 and d["llc_miss_rate"] == 0.1 and d["walk_share"] is None and d["dtlb_miss_rate"] is None


def test_hybrid_pmu_rows_are_summed():
    c = ps.parse("10,,cpu_core/cycles/,1,100.00,,\n5,,cpu_atom/cycles/,1,100.00,,\n<not counted>,,cpu_atom/instructions/,0,0,,\n"
                 "8,,cpu_core/instructions/,1,100.00,,\n")
    assert c == {"cycles": 15.0, "instructions": 8.0}


PERF = shutil.which("perf") is not None and bool(ps.supported(["cycles"]))  # review r2 #2: installed and permitted


@pytest.mark.skipif(not PERF, reason="perf is not installed or not permitted")
def test_an_unknown_event_does_not_stop_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "EVENTS", ["cycles", "no_such_event.at_all"])
    out = tmp_path / "o.json"
    assert ps.main(["--out", str(out), "--", sys.executable, "-c", "print(1)"]) == 0
    r = json.loads(out.read_text())
    assert r["counters"]["cycles"] and r["counters"]["no_such_event.at_all"] is None


def test_no_usable_counter_still_runs_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "supported", lambda _e: [])
    out = tmp_path / "o.json"
    assert ps.main(["--out", str(out), "--", sys.executable, "-c", "print('{\"x\": 2}'); raise SystemExit(4)"]) == 4
    r = json.loads(out.read_text())
    assert r["output"] == [{"x": 2}] and all(v is None for v in r["counters"].values()) and r["ipc"] is None


def test_no_perf_binary_still_runs_the_command(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))  # no perf here (the command is given by absolute path)
    out = tmp_path / "o.json"
    assert ps.main(["--out", str(out), "--", sys.executable, "-c", "raise SystemExit(5)"]) == 5
    assert all(v is None for v in json.loads(out.read_text())["counters"].values())


def test_pid_mode_without_perf_writes_null_counters(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    out = tmp_path / "o.json"
    assert ps.main(["--out", str(out), "--pid", "1", "--seconds", "0"]) == 0
    r = json.loads(out.read_text())
    assert r["pid"] == 1 and all(v is None for v in r["counters"].values())
    assert ps.main(["--out", str(out), "--pid", str(2 ** 22 + 1), "--seconds", "0"]) == 1  # above pid_max: no process


def test_needs_exactly_one_target(tmp_path):
    assert ps.main(["--out", str(tmp_path / "o.json")]) == 2
    assert ps.main(["--out", str(tmp_path / "o.json"), "--pid", "1", "--", "true"]) == 2


@pytest.mark.skipif(not PERF, reason="perf is not installed or not permitted")
def test_real_run_keeps_the_commands_json_and_status(tmp_path):
    out = tmp_path / "o.json"
    code = "import json; print('noise'); print(json.dumps({'x': 1})); raise SystemExit(3)"
    assert ps.main(["--out", str(out), "--", sys.executable, "-c", code]) == 3
    r = json.loads(out.read_text())
    assert r["rc"] == 3 and r["output"] == [{"x": 1}]
    assert r["counters"]["cycles"] and r["counters"]["cycles"] > 0 and r["ipc"] is not None
