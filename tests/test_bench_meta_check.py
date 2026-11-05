"""tools/bench_meta_check.py (N5 E40 / E44): a report passes only with pinned model hashes, a probe answer for the
device state, and no refused row. CPU only."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_meta_check  # noqa: E402

PINS = {"a.cbin": "aa" * 32}
GOOD = {"metadata": {"models": [{"path": "/x/a.cbin", "sha256": "aa" * 32}], "models_changed_during_run": [],
                     "device_state_before": {"memory_used_mib": 4, "compute_pids": [], "graphics_processes": []}}}


def test_a_good_report_passes_and_each_fault_is_named():
    assert bench_meta_check.failures(GOOD, PINS) == []
    bad = json.loads(json.dumps(GOOD))
    bad["metadata"]["models"][0]["sha256"] = "bb" * 32
    bad["metadata"]["device_state_before"] = {"error": "RuntimeError: probe"}
    bad["metadata"]["refused"] = {"sequence": 3, "foreign_compute_pids": [4242]}
    out = bench_meta_check.failures(bad, PINS)
    assert len(out) == 3 and "pinned" in out[0] and "probe answer" in out[1] and "refused" in out[2]
    assert bench_meta_check.failures({"metadata": {}}, PINS)[0].startswith("metadata.models missing")
    for drop in ("models_changed_during_run",):  # Codex q25 #3
        partial = json.loads(json.dumps(GOOD))
        del partial["metadata"][drop]
        assert bench_meta_check.failures(partial, PINS) == ["models_changed_during_run missing: the models were not checked after the runs"]
    for pids in (None, "4242"):  # Codex q25 #2: no compute_pids list is no probe answer
        partial = json.loads(json.dumps(GOOD))
        partial["metadata"]["device_state_before"]["compute_pids"] = pids
        assert "not a probe answer" in bench_meta_check.failures(partial, PINS)[0]
    partial = json.loads(json.dumps(GOOD))
    del partial["metadata"]["device_state_before"]["compute_pids"]
    assert "not a probe answer" in bench_meta_check.failures(partial, PINS)[0]


def test_main_reads_the_pin_file(tmp_path):
    r, p = tmp_path / "r.json", tmp_path / "pins"
    r.write_text(json.dumps(GOOD))
    p.write_text(f"{'aa' * 32}  a.cbin\n")
    assert bench_meta_check.main([str(r), "--pins", str(p)]) == 0
    p.write_text(f"{'cc' * 32}  a.cbin\n")
    assert bench_meta_check.main([str(r), "--pins", str(p)]) == 1


def test_a_model_listed_twice_fails():
    dup = json.loads(json.dumps(GOOD))
    dup["metadata"]["models"].append(dict(dup["metadata"]["models"][0]))
    assert bench_meta_check.failures(dup, PINS) == ["a model is listed more than once: ['a.cbin', 'a.cbin']"]
