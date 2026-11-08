"""N5 G139 (Phase C): tools/g139_summary.py, queue 49's read-out. CPU only (synthetic toy logs)."""
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import g139_summary  # noqa: E402


def log(tmp_path, name, graph, arms):
    """A g139_body chain line: arms = [(arm, blocks_per_sm, ms, us_per_barrier)]."""
    rec = {"mode": "chain", "stages": 5, "graph": {"ms": graph, "share": 0.7},
           "persistent": [{"arm": a, "blocks_per_sm": b, "ms": ms, "us_per_barrier": us, "share": 0.8} for a, b, ms, us in arms]}
    p = tmp_path / name
    p.write_text("noise\n" + json.dumps(rec) + "\n")
    return str(p)


def test_the_gate_per_model_over_runs(tmp_path):
    arms1 = [("sync", 1, 1.00, 1.0), ("sync", 2, 0.95, 2.0), ("split", 1, 0.93, 1.0), ("split", 2, 0.97, 2.0)]
    arms2 = [("sync", 1, 1.02, 1.0), ("sync", 2, 0.97, 2.0), ("split", 1, 0.95, 1.0), ("split", 2, 0.99, 2.0)]
    logs = [log(tmp_path, "g139_body_0.5b_1.log", 1.10, arms1), log(tmp_path, "g139_body_0.5b_2.log", 1.12, arms2),
            log(tmp_path, "g139_body_3b_1.log", 1.00, [("sync", 1, 0.999, 1.0), ("split", 1, 1.001, 1.0)])]
    rep = g139_summary.chain(str(tmp_path / "out.json"), logs)
    m = rep["0.5b"]
    assert m["runs"] == 2 and math.isclose(m["graph_ms"], 1.11)
    assert m["best_arm"] == "split" and math.isclose(m["best_ms"], 0.94) and m["arms"]["split"]["blocks_per_sm"] == 1
    assert math.isclose(m["barrier_cost_us"], 4 * 1.0) and math.isclose(m["saving_us"], 170.0)
    assert m["gate_beats_graph_by_more_than_barriers"] == 1 and m["gate_split_overlaps"] == 1
    # the 3B: 1 us saved < 4 us of barriers; split slower than sync
    assert rep["3b"]["gate_beats_graph_by_more_than_barriers"] == 0 and rep["3b"]["gate_split_overlaps"] == 0
    assert json.loads((tmp_path / "out.json").read_text())["3b"]["best_arm"] == "sync"


def test_a_log_not_named_by_model_and_run_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not g139_body_MODEL_RUN"):
        g139_summary.chain(str(tmp_path / "o.json"), [log(tmp_path, "chain.log", 1.0, [("sync", 1, 1.0, 1.0)])])


def test_the_sass_check_wants_exactly_the_three_engine_kernels(monkeypatch):
    """Codex G139 r1 #2: all three specialisations present in both and equal; a missing or different one fails."""
    k1, k2, k3 = g139_summary.GRAPH_KERNELS
    engine = {k1: "a", k2: "b", k3: "c", "_Z13qgemv2_kernelILi8E": "x"}
    toys = {"same": {k1: "a", k2: "b", k3: "c", "chain": "z"}, "missing": {k1: "a", k2: "b"},
            "differs": {k1: "a", k2: "b", k3: "d"}}
    monkeypatch.setattr(g139_summary.release_gate, "sass_hashes", lambda p: engine if p == "engine" else toys[p])
    assert g139_summary.sass("same", "engine") == []
    assert g139_summary.sass("missing", "engine") == [f"{k3}: not in the toy"]
    assert g139_summary.sass("differs", "engine") == [f"{k3}: SASS differs"]
