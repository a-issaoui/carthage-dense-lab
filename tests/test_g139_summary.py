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
    ks = g139_summary.GRAPH_KERNELS
    assert len(ks) == 6  # W4 and W8 (G169): NC 1, NC 2, PF depth 1
    engine = {**{k: str(i) for i, k in enumerate(ks)}, "_Z13qgemv2_kernelILi8ELi16E": "x"}
    last = ks[-1]
    toys = {"same": {**{k: str(i) for i, k in enumerate(ks)}, "chain": "z"},
            "missing": {k: str(i) for i, k in enumerate(ks[:-1])},
            "differs": {**{k: str(i) for i, k in enumerate(ks)}, last: "d"}}
    monkeypatch.setattr(g139_summary.release_gate, "sass_hashes", lambda p: engine if p == "engine" else toys[p])
    assert g139_summary.sass("same", "engine") == []
    assert g139_summary.sass("missing", "engine") == [f"{last}: not in the toy"]
    assert g139_summary.sass("differs", "engine") == [f"{last}: SASS differs"]


def test_g169_stages_against_the_engine_classes(tmp_path):
    """o / down calibrate (the engine's own kernels); tri and pair against the separate and concatenated GEMVs."""
    cap = tmp_path / "cap"
    cap.mkdir()
    classes = [{"role": "qkv", "us_median": 7.0}, {"role": "o", "us_median": 5.0}, {"role": "gateup", "us_median": 30.0},
               {"role": "down", "us_median": 16.0}, {"role": "head", "us_median": 700.0}]
    (cap / "0.5b_def_128.launches.json").write_text(json.dumps({"layers": 24, "classes": classes}))
    us = [3.0, 2.0, 2.5, 5.0, 14.0, 14.0, 27.0, 16.8]  # q k v o gate up gateup down
    for r, scale in ((1, 1.0), (2, 1.0), (3, 2.0)):  # the median over runs ignores the outlier run
        specs = g139_summary.SPECS["m05"][0].split(",")
        rec = {"mode": "stages", "stages": [{"spec": sp, "us": u * scale} for sp, u in zip(specs, us, strict=True)]}
        (tmp_path / f"g169_m05_{r}.log").write_text(json.dumps(rec) + "\n")
    rep = g139_summary.stages(str(tmp_path / "o.json"), str(cap), sorted(str(p) for p in tmp_path.glob("g169_*.log")))
    m = rep["m05"]
    assert math.isclose(m["o_ratio"], 1.0) and math.isclose(m["down_ratio"], 16.8 / 16.0)
    assert math.isclose(m["tri_over_separate"], 7.0 / 7.5) and math.isclose(m["pair_over_separate"], 30.0 / 28.0)
    assert math.isclose(m["pair_over_concat"], 30.0 / 27.0)
    assert math.isclose(m["tri_over_separate_norm"], 7.0 / 7.5 * 1.0)  # o calibrates at 1: unchanged (E88)
    assert math.isclose(m["pair_over_concat_norm"], 30.0 / 27.0 * 16.8 / 16.0)  # the toy's down ran 5% slow: corrected
    assert math.isclose(m["qkv_saving_us"], 24 * (7.0 - 7.5)) and math.isclose(m["gateup_saving_us"], 24 * 3.0)
    bad = tmp_path / "g169_m05_9.log"
    swapped = g139_summary.SPECS["m05"][0].split(",")
    swapped[2], swapped[3] = swapped[3], swapped[2]  # v and o swapped: refused, not mislabelled
    bad.write_text(json.dumps({"mode": "stages", "stages": [{"spec": sp, "us": 1.0} for sp in swapped]}) + "\n")
    with pytest.raises(SystemExit, match="expected"):
        g139_summary.stages(str(tmp_path / "o.json"), str(cap), [str(bad)])
