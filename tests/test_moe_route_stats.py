"""tools/moe_route_stats.py (N5 G354, trace M0) on synthetic traces: the reader, the per-pass statistics and the
held-out placement score. CPU only."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import moe_route_stats as mrs  # noqa: E402


def dump(path, calls):
    with open(path, "wb") as f:
        for picks in calls:
            a = np.asarray(picks, dtype=np.int32)
            np.asarray(a.shape, dtype=np.int32).tofile(f)
            a.tofile(f)


def test_statistics_of_a_known_trace(tmp_path):
    # 2 layers, 4 passes of 2 rows, k 2; layer 0 always picks experts 0 and 1, layer 1 moves from (2, 3) to (4, 5)
    early, late = [[0, 1], [0, 1]], [[0, 1], [0, 1]]
    calls = [early, [[2, 3], [2, 3]]] * 2 + [late, [[4, 5], [4, 5]]] * 2
    p = tmp_path / "r.bin"
    dump(p, calls)
    s = mrs.stats(mrs.passes(mrs.read_calls(str(p)), 2), [2, 4], experts=8)
    assert (s["passes"], s["layers"], s["k"], s["rows_per_pass"], s["picks"]) == (4, 2, 2, [2], 32)
    assert s["touched"] == {"mean": 2.0, "max": 2} and s["rows_hist"] == {"2": 16}
    assert (s["blocks_used"], s["blocks"]) == (6, 16)
    # two blocks: layer 0's pair serves half of the picks, in sample and held out
    assert s["placement"]["2"] == {"held_out": 0.5, "in_sample": 0.5}
    # four blocks chosen on the first half miss layer 1's later experts; in sample the count ties break by (layer, expert)
    assert s["placement"]["4"] == {"held_out": 0.5, "in_sample": 0.75}


def test_refuses_a_broken_trace(tmp_path):
    p = tmp_path / "r.bin"
    np.asarray([2, 2, 0, 1, 2], dtype=np.int32).tofile(p)  # one id short
    with pytest.raises(ValueError, match="bad call"):
        mrs.read_calls(str(p))
    dump(p, [[[0, 1]], [[0, 1]], [[0, 1]]])
    with pytest.raises(ValueError, match="whole passes"):
        mrs.passes(mrs.read_calls(str(p)), 2)
    dump(p, [[[0, 1]], [[0, 1], [2, 3]]])
    with pytest.raises(ValueError, match="differ"):
        mrs.passes(mrs.read_calls(str(p)), 2)


def test_cli_writes_the_placement_in_the_engines_format(tmp_path):
    p, out = tmp_path / "r.bin", tmp_path / "place.txt"
    dump(p, [[[0, 1], [0, 2]], [[3, 3], [3, 1]]])  # layer 0: expert 0 twice; layer 1: expert 3 three times
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "moe_route_stats.py"), str(p), "2", "--blocks", "1",
                        "--place", str(out), "--place-blocks", "2"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["placement"]["1"]["in_sample"] == 3 / 8
    assert out.read_text() == "1 3\n0 0\n"  # "layer expert" lines, most used first (CARTHAGE_NE1_PLACEMENT)


def test_a_placement_fills_its_budget_and_passes_share_one_k(tmp_path):
    # the first half routes expert 0 only, the second expert 1: a two-block budget holds both (Codex n32 round 1 #1)
    p = tmp_path / "r.bin"
    dump(p, [[[0]], [[0]], [[1]], [[1]]])
    s = mrs.stats(mrs.passes(mrs.read_calls(str(p)), 1), [1, 2], experts=2)
    assert s["placement"]["1"]["held_out"] == 0.0 and s["placement"]["2"]["held_out"] == 1.0
    assert mrs.top(mrs.block_counts([[np.array([[1]])]]), 3, layers=2, experts=2) == [(0, 1), (0, 0), (1, 0)]
    dump(p, [[[0, 1]], [[0]]])
    with pytest.raises(ValueError, match="different k"):
        mrs.passes(mrs.read_calls(str(p)), 1)
