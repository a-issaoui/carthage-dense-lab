"""N5 H8: tools/kernel_ab.py, the per-kernel paired A/B over nsys kernel summaries. CPU only (synthetic summaries)."""
import math
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import kernel_ab  # noqa: E402

HEAD = "Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n"


def summary(tmp_path, name, rows):
    """PREFIX.kernels.csv as tools/profile_decode.py leaves it: nsys's progress lines, then the table."""
    p = tmp_path / name
    body = "".join(f'1.0,{t},{n},0,0,0,0,0,"{k}"\n' for k, t, n in rows)
    Path(f"{p}.kernels.csv").write_text("Generating SQLite file x\nProcessing [x] with [y]...\n" + HEAD + body)
    return str(p)


def test_ratios_per_kernel_and_time_weighted_total(tmp_path):
    hb = "void qgemv_hb_kernel<(int)2, (int)1, (int)1, (bool)0>(const int *)"
    gm = "void qgemm_hb_kernel<(int)2>(const int *)"
    other = "void rope_kv_kernel(const int *)"
    base = [summary(tmp_path, f"b{i}", [(hb, 1000, 10), (gm, 4000, 2), (other, 50, 5)]) for i in range(2)]
    cand = [summary(tmp_path, "c0", [(hb, 1100, 10), (gm, 4000, 2), (other, 99, 5)]),
            summary(tmp_path, "c1", [(hb, 900, 10), (gm, 4400, 2), (other, 99, 5)])]
    rep = kernel_ab.compare(base, cand, re.compile("_hb_kernel"))
    assert set(rep) == {hb, gm, "total"}  # the regex selects; rope is not compared
    assert math.isclose(rep[hb]["ratio_median"], 1.0) and rep[hb]["ratio_min"] == 0.9 and rep[hb]["ratio_max"] == 1.1
    assert rep[hb]["base_ns"] == 100 and rep[hb]["instances"] == 10
    # the total weighs by time: pair 0 (1100 + 4000) / 5000, pair 1 (900 + 4400) / 5000
    assert math.isclose(rep["total"]["ratio_median"], (5100 / 5000 + 5300 / 5000) / 2) and rep["total"]["kernels"] == 2
    # the unselected kernels are the control (N5 E87): rope moved 99 / 50 in both pairs
    assert math.isclose(rep["total"]["rest_ratio_median"], 99 / 50)
    assert math.isclose(rep["total"]["vs_rest_min"], 5100 / 5000 / (99 / 50))
    assert math.isclose(rep["total"]["vs_rest_max"], 5300 / 5000 / (99 / 50))
    alone = kernel_ab.compare(base, cand, re.compile("_kernel"))  # nothing left over: no control
    assert "vs_rest_median" not in alone["total"]


def test_different_launches_or_no_match_are_refused(tmp_path):
    k = "void qgemv_hb_kernel<(int)1>(const int *)"
    b = summary(tmp_path, "b", [(k, 1000, 10)])
    with pytest.raises(SystemExit, match="launches differ"):
        kernel_ab.compare([b], [summary(tmp_path, "c", [(k, 1000, 11)])], re.compile("hb"))
    with pytest.raises(SystemExit, match="launches differ"):
        kernel_ab.compare([b], [summary(tmp_path, "d", [("void other(int)", 1000, 10)])], re.compile("hb|other"))
    with pytest.raises(SystemExit, match="launches differ"):  # equal within each pair, not across them (Codex q48 #3)
        kernel_ab.compare([b, summary(tmp_path, "b2", [(k, 1100, 11)])], [b, summary(tmp_path, "c2", [(k, 1100, 11)])],
                          re.compile("hb"))
    with pytest.raises(SystemExit, match="control kernels' launches differ"):  # Codex E87 r1 #1
        kernel_ab.compare([summary(tmp_path, "e", [(k, 1000, 10), ("void rope(int)", 50, 1)])],
                          [summary(tmp_path, "f", [(k, 1000, 10), ("void rope(int)", 100, 2)])], re.compile("hb"))
    with pytest.raises(SystemExit, match="no kernel matches"):
        kernel_ab.compare([b], [b], re.compile("nothing"))
    with pytest.raises(SystemExit, match="one candidate capture per base"):
        kernel_ab.compare([b, b], [b], re.compile("hb"))
