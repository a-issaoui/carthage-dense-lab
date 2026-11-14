"""tools/argmax_direction.py (FIXES G333, R3 of the reassociation-tier gate): CPU only, synthetic ppllong records."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import argmax_direction as ad  # noqa: E402

TOOL = Path(ad.__file__)


def write(tmp, gold, ref, cand, pre=4):
    """gold / ref / cand: rows of scored ids; each window gets `pre` prefill ids in front."""
    w = tmp / "w.txt"
    w.write_text("".join(" ".join(map(str, [7] * pre + list(g))) + "\n" for g in gold))
    out = [w]
    for name, rows in (("ref", ref), ("cand", cand)):
        p = tmp / f"{name}.jsonl"
        p.write_text("".join(json.dumps({"nll": [0.0] * len(r), "argmax": list(map(int, r))}) + "\n" for r in rows))
        out.append(p)
    return out


def test_known_split(tmp_path):
    gold = [[1, 2, 3, 4], [5, 6, 7, 8]]
    ref = [[1, 2, 9, 9], [5, 9, 7, 9]]   # right at 0, 1 | 0, 2
    cand = [[1, 9, 3, 8], [9, 9, 7, 8]]  # loses (0,1), (1,0); wins (0,2), (1,3); (0,3) differs but neither is right
    w, r, c = write(tmp_path, gold, ref, cand)
    g, a, b = ad.load(w, 4, r, c)
    d = ad.direction(g, a, b, n_boot=200)
    assert (d["losses"], d["wins"], d["informative"], d["share"]) == (2, 2, 4, 0.5)
    assert d["discordant"] == 5 and d["scored_tokens"] == 8 and d["windows"] == 2
    assert d["top1_ref"] == 0.5 and d["top1_cand"] == 0.5


def test_gold_is_the_last_score_ids(tmp_path):
    w, r, c = write(tmp_path, [[1, 2]], [[1, 2]], [[7, 2]], pre=3)  # the prefill ids (7) are never the gold
    g, a, b = ad.load(w, 2, r, c)
    assert g.tolist() == [[1, 2]] and ad.direction(g, a, b, n_boot=10)["losses"] == 1


def test_window_bootstrap_is_wider_when_flips_cluster():
    rng = np.random.default_rng(1)
    g = np.zeros((200, 64), dtype=np.int64)
    spread_a, spread_b = np.zeros_like(g), np.zeros_like(g)
    flips = rng.choice(g.size, 800, replace=False)
    spread_a.flat[flips[:400]] = 1  # 400 wins, 400 losses, one by one across windows
    spread_b.flat[flips[400:]] = 1
    clus_a, clus_b = np.zeros_like(g), np.zeros_like(g)
    clus_a[:20, :20] = 1  # the same 400 / 400, in whole windows
    clus_b[20:40, :20] = 1
    s, c = ad.direction(g, spread_a, spread_b), ad.direction(g, clus_a, clus_b)
    assert s["share"] == c["share"] == 0.5
    assert c["share_ci95"][1] - c["share_ci95"][0] > 2 * (s["share_ci95"][1] - s["share_ci95"][0])


def test_verdict_rules():
    base = {"informative": 950, "share": 0.5, "share_ci95": [0.47, 0.53]}
    v = ad.verdict(base, 0.60, 400, 0.0473)
    assert v["passes"] and v["implied_bound_pts"] == pytest.approx(0.06 * 4.73)
    assert not ad.verdict(dict(base, share_ci95=[0.58, 0.64]), 0.60, 400, 0.0473)["passes"]
    few = ad.verdict(dict(base, informative=399), 0.60, 400, 0.0473)
    assert not few["passes"] and few["reason"] == "too few informative positions"
    assert ad.verdict(dict(base, share_ci95=[0.40, 0.46]), 0.60, 400, 0.0473)["implied_bound_pts"] == 0


def test_no_informative_position_is_not_a_pass():
    g = np.ones((3, 4), dtype=np.int64)
    d = ad.direction(g, g, g)
    assert d["share"] is None and not ad.verdict(d, 0.60, 1, 0.0473)["passes"]


@pytest.mark.parametrize("case", ["rows", "score", "short_window"])
def test_misaligned_inputs_are_refused(tmp_path, case):
    gold, ref, cand = [[1, 2, 3, 4]] * 2, [[1, 2, 3, 4]] * 2, [[1, 2, 3, 4]] * 2
    if case == "rows":
        cand = cand[:1]
    if case == "score":
        cand = [[1, 2, 3]] * 2
    w, r, c = write(tmp_path, gold, ref, cand, pre=0 if case == "short_window" else 4)
    p = subprocess.run([sys.executable, str(TOOL), str(w), "4", str(r), str(c)], capture_output=True, text=True)
    assert p.returncode == 2 and "argmax_direction:" in p.stderr


def test_cli_exit_codes(tmp_path):
    rng = np.random.default_rng(0)
    gold = rng.integers(10, 20, size=(50, 32))
    ref, cand = gold.copy(), gold.copy()
    ref[:, :8] = 1    # the candidate wins 400 positions
    cand[:, 8:10] = 1  # and loses 100: share 0.2
    w, r, c = write(tmp_path, gold.tolist(), ref.tolist(), cand.tolist())
    out = tmp_path / "v.json"
    p = subprocess.run([sys.executable, str(TOOL), str(w), "32", str(r), str(c), "--out", str(out)], capture_output=True)
    v = json.loads(out.read_text())
    assert p.returncode == 0 and v["passes"] and (v["losses"], v["wins"]) == (100, 400)
    p = subprocess.run([sys.executable, str(TOOL), str(w), "32", str(c), str(r)], capture_output=True)  # arms swapped
    assert p.returncode == 1
