"""research/n5/results/moe_cache_replay/replay.py (N5 G428): LRU hit counts on a hand-checked synthetic trace."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "research/n5/results/moe_cache_replay/replay.py"
SPEC = importlib.util.spec_from_file_location("replay", SCRIPT)
assert SPEC and SPEC.loader
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)

# 2 layers, k = 2: two decode passes, then one 2-row pass
CALLS = [np.array(x, dtype=np.int32) for x in (
    [[0, 1]], [[0, 1]],            # pass 1: layer 0, layer 1
    [[1, 2]], [[1, 0]],            # pass 2
    [[2, 0], [1, 2]], [[3, 4], [0, 3]],  # pass 3 (multi-row)
)]


def test_global_lru() -> None:
    # cap 3: c0 miss miss; c1 miss miss, evicts (0,0); c2 (0,1) hit, (0,2) evicts (1,0); c3 (1,1) hit, (1,0) miss
    out = replay.lru(CALLS, 2, 3, per_layer=False)
    assert out["decode"] == {"rows": 4, "picks": 8, "pick_hits": 2, "request_hits": 0}


def test_per_layer_lru() -> None:
    # 2 per layer. L0: {0,1}; c2 hits 1, then {1,2}. L1: {0,1}; c3 hits both (a request hit), order 1,0.
    # multi: L0 rows [2,0] (1 hit) [1,2] (2 hits, request); L1 rows [3,4] (0) [0,3] (1)
    out = replay.lru(CALLS, 2, 4, per_layer=True)
    assert out["decode"] == {"rows": 4, "picks": 8, "pick_hits": 3, "request_hits": 1}
    assert out["multi"] == {"rows": 4, "picks": 8, "pick_hits": 4, "request_hits": 1}
    s = replay.both(out)
    assert s["all"]["pick"] == 7 / 16 and s["decode"]["request"] == 1 / 4


def test_zero_capacity_never_hits() -> None:
    out = replay.lru(CALLS, 2, 0, per_layer=False)
    assert out["decode"]["pick_hits"] == 0 and out["multi"]["pick_hits"] == 0


def test_cli_on_a_dump(tmp_path: Path) -> None:
    words = []
    for c in CALLS:
        words += [c.shape[0], c.shape[1], *c.ravel().tolist()]
    f = tmp_path / "route.bin"
    np.array(words, dtype=np.int32).tofile(f)
    r = subprocess.run([sys.executable, "-P", str(SCRIPT), str(f), "--layers", "2", "--experts", "5", "--blocks", "3,4"],
                       capture_output=True, text=True, check=True)
    rep = json.loads(r.stdout)[str(f)]
    assert rep["tokens"] == 4 and rep["calls"] == 6
    assert rep["results"]["4"]["per_layer"]["decode"]["pick"] == 3 / 8


# --- cost_replay.py (N5 G451): per-token counters and the ms per token model
COST_SCRIPT = ROOT / "research/n5/results/moe_cache_replay/cost_replay.py"
CSPEC = importlib.util.spec_from_file_location("cost_replay", COST_SCRIPT)
assert CSPEC and CSPEC.loader
cost = importlib.util.module_from_spec(CSPEC)
CSPEC.loader.exec_module(cost)

# 2 layers, k = 2, 4 decode tokens (one-row calls only)
DEC = [np.array(x, dtype=np.int32) for x in (
    [[0, 1]], [[0, 1]], [[1, 2]], [[1, 0]], [[0, 1]], [[2, 3]], [[0, 2]], [[1, 0]])]


def test_lru_tokens_equal_the_lru_replay_from_empty() -> None:
    for per_layer in (False, True):
        for cap in (0, 2, 3, 4):
            tok = cost.lru_tokens(DEC, 2, cap, per_layer)
            ref = replay.lru(DEC, 2, cap, per_layer)["decode"]
            assert int(tok["hits"].sum()) == ref["pick_hits"] and int(tok["picks"].sum()) == ref["picks"]
            if cap:  # every miss is an upload
                assert int(tok["uploads"].sum()) == ref["picks"] - ref["pick_hits"]


def test_lru_tokens_by_hand_and_budget() -> None:
    # per-layer, 2 a layer, empty: L0 calls [0,1] [1,2] [0,1] [0,2]; L1 [0,1] [1,0] [2,3] [1,0]
    tok = cost.lru_tokens(DEC, 2, 4, True)
    # L0: t1 hit 1, {1,2}; t2 hit 1, {1,0}; t3 hit 0, {0,2}. L1: t1 hits 1,0; t2 {2,3}; t3 misses 1,0
    assert tok["hits"].tolist() == [0, 3, 1, 1]
    assert tok["uploads"].tolist() == [4, 1, 3, 3]
    assert tok["n1"].tolist() == [0, 2, 2, 2]
    b = cost.lru_tokens(DEC, 2, 4, True, budget=1)
    assert b["uploads"].max() <= 1
    st = cost.lru_tokens(DEC, 2, 4, False, initial=[(1, 0), (1, 1)], budget=0)  # static placement
    assert st["uploads"].sum() == 0 and st["hits"].tolist() == [2, 2, 0, 2] and st["n1"].tolist() == [1, 1, 1, 1]


def test_adaptive_tokens_totals_equal_the_engine_replay() -> None:
    import moe_route_stats as mrs
    calls = DEC * 3
    for blocks, init in ((2, [(1, 3), (0, 3)]), (3, [(1, 3)]), (4, [])):
        for margin in (1, 2, 3):
            ref = mrs.adaptive(calls, 2, 4, init, blocks, margin, 2)
            tok = cost.adaptive_tokens(calls, 2, 4, init, blocks, margin, 2)
            assert (int(tok["hits"].sum()), int(tok["uploads"].sum())) == (ref["hits"], ref["uploads"])


def test_token_ms_charges_misses_hits_and_uploads() -> None:
    s = {"layers": 2, "k": 2, "H": 8, "E": 4, "raw": 1_000_000}
    z = {"hits": np.array([0, 2, 4, 4]), "n1": np.array([0, 2, 2, 2]), "uploads": np.array([0, 0, 0, 3]),
         "picks": np.array([4, 4, 4, 4])}
    ms = cost.token_ms(z, s)
    assert ms[0] == cost.cm.seconds(cost.cm.decode_token(s, 0.0, 0), fixed=True) * 1e3
    up = s["raw"] / (cost.cm.rate("pcie_gbs") * 1e9) * 1e3
    assert abs(ms[3] - ms[2] - 3 * up) < 1e-9          # each upload is serial: + raw / pcie
    assert ms[1] < ms[0] and ms[2] < ms[1]             # a hit is cheaper than a CPU read
    sm = cost.summary(z, s)
    assert sm["hit"] == 10 / 16 and sm["uploads_per_token"] == 0.75 and abs(sm["ms_mean"] - ms.mean()) < 1e-9


def test_lru_promotion_never_evicts_its_own_calls_hit() -> None:
    # 1 layer, cap 2, (0,0) oldest: call [2,0] hits 0, then 2 evicts 1 (not 0); the next call [0,1] hits 0 only
    calls = [np.array([[2, 0]], np.int32), np.array([[0, 1]], np.int32)]
    tok = cost.lru_tokens(calls, 1, 2, False, initial=[(0, 0), (0, 1)])
    assert tok["hits"].tolist() == [1, 1] and tok["uploads"].tolist() == [1, 1]
