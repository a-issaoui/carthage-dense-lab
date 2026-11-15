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
