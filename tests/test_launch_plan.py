"""N5 H28: the launch plan (build/carthage-native plan: one pass captured as a graph, its kernel nodes read back) equals
the nsys captures launch for launch, with each capture's environment, rows and context class
(research/n5/cost/captures.json; queue 39's captures predate G164 / G165, so CARTHAGE_GEMV_PF=0 CARTHAGE_TRI1_NC1=0
restores their path; every capture predates G191's load-time GEMV choice, so CARTHAGE_GEMV_AUTOTUNE=off). GPU: run under tools/measuring_lock.py."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import plan_vs_capture  # noqa: E402
from carthage_cost import plans  # noqa: E402
from carthage_cost.data import captures  # noqa: E402

M = ROOT / "models/cbin"
CASES = captures()  # research/n5/cost/captures.json: one list for this test and carthage_cost (each capture's environment,
#                     rows and context class)


def plan(c: dict) -> dict:
    return json.loads(plans.plan(c))


@pytest.mark.parametrize("c", CASES, ids=[c["capture"] for c in CASES])
def test_plan_equals_the_capture(c):
    launches = ROOT / "profiles" / f"{c['capture']}.launches.json"
    for p in (launches, M / f"{c['model']}.cbin"):
        assert p.exists(), f"missing {p}"  # fail, not skip (ROADMAP V7)
    pl = plan(c)
    assert plan_vs_capture.diff(pl, json.loads(launches.read_text())) == []
    weights = [x for x in pl["launches"] if x["weight_bytes"]]
    assert all(x["layer"] >= -1 and x["tensors"] for x in weights)  # every weight read is named by its tensor


def test_the_plan_names_every_projection():
    pl = plan({"capture": "default", "model": "qwen2.5-0.5b-rtn-w4g64", "env": {}, "rows": 1, "long": False})
    named = {t for x in pl["launches"] for t in x["tensors"]}
    for li in range(pl["layers"]):
        for t in ("q", "k", "v", "o", "gate", "up", "down", "k_cache"):
            assert f"L{li}.{t}" in named, f"L{li}.{t}"
    assert {"embed", "final_norm"} <= named
