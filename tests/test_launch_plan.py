"""N5 H28: the launch plan (build/carthage-native plan: one pass captured as a graph, its kernel nodes read back) equals
the nsys captures launch for launch, with each capture's environment (queue 39's captures predate G164 / G165, so
CARTHAGE_GEMV_PF=0 CARTHAGE_TRI1_NC1=0 restores their path). GPU: run under tools/measuring_lock.py."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import plan_vs_capture  # noqa: E402

M = ROOT / "models/cbin"
OLD = {"CARTHAGE_GEMV_PF": "0", "CARTHAGE_TRI1_NC1": "0"}
CASES = [  # (capture, model, environment over the default)
    ("q42a/0.5b_d0_128", "qwen2.5-0.5b-rtn-w4g64", {"CARTHAGE_GEMV_PF": "0"}),
    ("q42a/0.5b_d1_128", "qwen2.5-0.5b-rtn-w4g64", {}),
    ("q42a/0.5b_d2_128", "qwen2.5-0.5b-rtn-w4g64", {"CARTHAGE_GEMV_PF": "2"}),
    ("q42a/0.5b_d3_128", "qwen2.5-0.5b-rtn-w4g64", {"CARTHAGE_GEMV_PF": "3"}),
    ("q42a/0.5b_v0_128", "qwen2.5-0.5b-rtn-w4g64", OLD),
    ("q42a/0.5b_v2_128", "qwen2.5-0.5b-rtn-w4g64", {"CARTHAGE_GEMV_PF": "2", "CARTHAGE_TRI1_NC1": "0"}),
    ("q39/0.6b-g256head_def_128", "qwen3-0.6b-head-w4g256-prod-gptq", OLD),
    ("q39/0.6b-g64had_def_128", "qwen3-0.6b-gptq-had", OLD),
    ("q39/0.6b-w8g128_def_128", "qwen3-0.6b-w8g128-had", OLD),
    ("q39/1.5b_def_128", "qwen2.5-1.5b-m0", OLD),
    ("q39/1.5b-m0h8_def_128", "qwen2.5-1.5b-m0h8", OLD),
    ("q39/1.5b-mixed_def_128", "qwen2.5-1.5b-w4g64-v8-vdown-head8", OLD),
    ("q39/3b_def_128", "qwen2.5-3b-m0", OLD),
]


def plan(model: str, rows: int, env: dict) -> dict:
    e = {k: v for k, v in os.environ.items() if k not in ("CARTHAGE_GEMV_PF", "CARTHAGE_TRI1_NC1")} | env
    r = subprocess.run([str(ROOT / "build/carthage-native"), "plan", str(M / f"{model}.cbin"), str(rows)], env=e,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


@pytest.mark.parametrize("cap,model,env", CASES, ids=[c[0] for c in CASES])
def test_plan_equals_the_capture(cap, model, env):
    launches = ROOT / "profiles" / f"{cap}.launches.json"
    for p in (launches, M / f"{model}.cbin"):
        assert p.exists(), f"missing {p}"  # fail, not skip (ROADMAP V7)
    pl = plan(model, 1, env)
    assert plan_vs_capture.diff(pl, json.loads(launches.read_text())) == []
    weights = [x for x in pl["launches"] if x["weight_bytes"]]
    assert all(x["layer"] >= -1 and x["tensors"] for x in weights)  # every weight read is named by its tensor


def test_the_plan_names_every_projection():
    pl = plan("qwen2.5-0.5b-rtn-w4g64", 1, {})
    named = {t for x in pl["launches"] for t in x["tensors"]}
    for li in range(pl["layers"]):
        for t in ("q", "k", "v", "o", "gate", "up", "down", "k_cache"):
            assert f"L{li}.{t}" in named, f"L{li}.{t}"
    assert {"embed", "final_norm"} <= named
