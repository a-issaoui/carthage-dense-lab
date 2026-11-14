"""The session-adaptive expert cache (N5 G359) on a tiny Qwen3-MoE checkpoint: any placement gives the same logits
(all-CPU, a static cache, the adaptive cache at several budgets, a batched prefill reading resident blocks), and the
engine's picks, hits and uploads equal tools/moe_route_stats.py's replay of the same run's routing."""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "carthage-native")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import moe_route_stats  # noqa: E402

LAYERS, EXPERTS = 2, 8  # the tiny checkpoint's MoE layers (layer 0 is dense) and experts (tools/make_tiny.py)
# a short prompt (sub-chunk prefill) + 40 tokens, a 60-row prompt (>= 48: the batched path) + 24, then 16 more
LINES = ["G 40 " + " ".join(str(1000 + 37 * i) for i in range(8)),
         "G 24 " + " ".join(str(2000 + 11 * i) for i in range(60)),
         "G 16 " + " ".join(str(3000 + 5 * i) for i in range(5))]


@pytest.fixture(scope="module")
def cbin(tmp_path_factory):
    if not os.path.exists(EXE):
        pytest.skip("native build missing (make native)")
    d = tmp_path_factory.mktemp("ne1")
    for a in (["tools/make_tiny.py", "qwen3_moe", "--out-dir", str(d)],
              ["tools/convert.py", str(d / "qwen3_moe"), str(d / "m.cbin"), "--bits", "4", "--max-len", "1024"]):
        r = subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
    return str(d / "m.cbin")


def block_mb(cbin: str) -> float:
    """One expert block in MiB, from the load log of a one-block cache."""
    p = session(cbin, [LINES[2]], CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB="0.2", CARTHAGE_NE1_ADAPT="0")
    m = re.search(r"NE1: (\d+) expert blocks \(([\d.]+) MiB\)", p["stderr"])
    assert m and int(m[1]) >= 1, p["stderr"][-500:]
    return float(m[2]) / int(m[1])


def session(cbin: str, lines: list[str], **env: str) -> dict:
    p = subprocess.run([EXE, "session", cbin, "1", "256"], input="\n".join(lines) + "\n", capture_output=True,
                       text=True, timeout=600, env=dict(os.environ, CARTHAGE_GATE_DIGEST="1", **env))
    assert p.returncode == 0, p.stderr[-2000:]
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    c = re.search(r"NE1: (\d+) routed experts served from the cache, (\d+) picks, (\d+) uploads", p.stderr)
    return {"tokens": [o["tok"] for o in out if "tok" in o],
            "digests": [o["logits_fnv64"] for o in out if "logits_fnv64" in o],
            "counters": tuple(int(x) for x in c.groups()) if c else None, "stderr": p.stderr}


def test_adaptive_cache_keeps_the_logits_and_matches_the_replay(cbin, tmp_path):
    mb = block_mb(cbin)
    ref = session(cbin, LINES, CARTHAGE_EXPERT_GPU_MB="0")
    assert len(ref["tokens"]) == 3 and len(ref["digests"]) == 3 and ref["counters"] is None
    static = session(cbin, LINES, CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB=str(3.5 * mb), CARTHAGE_NE1_ADAPT="0")
    assert (static["tokens"], static["digests"]) == (ref["tokens"], ref["digests"])
    # hits, every one-row pick counted (77 decoded tokens x layers x top-2), and no upload without the adaptation
    assert static["counters"][0] > 0 and static["counters"][1:] == (77 * LAYERS * 2, 0)
    evictions = 0
    for blocks, margin, half_life in ((1, 1, 4), (3, 1, 4), (3, 3, 128), (9, 2, 8), (LAYERS * EXPERTS, 1, 4)):
        dump = str(tmp_path / f"route_{blocks}_{margin}.bin")
        run = session(cbin, LINES, CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB=str((blocks + 0.5) * mb),
                      CARTHAGE_NE1_MARGIN=str(margin), CARTHAGE_NE1_HALF_LIFE=str(half_life), CARTHAGE_ROUTE_DUMP=dump)
        assert (run["tokens"], run["digests"]) == (ref["tokens"], ref["digests"]), (blocks, margin, half_life)
        sim = moe_route_stats.adaptive(moe_route_stats.read_calls(dump), LAYERS, EXPERTS,
                                       moe_route_stats.last_layers(LAYERS, EXPERTS, blocks), blocks, margin, half_life)
        assert sim["tokens"] == 40 + 24 + 16 - 3  # every decoded token of the three requests: the cache persists
        assert run["counters"] == (sim["hits"], sim["picks"], sim["uploads"]), (blocks, margin, half_life)
        evictions += sim["uploads"]
    assert evictions > 10  # the small budgets do replace blocks: the digests above cover uploads under use
    # a one-line placement (the other blocks start empty and fill in use) and a two-slot ring (the batched pass wraps
    # around the resident jobs it skips); the file names the engine's layer (layer 0 is dense), the replay the MoE layer
    place, dump = tmp_path / "place.txt", str(tmp_path / "route_place.bin")
    place.write_text("1 0\n")
    run = session(cbin, LINES, CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB=str(5.5 * mb), CARTHAGE_NE1_MARGIN="2",
                  CARTHAGE_NE1_HALF_LIFE="8", CARTHAGE_NE1_PLACEMENT=str(place), CARTHAGE_MOE_RING="2",
                  CARTHAGE_ROUTE_DUMP=dump)
    assert (run["tokens"], run["digests"]) == (ref["tokens"], ref["digests"])
    sim = moe_route_stats.adaptive(moe_route_stats.read_calls(dump), LAYERS, EXPERTS, [(0, 0)], 5, 2, 8)
    assert run["counters"] == (sim["hits"], sim["picks"], sim["uploads"]) and sim["uploads"] >= 4


def test_adaptive_parameters_are_validated(cbin):
    for env in ({"CARTHAGE_NE1_MARGIN": "0"}, {"CARTHAGE_NE1_HALF_LIFE": "0"}, {"CARTHAGE_NE1_MARGIN": "x"}):
        p = subprocess.run([EXE, "session", cbin, "1", "256"], input="", capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB="1", **env))
        assert p.returncode != 0 and "CARTHAGE_NE1_" in p.stderr, env
