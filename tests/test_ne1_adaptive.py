"""The session-adaptive expert cache (N5 G359) on a tiny Qwen3-MoE checkpoint: any placement gives the same logits
(all-CPU, a static cache, the adaptive cache at several budgets, a batched prefill reading resident blocks), and the
engine's picks, hits and uploads equal tools/moe_route_stats.py's replay of the same run's routing."""
import json
import os
import platform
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


def test_verify_passes_of_2_to_16_rows_equal_one_row_decode(cbin):
    """N5 G356 c: a 2..16-row pass takes HG1 with its resident experts' rows on the GPU; every row's logits equal the
    one-row decode's for any placement, and CARTHAGE_ROWS_HG1=0 keeps the all-CPU rows path."""
    mb = block_mb(cbin)
    vlines = ["V" + ln[1:] for ln in LINES]
    ref = session(cbin, LINES, CARTHAGE_EXPERT_GPU_MB="0")
    seen = []
    for env in ({"CARTHAGE_EXPERT_GPU_MB": "0"},
                {"CARTHAGE_NE1": "1", "CARTHAGE_EXPERT_GPU_MB": str(3.5 * mb), "CARTHAGE_NE1_ADAPT": "0"},
                {"CARTHAGE_NE1": "1", "CARTHAGE_EXPERT_GPU_MB": str(3.5 * mb), "CARTHAGE_NE1_ADAPT": "0",
                 "CARTHAGE_ROWS_HG1": "0"},
                {"CARTHAGE_NE1": "1", "CARTHAGE_EXPERT_GPU_MB": str(2.5 * mb)},
                {"CARTHAGE_NE1": "1", "CARTHAGE_EXPERT_GPU_MB": str(64 * mb)}):
        got = session(cbin, vlines, **env)
        assert got["tokens"] == ref["tokens"], env
        assert got["digests"] == ref["digests"], env
        m = re.search(r"NE1 rows: (\d+) of (\d+) routed expert rows", got["stderr"])
        seen.append(tuple(int(x) for x in m.groups()) if m else None)
    # 77 tokens after the prefill rows, all through 2..16-row passes, and the 8- and 5-row prompts (two prefills each;
    # the 60-row one is batched): 2 experts per row in 2 MoE layers
    rows = 2 * LAYERS * (sum(int(ln.split()[1]) - 1 for ln in LINES) + 2 * (8 + 5))
    assert seen[0] is None and seen[2] is None  # no cache, and the knob off: the CPU rows path
    assert seen[4] == (rows, rows), seen  # a full cache serves every routed expert row
    for hits, picks in (seen[1], seen[3]):  # a partial one some; a layer with no resident expert routed is not counted
        assert 0 < hits < picks <= rows, seen


def test_adaptive_parameters_are_validated(cbin):
    for env in ({"CARTHAGE_NE1_MARGIN": "0"}, {"CARTHAGE_NE1_HALF_LIFE": "0"}, {"CARTHAGE_NE1_MARGIN": "x"}):
        p = subprocess.run([EXE, "session", cbin, "1", "256"], input="", capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB="1", **env))
        assert p.returncode != 0 and "CARTHAGE_NE1_" in p.stderr, env


# N5 G360: the C API's default budget ("auto") leaves the cache empty at create; cdense_expert_fit sizes it under a cap
FIT = r"""
import ctypes, json, sys
sys.path.insert(0, sys.argv[1])
from runtime.native_dense import NativeDense
cbin, mode, value = sys.argv[2], sys.argv[3], float(sys.argv[4])
d = NativeDense(cbin, 256)
fit = d._lib.cdense_expert_fit
fit.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.POINTER(ctypes.c_longlong), ctypes.c_char_p, ctypes.c_int]
used = d._lib.cdense_device_used_mib
used.argtypes, used.restype = [ctypes.c_void_p], ctypes.c_double
cap = used(d._h) + value if mode == "over_use" else value
out = {"fits": [], "tokens": []}
def do_fit():
    n, err = ctypes.c_longlong(-7), ctypes.create_string_buffer(512)
    rc = fit(d._h, cap, ctypes.byref(n), err, 512)
    out["fits"].append([rc, n.value, err.value.decode()])
if mode != "late":
    do_fit()
    do_fit()
for new, ids in ((40, [1000 + 37 * i for i in range(8)]), (24, [2000 + 11 * i for i in range(60)])):
    toks = []
    d.stream(ids, new, on_token=lambda t: toks.append(t) or True)
    out["tokens"].append(toks)
if mode == "late":
    do_fit()
d.close()
print(json.dumps(out))
"""


# N5 G621 b: the fit charges every allocation in whole cudaMalloc granules (2 MiB here), and this model's whole cache
# (16 blocks) is below one: its partial caches are fitted in 4 KiB granules (CARTHAGE_TEST_ALLOC_GRAN, TEST ONLY)
TINY_GRAN = {"CARTHAGE_TEST_ALLOC_GRAN": "4096"}


def fit_run(cbin: str, mode: str, value: float, **env: str) -> dict:
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    p = subprocess.run([sys.executable, "-c", FIT, ROOT, cbin, mode, str(value)], capture_output=True, text=True,
                       timeout=600, env=dict(e, **TINY_GRAN, **env))
    assert p.returncode == 0, p.stderr[-2000:]
    c = re.search(r"NE1: (\d+) routed experts served from the cache, (\d+) picks, (\d+) uploads", p.stderr)
    return dict(json.loads(p.stdout.splitlines()[-1]), counters=tuple(int(x) for x in c.groups()) if c else None)


def test_the_default_budget_is_fitted_under_a_cap(cbin):
    if not os.path.exists(os.path.join(ROOT, "build", "libcarthage_dense.so")):
        pytest.skip("native build missing (make native)")
    mb = block_mb(cbin)
    ref = fit_run(cbin, "abs", 1e6, CARTHAGE_EXPERT_GPU_MB="0")  # every expert on the CPU: nothing to fit
    assert ref["fits"] == [[0, 0, ""], [0, 0, ""]] and ref["counters"] is None and len(ref["tokens"][0]) == 40
    auto = fit_run(cbin, "over_use", 3.5 * mb)  # no variable set: the cap leaves 3.5 blocks -> 3, a second call keeps them
    if platform.libc_ver()[1] != "2.39":  # the GPU expf port is validated against glibc 2.39 only: auto keeps the CPU
        assert auto["fits"] == [[0, 0, ""], [0, 0, ""]] and auto["counters"] is None and auto["tokens"] == ref["tokens"]
        return
    assert auto["fits"] == [[0, 3, ""], [0, 3, ""]] and auto["tokens"] == ref["tokens"]
    assert auto["counters"][0] > 0 and auto["counters"][2] > 0  # the adaptive cache served and replaced blocks
    whole = fit_run(cbin, "abs", 1e6, CARTHAGE_EXPERT_GPU_MB="auto")  # a cap far above the model: every block
    assert whole["fits"][0] == [0, LAYERS * EXPERTS, ""] and whole["tokens"] == ref["tokens"]
    none = fit_run(cbin, "abs", 0.0)  # a cap under the memory in use: refused by name (G621 b, Codex round 4)
    assert none["fits"][0][0] == -1 and "the load must stop" in none["fits"][0][2] and none["tokens"] == ref["tokens"]
    late = fit_run(cbin, "late", 1e6)  # after a request the fit is refused and the cache stays empty
    assert late["fits"][0][0] == -1 and "already run a pass" in late["fits"][0][2] and late["tokens"] == ref["tokens"]


# N5 G380 b: the fitted cache and the fp16 KV share one slab; the KV's stride grows in steps as the context does and
# shrinks at the start of a request, the cache holds what the KV does not cover
KV_LINES = ["G 40 " + " ".join(str(1000 + 37 * i) for i in range(8)),     # decode grows 32 -> 64
            "V 80 " + " ".join(str(2000 + 11 * i) for i in range(20)),    # plain to 128, shrinks, verify rows regrow
            "G 16 " + " ".join(str(3000 + 5 * i) for i in range(5)),      # a new conversation: shrinks, no live row
            "C 100 " + " ".join(str(4000 + 7 * i) for i in range(30)),    # appended; three growths under live rows
            "G 60 " + " ".join(str(5000 + 3 * i) for i in range(150)),    # a batched prompt, then 192 and 224
            "R 20",                                                       # the served prefix reuse:
            "C 30 " + " ".join(str(6000 + 13 * i) for i in range(10)),    # shrinks with 20 live rows
            "C 40 " + " ".join(str(7000 + 17 * i) for i in range(100)),   # grows at the start of a request
            "C 52 " + " ".join(str(8000 + 19 * i) for i in range(6))]     # to the session's last position (254)


def kv_run(cbin: str, mb: float, **env: str) -> dict:
    p = subprocess.run([EXE, "session", cbin, "1", "256"], input="\n".join(KV_LINES) + "\n", capture_output=True,
                       text=True, timeout=600,
                       env={**os.environ, "CARTHAGE_GATE_DIGEST": "1", "CARTHAGE_EXPERT_GPU_MB": "auto",
                            "CARTHAGE_TEST_EXPERT_FIT_MIB": str(6.5 * mb), **TINY_GRAN, **env})
    assert p.returncode == 0, p.stderr[-2000:]
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    return {"tokens": [o["tok"] for o in out if "tok" in o],
            "digests": [o["logits_fnv64"] for o in out if "logits_fnv64" in o],
            "kv": [o["kv_fnv64"] for o in out if "kv_fnv64" in o],
            "state": next(o["kv_state"] for o in out if "kv_state" in o), "stderr": p.stderr}


def test_elastic_kv_keeps_the_logits_across_growths_and_shrinks(cbin):
    mb = block_mb(cbin)
    ref = session(cbin, KV_LINES, CARTHAGE_EXPERT_GPU_MB="0")  # every expert on the CPU, the fixed layout
    assert len(ref["tokens"]) == 8 and len(ref["digests"]) == 8
    fixed = kv_run(cbin, mb, CARTHAGE_KV_ELASTIC="0")
    assert fixed["state"][0] == 0 and fixed["state"][1] == 256 and fixed["state"][3:] == [0, 0, 0]
    assert (fixed["tokens"], fixed["digests"]) == (ref["tokens"], ref["digests"])
    runs = {}
    for step in (32, 48, 250):  # 48: 256 is not a multiple; 250: one growth, in the last line
        run = runs[step] = kv_run(cbin, mb, CARTHAGE_KV_STEP=str(step))
        assert (run["tokens"], run["digests"]) == (ref["tokens"], ref["digests"]), step
        m = re.search(r"KV: elastic in steps of (\d+) positions, (\d+) expert blocks at \d+ positions, (\d+) at 256",
                      run["stderr"])
        assert m and int(m[1]) == step, run["stderr"][-600:]
        small, full = int(m[2]), int(m[3])
        # the slab holds what the fixed layout holds; at the full context the cache is the fixed one (a block less
        # when the boundary does not fall on a block), below it the KV's unused bytes are expert blocks
        assert fixed["state"][2] - 1 <= full <= fixed["state"][2] and small <= LAYERS * EXPERTS
        assert full < small if step < 250 else full <= small
        elastic, cap, usable, grows, shrinks, evicted = run["state"]
        assert elastic == 1 and cap == 256 and usable == full  # the last line ends at the last position
        if step == 250:
            assert (grows, shrinks) == (1, 0)
    # the committed rows are the fixed layout's bytes whatever moved them
    assert runs[32]["kv"] == runs[250]["kv"] == runs[48]["kv"] == fixed["kv"] and len(set(fixed["kv"])) == 8
    _, _, _, grows, shrinks, evicted = runs[32]["state"]
    # 32: 64 (G); 96, 128, a shrink to 64, 96, 128 under verify rows (V); a shrink to 64 (G); 96, 128, 160 (C); 192,
    # 224 (G); a shrink to 64 with 20 live rows (C); 160 at the start of a request, 192 (C); 224, 256 (C)
    assert (grows, shrinks) == (14, 3), runs[32]["state"]
    assert evicted >= 6, runs[32]["state"]  # every growth past the initial fill covers occupied blocks
    assert "KV: 14 growths, 3 shrinks" in runs[32]["stderr"]


def test_elastic_kv_stays_off_outside_its_scope(cbin):
    mb = block_mb(cbin)
    for env in ({"CARTHAGE_NE1_ADAPT": "0"}, {"CARTHAGE_KV_STEP": "256"}, {"CARTHAGE_KV_STEP": "0"},
                {"CARTHAGE_TEST_EXPERT_FIT_MIB": str(64 * mb)}):  # a static cache; no step below max_len; all fit
        run = kv_run(cbin, mb, **env)
        assert run["state"][0] == 0 and run["state"][1] == 256 and "KV: elastic" not in run["stderr"], env


# N5 G397: the tiny model's moves are too small to show a copy the next pass does not wait for; the 30B's are not
CODER_30B = "/models/carthage-archive/models/cbin/qwen3-coder-30b-a3b-w4g128.cbin"


@pytest.mark.skipif(not (os.path.exists(EXE) and os.path.exists(CODER_30B)), reason="needs the build and the 30B")
def test_elastic_kv_is_exact_on_the_30b_when_a_decode_crosses_a_step():
    """The lines that split before the fix: a decode growing 2,048 -> 3,072 at position 2,048, a rollback and an
    append, a new conversation (a shrink), and a second growth under live rows."""
    lines = open(os.path.join(ROOT, "tests", "fixtures", "g397_kv_lines.txt")).read()
    runs = []
    for elastic in ("0", "1"):
        p = subprocess.run([EXE, "session", CODER_30B, "1", "8192", "512"], input=lines, capture_output=True,
                           text=True, timeout=900,
                           env={**os.environ, "CARTHAGE_GATE_DIGEST": "1", "CARTHAGE_EXPERT_GPU_MB": "auto",
                                "CARTHAGE_TEST_EXPERT_FIT_MIB": "1700", "CARTHAGE_KV_ELASTIC": elastic})
        assert p.returncode == 0, p.stderr[-2000:]
        out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
        runs.append({"tokens": [o["tok"] for o in out if "tok" in o],
                     "digests": [(o["logits_fnv64"], o["kv_fnv64"]) for o in out if "logits_fnv64" in o],
                     "state": next(o["kv_state"] for o in out if "kv_state" in o)})
    fixed, elastic = runs
    assert fixed["state"][0] == 0 and elastic["state"][0] == 1
    assert elastic["state"][3] >= 3 and elastic["state"][4] >= 1, elastic["state"]  # growths, shrinks
    assert len(fixed["digests"]) == 4 and elastic["digests"] == fixed["digests"]
    assert elastic["tokens"] == fixed["tokens"]
