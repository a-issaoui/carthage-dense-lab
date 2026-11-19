"""N5 G621 b: the expert-cache fit (native/expert_fit.h). The server refused KAT under its default cap: the auto fit
counted the slab (KV + blocks) by its bytes, cudaMalloc took it in whole 2 MiB granules, and the device ended 1.8 MiB
above the cap less the reserve (research/n5/results/n35/e2e_preflight/refused_startup.log).

CPU:
- build/test_expert_fit's checks: KAT's numbers (the old fit 1.8 MiB above, the new one at or below with no block to
  spare), the worst case (Codex round 2: sub-granule KV buffers are credited nothing, a new sub-granule allocation is
  charged a whole granule), a sweep, the tiny models' caches.
- tools/carthage_cost/moe.py fit_plan equals the engine's expert_fit_plan on a grid, and ne1_fit equals it on a
  header's state, with the slab's scope (sliding windows: the cache alone) and any granularity.
- G570 (d): the P12 session fit (1,690 MiB of room above the device in use) is 1,060 blocks and 1,348 elastic in the
  model as in the engine.
GPU (under the measuring lock), the engine's own Engine::expert_fit on the tiny MoE model:
- the cudaMalloc granularity it measures at load equals the X5 allocation probe's 2 MiB on this GPU;
- CARTHAGE_TEST_FIT_DRY (TEST ONLY) feeds KAT's measured inputs through it: 1,057 blocks in the slab.
Fails, not skips, without the builds (make build/test_expert_fit build/carthage-native)."""
import itertools
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from carthage_cost import moe  # noqa: E402

EXE = ROOT / "build/test_expert_fit"
NATIVE = ROOT / "build/carthage-native"
KAT = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
MIB, G = 2**20, 2 * 2**20
BLOCK_KAT, BUF_KAT, NBUF_KAT, ALL_KAT = 1_671_168, 24 * MIB, 20, 40 * 256  # one block; 10 attention layers' K and V
KV_KAT = BUF_KAT * NBUF_KAT  # 480 MiB of fp16 KV at 24,576 (tests/test_carthage_cost_moe.py)
USED_KAT = 1897 * MIB + 8 * MIB // 10  # the device before the fit [measured twice, native/test_expert_fit.cpp]
TARGET_KAT = (3600 - 16) * MIB  # the server's cap less its reserve
FREE_KAT = 3721 * MIB


def slab_after(used: int, freed: int, kept: int, n: int, block: int, gran: int = G) -> int:
    """The device after the slab's allocation: what it held, less the KV freed, plus the slab in granules."""
    return used - freed + moe.device_cost(kept + n * block, gran)


def run(*args: str, stdin: str = "") -> subprocess.CompletedProcess:
    assert EXE.is_file(), "build/test_expert_fit missing (make build/test_expert_fit)"
    return subprocess.run([str(EXE), *args], input=stdin, capture_output=True, text=True, timeout=60)


def engine_plans(cases: list[tuple]) -> list[tuple]:
    """expert_fit_plan of each (target, used, free, block, gran, every, bufs, kept, scope), through the C++ eval:
    (blocks, slab), or ("refused", bytes over the target)."""
    lines = [" ".join(map(str, (t, u, f, b, g, a, k, int(s), len(bufs), *bufs))) for t, u, f, b, g, a, bufs, k, s in cases]
    p = run("eval", stdin="\n".join(lines) + "\n")
    assert p.returncode == 0, p.stderr
    out = [ln.split() for ln in p.stdout.splitlines()]
    assert len(out) == len(cases)
    return [("refused", int(s)) if n == "refused" else (int(n), s == "slab") for n, s in out]


def model_plan(*case) -> tuple:
    try:
        return moe.fit_plan(*case)
    except moe.FitRefused as e:
        return "refused", e.over


def test_every_check_passes():
    p = run()
    assert p.returncode == 0 and "FAIL" not in p.stdout and p.stdout.strip().endswith("all passed"), p.stdout


def test_the_model_plan_equals_the_engines():
    cases = []
    for blk, bufs, used, target, gran in itertools.product(
            (BLOCK_KAT, 2_506_752, 61_440, 4 * MIB, 3 * MIB + 7), ([], [BUF_KAT] * NBUF_KAT, [MIB] * 4, [MIB] * 3, [5]),
            (1800 * MIB, 1800 * MIB + 12_345, USED_KAT), (3584 * MIB, 1801 * MIB, 1799 * MIB, 3584 * MIB - 1),
            (G, 64 * 1024, 4 * MIB)):
        for free, scope in ((FREE_KAT, True), (3 * MIB, True), (0, True), (FREE_KAT, False)):
            cases.append((target, used, free, blk, gran, ALL_KAT, bufs, sum(bufs), scope))
    cases += [(TARGET_KAT, USED_KAT, FREE_KAT, BLOCK_KAT, G, 1, [BUF_KAT] * NBUF_KAT, KV_KAT, True),
              (TARGET_KAT, USED_KAT, FREE_KAT, 0, G, 10, [], 0, True), (TARGET_KAT, USED_KAT, FREE_KAT, 5, 0, 10, [], 0, True)]
    engine = engine_plans(cases)
    assert [model_plan(*c) for c in cases] == engine
    assert len({n for n, _ in engine}) > 20 and {True, False} <= {s for _, s in engine}
    assert sum(n == "refused" for n, _ in engine) > 10  # the targets below the memory in use


def test_kat_fits_under_the_servers_target():
    """The refused start, in the model's terms: the old count 1,058, the new 1,057 with the device at 3,583.8 MiB."""
    old = (TARGET_KAT - USED_KAT) // BLOCK_KAT
    after = [slab_after(USED_KAT, KV_KAT, KV_KAT, k, BLOCK_KAT) for k in (old, old - 1)]
    assert old == 1058 and round((after[0] - TARGET_KAT) / MIB, 1) == 1.8  # the measured refusal
    n, slab = moe.fit_plan(TARGET_KAT, USED_KAT, FREE_KAT, BLOCK_KAT, G, ALL_KAT, [BUF_KAT] * NBUF_KAT, KV_KAT, True)
    assert (n, slab) == (old - 1, True) and after[1] <= TARGET_KAT < after[0]
    assert round(after[1] / MIB, 1) == 3583.8


def test_sub_granule_kv_buffers_are_credited_nothing():
    """Codex round 2 P0 #1: four 1 MiB KV buffers between two 1 MiB allocations share their chunks, so freeing them
    may give nothing back: no slab, the cache alone in the one whole granule 3 MiB of room holds (2 blocks), at most
    103 MiB."""
    bufs = [MIB] * 4
    case = (103 * MIB, 100 * MIB, FREE_KAT, MIB, G, 64, bufs, sum(bufs), True)
    assert moe.kv_freed_granules(bufs) == 0 and moe.fit_plan(*case) == (2, False) == engine_plans([case])[0]
    assert 100 * MIB + moe.device_cost(2 * MIB) <= 103 * MIB


def test_a_slab_reaching_every_expert_keeps_all_but_one():
    """Codex round 3 P1: the slab's count capped at every expert less one, not dropped for an empty cache alone."""
    case = (100 * MIB, 100 * MIB, 16 * MIB, MIB, G, 4, [3 * MIB] * 4, 12 * MIB, True)
    assert moe.fit_plan(*case) == (3, True) == engine_plans([case])[0]


def test_a_device_above_its_target_before_the_fit_is_refused_by_name():
    """Codex round 4: 104 MiB in use against a 102 MiB target, nothing the fit can free: refused, 2.0 MiB over, the
    load must stop (the server refuses by name, never serving over the cap with an empty cache)."""
    case = (102 * MIB, 104 * MIB, FREE_KAT, MIB, G, 64, [], 0, True)
    with pytest.raises(moe.FitRefused, match=r"2\.0 MiB over .*the load must stop"):
        moe.fit_plan(*case)
    assert engine_plans([case]) == [("refused", 2 * MIB)] == [model_plan(*case)]
    regions = (102 * MIB, 104 * MIB, FREE_KAT, MIB, G, 64, [4 * MIB] * 2, 4 * MIB, True)  # 8 MiB freed, 4 MiB kept
    assert model_plan(*regions) == (2, True) == engine_plans([regions])[0]  # 104 - 8 + 6 = 102 MiB


def test_a_new_sub_granule_allocation_is_charged_a_whole_granule():
    """Codex round 2 P0 #2: with 1 MiB of slack a cache below one granule may need a fresh 2 MiB chunk: no block."""
    case = (101 * MIB, 100 * MIB, FREE_KAT, 61_440, G, 16, [], 0, True)
    assert moe.device_cost(1) == G and moe.fit_plan(*case) == (0, False) == engine_plans([case])[0]


def kat_like(windows: list[int] | None = None) -> dict:
    """A header of KAT's MoE shape at a scale the model reads quickly: 4 layers, 2 attention (K and V of 24 MiB at
    24,576), 256 experts of KAT's block."""
    c = {"num_experts": 256, "experts_per_tok": 8, "hidden": 2048, "heads": 16, "kv_heads": 2, "head_dim": 256,
         "v_head_dim": 256, "vocab": 1024, "intermediate": 0, "logits_div": 1.0, "tied_embeddings": True,
         "moe": {"slot_bytes": BLOCK_KAT, "inter": 512, "group": 128, "layers": [True] * 4}}
    if windows is not None:
        c["windows"] = windows * 4
    return {"config": c, "tensors": {"head.qweight": {"nbytes": 64 * MIB, "shape": [1]}}, "linears": {}}


@pytest.mark.parametrize("windows, gran", [(None, G), (None, 64 * 1024), ([4096], G), ([4096], 4 * MIB), ([0], G)])
def test_the_models_ne1_fit_mirrors_the_engine_with_its_scope(windows, gran, monkeypatch):
    monkeypatch.setattr(moe, "context", lambda: (53.9, "test"))
    h = kat_like(windows)
    st = moe.fit_state(h, 24576, gran=gran)
    assert st["scope"] == (not windows or not any(windows))  # a sliding window keeps the fixed layout (kv_slab_eligible)
    for cap in (st["used"] / MIB + 300.0, st["used"] / MIB + 18.5, st["used"] / MIB - 1.0):
        try:
            n = moe.ne1_fit(h, 24576, cap, 16.0, gran=gran)
        except moe.FitRefused as e:  # below the memory in use: the engine refuses the same way
            n = ("refused", e.over)
        target = int((cap - 16.0) * MIB)
        e_plan = engine_plans([(target, st["used"], 1 << 62, st["block"], gran, st["all"], st["bufs"], st["kept"],
                                st["scope"])])[0]
        assert (e_plan if e_plan[0] == "refused" else e_plan[0]) == n, (windows, gran, cap)


@pytest.mark.skipif(not KAT.exists(), reason="the KAT .cbin is not on this host")
def test_g570d_the_session_fit_and_the_elastic_count_equal_the_engine(monkeypatch):
    """P12 ran `session` with CARTHAGE_TEST_EXPERT_FIT_MIB=1690: a target 1,690 MiB above the device in use, which
    already held ne1_setup's buffers. The engine placed 1,060 blocks (1,348 at 1,024 positions) [measured]; the record's
    1,059 / 1,347 came from ne1_fit under a cap, whose 1,690 MiB experts group also held those buffers."""
    monkeypatch.setattr(moe, "context", lambda: (53.9, "fallback-constant"))
    h = moe.header(str(KAT))
    n, slab = moe.fit_plan(USED_KAT + 1690 * MIB, USED_KAT, FREE_KAT, moe.shape(h)["raw"], G, ALL_KAT,
                           [BUF_KAT] * NBUF_KAT, KV_KAT, True)
    assert (n, slab) == (1060, True) and moe.elastic_blocks(h, 24576, n, 1024) == 1348
    assert moe.elastic_blocks(h, 24576, 1057, 1024) == 1345 and moe.elastic_blocks(h, 24576, 1057, 24576) == 1057


@pytest.mark.skipif(not KAT.exists(), reason="the KAT .cbin is not on this host")
def test_the_models_kat_fit_keeps_the_cap_with_no_block_to_spare(monkeypatch):
    monkeypatch.setattr(moe, "context", lambda: (53.9, "fallback-constant"))
    h = moe.header(str(KAT))
    st = moe.fit_state(h, 24576, rows=16)
    assert st["scope"] and st["bufs"] == [BUF_KAT] * NBUF_KAT
    for cap, margin in ((3600.0, 16.0), (3600.0, 64.0), (3000.0, 16.0)):
        n = moe.ne1_fit(h, 24576, cap, margin, rows=16)
        after = [slab_after(st["used"], KV_KAT, st["kept"], k, st["block"]) for k in (n, n + 1)]
        assert 0 < n < st["all"] and after[0] <= (cap - margin) * MIB < after[1], (cap, margin, n)


def test_the_server_fits_and_admits_under_the_same_reserve():
    server = (ROOT / "native/server_main.cpp").read_text()
    assert "cdense_expert_fit(n->e, vram_cap - vram_reserve," in server
    assert re.search(r"su\.after \+ vram_reserve > vram_cap", server)


# ---- GPU: the engine's own fit on the tiny MoE model (tools/make_tiny.py qwen3_moe, as tests/test_ne1_adaptive.py)
@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    assert NATIVE.is_file(), "build/carthage-native missing (make build/carthage-native)"
    d = tmp_path_factory.mktemp("fit")
    for a in (["tools/make_tiny.py", "qwen3_moe", "--out-dir", str(d)],
              ["tools/convert.py", str(d / "qwen3_moe"), str(d / "m.cbin"), "--bits", "4", "--max-len", "1024"]):
        r = subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
    return str(d / "m.cbin")


def session(cbin: str, **env: str) -> str:
    base = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    full = {**base, "CARTHAGE_EXPERT_GPU_MB": "auto", "CARTHAGE_TEST_EXPERT_FIT_MIB": "64", "CARTHAGE_KV_STEP": "32", **env}
    p = subprocess.run([str(NATIVE), "session", cbin, "1", "256"], input="G 4 1 2 3\n", capture_output=True, text=True,
                       timeout=600, env={k: v for k, v in full.items() if v != ""})  # "": the variable unset
    assert p.returncode == 0, p.stderr[-2000:]
    return p.stderr


def test_the_engine_measures_the_cudamalloc_granularity_of_the_x5_probe(tiny):
    m = re.search(r"cudaMalloc granularity (\d+) B", session(tiny))
    assert m and int(m[1]) == G  # research/x5/results/alloc_probe_2026-11-02.txt: >= 2 MiB -> 2 MiB multiples [measured]


def dry(cbin: str, target: int, used: int, free: int, block: int, every: int, buf: int, nbuf: int, **env: str):
    err = session(cbin, CARTHAGE_TEST_FIT_DRY=f"{target} {used} {free} {block} {every} {buf} {nbuf}", **env)
    m = re.search(r"expert_fit: TEST dry plan (\d+) blocks, (slab|alone)", err)
    assert m, err[-1500:]
    return int(m[1]), m[2] == "slab"


def test_the_engines_fit_takes_kat_to_1057_blocks(tiny):
    """KAT's measured inputs through Engine::expert_fit itself (the measured granularity, the slab's scope)."""
    kat = (TARGET_KAT, USED_KAT, FREE_KAT, BLOCK_KAT, ALL_KAT, BUF_KAT, NBUF_KAT)
    assert dry(tiny, *kat) == (1057, True)
    alone = dry(tiny, *kat, CARTHAGE_KV_ELASTIC="0")  # out of the slab's scope: the cache alone, the KV kept
    assert alone == moe.fit_plan(TARGET_KAT, USED_KAT, FREE_KAT, BLOCK_KAT, G, ALL_KAT, [BUF_KAT] * NBUF_KAT, KV_KAT,
                                 False) and not alone[1]
    assert dry(tiny, 103 * MIB, 100 * MIB, FREE_KAT, MIB, 64, MIB, 4) == (2, False)  # Codex round 2 #1, the engine
    assert dry(tiny, 101 * MIB, 100 * MIB, FREE_KAT, 61_440, 16, 0, 0) == (0, False)  # Codex round 2 #2


def test_the_granularity_probe_runs_only_for_the_automatic_fit(tiny):
    """Codex round 2 P1 #3: an explicit budget (or every expert on the CPU) never probes; a TEST ONLY override
    replaces the measurement (the tiny models' whole cache is below one 2 MiB granule)."""
    assert "cudaMalloc granularity" not in session(tiny, CARTHAGE_EXPERT_GPU_MB="0", CARTHAGE_TEST_EXPERT_FIT_MIB="")
    assert "cudaMalloc granularity" not in session(tiny, CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB="0.2",
                                                   CARTHAGE_TEST_EXPERT_FIT_MIB="")
    m = re.search(r"cudaMalloc granularity (\d+) B \(CARTHAGE_TEST_ALLOC_GRAN\)",
                  session(tiny, CARTHAGE_TEST_ALLOC_GRAN="4096"))
    assert m and int(m[1]) == 4096
