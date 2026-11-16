"""Prefill passes sharing one expert stream (N5 G366 d) on a tiny Qwen3-MoE checkpoint: a request's batched pieces run
layer by layer on one stream, and every piece's logits and KV are those of its own pass (CARTHAGE_MOE_SHARE=1)."""
import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "carthage-native")
CHUNK = 64


def ids(n: int, seed: int) -> str:
    return " ".join(str(100 + (seed + 37 * i) % 3000) for i in range(n))


# fresh prompts of 2, 3, 4 and 5 pieces (a batched last piece, then a tail under 48 rows: the CPU path), one piece,
# then a prompt continued twice at an arbitrary offset (the reuse path: pieces cut at absolute multiples of the chunk)
LINES = [f"G 6 {ids(2 * CHUNK, 1)}", f"G 6 {ids(2 * CHUNK + 50, 2)}", f"G 6 {ids(3 * CHUNK + 20, 3)}",
         f"G 6 {ids(4 * CHUNK, 4)}", f"G 6 {ids(4 * CHUNK + 60, 5)}", f"G 6 {ids(CHUNK, 6)}",
         f"G 9 {ids(70, 7)}", f"C 5 {ids(150, 8)}", f"C 5 {ids(3 * CHUNK + 5, 9)}"]
# batched passes and expert streams of LINES at a share of 1, 2 and 3 pieces (pieces of >= 48 rows; a group never
# leaves a single batched piece behind when it can hold 3): the C lines start at 78 and 232 rows
PASSES = 2 + 3 + 3 + 4 + 5 + 1 + 1 + 2 + 2
STREAMS = {1: PASSES, 2: 1 + 2 + 2 + 2 + 3 + 1 + 1 + 1 + 1, 3: 1 + 1 + 1 + 2 + 2 + 1 + 1 + 1 + 1}


@pytest.fixture(scope="module")
def cbin(tmp_path_factory):
    if not os.path.exists(EXE):
        pytest.skip("native build missing (make native)")
    d = tmp_path_factory.mktemp("share")
    for a in (["tools/make_tiny.py", "qwen3_moe", "--out-dir", str(d)],
              ["tools/convert.py", str(d / "qwen3_moe"), str(d / "m.cbin"), "--bits", "4", "--max-len", "1024"]):
        r = subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
    return str(d / "m.cbin")


def session(cbin: str, **env: str) -> dict:
    p = subprocess.run([EXE, "session", cbin, "1", "512", str(CHUNK)], input="\n".join(LINES) + "\n",
                       capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, CARTHAGE_GATE_DIGEST="1", **env))
    assert p.returncode == 0, p.stderr[-2000:]
    out = [json.loads(ln) for ln in p.stdout.splitlines() if ln.startswith("{")]
    m = re.search(r"MoE prefill: (\d+) batched passes on (\d+) expert streams", p.stderr)
    return {"tokens": [o["tok"] for o in out if "tok" in o],
            "digests": [(o["logits_fnv64"], o["kv_fnv64"]) for o in out if "logits_fnv64" in o],  # logits, whole KV
            "streams": tuple(int(x) for x in m.groups()) if m else None, "stderr": p.stderr}


@pytest.mark.parametrize("env", [
    {"CARTHAGE_EXPERT_GPU_MB": "0"},                                                  # every expert streamed
    {"CARTHAGE_EXPERT_GPU_MB": "0", "CARTHAGE_MOE_RING": "2"},                        # the ring wraps inside a layer
    {"CARTHAGE_NE1": "1", "CARTHAGE_EXPERT_GPU_MB": "BLOCKS5", "CARTHAGE_NE1_MARGIN": "1",
     "CARTHAGE_NE1_HALF_LIFE": "4", "CARTHAGE_MOE_RING": "2"},                        # resident blocks, replaced in use
    {"CARTHAGE_EXPERT_GPU_MB": "0", "CARTHAGE_KV8": "1"},                             # INT8 KV and its scales
], ids=["stream", "ring2", "adaptive", "kv8"])
def test_shared_streams_keep_every_piece(cbin, env):
    if env["CARTHAGE_EXPERT_GPU_MB"] == "BLOCKS5":
        one = subprocess.run([EXE, "session", cbin, "1", "512"], input="", capture_output=True, text=True, timeout=600,
                             env=dict(os.environ, CARTHAGE_NE1="1", CARTHAGE_EXPERT_GPU_MB="0.2", CARTHAGE_NE1_ADAPT="0"))
        m = re.search(r"NE1: (\d+) expert blocks \(([\d.]+) MiB\)", one.stderr)
        assert m, one.stderr[-500:]
        env = dict(env, CARTHAGE_EXPERT_GPU_MB=str(5.5 * float(m[2]) / int(m[1])))
    ref = session(cbin, CARTHAGE_MOE_SHARE="1", **env)
    assert len(ref["tokens"]) == len(LINES) and len(ref["digests"]) == len(LINES)
    assert ref["streams"] == (PASSES, STREAMS[1])
    for share in (2, 3):
        run = session(cbin, CARTHAGE_MOE_SHARE=str(share), **env)
        assert (run["tokens"], run["digests"]) == (ref["tokens"], ref["digests"]), share
        assert run["streams"] == (PASSES, STREAMS[share]), share
    assert session(cbin, **env)["streams"] == (PASSES, STREAMS[3])  # the default: 3 pieces


def test_the_share_is_validated(cbin):
    for bad in ("0", "x", "65"):
        p = subprocess.run([EXE, "session", cbin, "1", "512"], input="", capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, CARTHAGE_MOE_SHARE=bad))
        assert p.returncode != 0 and "CARTHAGE_MOE_SHARE" in p.stderr, bad


def test_the_fused_dense_epilogue_keeps_one_piece_per_stream(cbin):
    """CARTHAGE_D_RESFUSE leaves the next layer's quantised input in scratch the pieces share: no group with it."""
    run = session(cbin, CARTHAGE_D_RESFUSE="1", CARTHAGE_EXPERT_GPU_MB="0")
    assert run["streams"] == (PASSES, STREAMS[1])


@pytest.fixture(scope="module")
def cbin_long(tmp_path_factory):
    """The tiny Qwen3-MoE at a 4,096 window: a prompt of five 512-row pieces runs as groups of 3 and 2 (G366 d)."""
    if not os.path.exists(EXE):
        pytest.skip("native build missing (make native)")
    d = tmp_path_factory.mktemp("stop")
    for a in (["tools/make_tiny.py", "qwen3_moe", "--out-dir", str(d)],
              ["tools/convert.py", str(d / "qwen3_moe"), str(d / "m.cbin"), "--bits", "4", "--max-len", "4096"]):
        r = subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
    return str(d / "m.cbin")


def test_g410_a_prefill_stopped_between_shared_groups_keeps_them_exactly(cbin_long):
    """N5 G410 on the MoE path: stopped after its first group (3 pieces), a 2,100-row prefill keeps 1,536 rows; the next
    request reuses exactly those and its tokens and logits equal a fresh prefill's."""
    import hashlib
    sys.path.insert(0, ROOT)
    from runtime import native_dense
    prompt = [100 + (11 + 37 * i) % 3000 for i in range(2100)]
    e = native_dense.NativeDense(cbin_long, max_len=4096)
    try:
        e.set_reuse(0)
        _, toks0, lg0 = e.debug_generate(prompt, 4)
        e.set_reuse(64)
        e.stream(prompt[1500:1600], 1)  # a record with nothing in common
        e.set_stop_after(1)
        try:
            n, st = e.stream(prompt, 4)
        finally:
            e.set_stop_after(-1)
        assert n == 0 and st["finish"] == "callback"
        k, toks, lg = e.debug_generate(prompt, 4)
        assert k == 1536 and (toks, hashlib.sha256(lg).hexdigest()) == (toks0, hashlib.sha256(lg0).hexdigest())
    finally:
        e.close()


FAULT_RUN = """
import json, sys
sys.path.insert(0, {root!r})
from runtime import native_dense
e = native_dense.NativeDense({cbin!r}, max_len=4096)
prompt = [100 + (5 + 37 * i) % 3000 for i in range(40)]
out = {{}}
try:
    e.stream(prompt, 6)
    out["first"] = "ok"
except RuntimeError as ex:
    out["first"] = str(ex)
n, st = e.stream(prompt, 6)
toks = []
e.stream(prompt, 6, on_token=lambda t: toks.append(t) or True)
out["tokens"] = toks
print(json.dumps(out))
e.close()
"""


def fault_run(cbin, **env):
    p = subprocess.run([sys.executable, "-c", FAULT_RUN.format(root=ROOT, cbin=cbin)], capture_output=True, text=True,
                       timeout=300, env={**os.environ, "CARTHAGE_EXPERT_GPU_MB": "0", **env})
    assert p.returncode == 0, p.stderr[-1500:]
    return json.loads(p.stdout.strip().splitlines()[-1])


NE1_ENV = {"CARTHAGE_NE1": "1", "CARTHAGE_EXPERT_GPU_MB": "0.2", "CARTHAGE_NE1_ADAPT": "0"}  # some experts resident


@pytest.mark.parametrize("site,ne1", [("hg1_init:1", False), ("hg1_before_wait:3", False), ("hg1_after_wait:3", False),
                                      ("hg1_before_wait:3", True), ("hg1_after_wait:3", True), ("hg1_cpu:3", False)])
def test_g420_g421_a_throw_in_the_hg1_block_leaves_a_working_engine(cbin_long, site, ne1):
    """N5 G420 / G421: a fault at each HG1 site fails that request only; the next requests run (no hang: the wait
    kernel is released; no stale NE1 rows: the pending flag is cleared) and give the tokens of an engine that never
    failed."""
    env = NE1_ENV if ne1 else {}
    ref = fault_run(cbin_long, **env)
    assert ref["first"] == "ok"
    got = fault_run(cbin_long, CARTHAGE_TEST_FAULT=site, **env)
    assert "test fault" in got["first"], got
    assert got["tokens"] == ref["tokens"]
