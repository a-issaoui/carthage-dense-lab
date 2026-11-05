"""EC1 v0 acceptance (results/step5/PREREG_EC1.md): the fast dense engine through its C ABI (build/libcarthage_dense.so).
GPU tests: run only when the GPU is free (one GPU job at a time; prefix with tools/measuring_lock.py check)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402

# the historical served artifact, else the standalone tree's artifact with the same W4 g64 + W8 v/down layout
CBIN = next((p for p in (os.path.join(ROOT, "models", "cbin", n) for n in
             ("qwen2.5-1.5b-served.cbin", "qwen2.5-1.5b-w4g64-v8-vdown-head8.cbin")) if os.path.exists(p)),
            os.path.join(ROOT, "models", "cbin", "qwen2.5-1.5b-served.cbin"))
# the certified engine binary (worktrees: CARTHAGE_NATIVE=<main tree>/build/carthage-native.c25-cert)
NATIVE = os.environ.get("CARTHAGE_NATIVE", os.path.join(ROOT, "build", "carthage-native"))
MAX_LEN = 1024
pytestmark = pytest.mark.skipif(not (native_dense.available() and os.path.exists(CBIN) and os.path.exists(NATIVE)),
                                reason="needs build/libcarthage_dense.so, build/carthage-native and the 1.5B cbin")


def prompts():
    """The oracle prompt + 8 fixed ChatML prompts (tests/data/ec1_prompts.json, token ids)."""
    oracle = os.path.splitext(CBIN)[0] + ".json"  # absent for the standalone artifact: the fixed prompts remain
    ps = []
    if os.path.exists(oracle):
        with open(oracle) as f:
            ps = [c["prompt"] for c in json.load(f)["cases"]]
    with open(os.path.join(ROOT, "tests", "data", "ec1_prompts.json")) as f:
        ps += json.load(f)["prompts"]
    return ps


def session_tokens(ps, n):
    """Certified reference: `carthage-native session` G (greedy), one process for all prompts."""
    p = subprocess.Popen([NATIVE, "session", CBIN, "1", str(MAX_LEN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True)
    stdin, stdout = p.stdin, p.stdout
    assert stdin is not None and stdout is not None
    assert stdout.readline().strip() == "READY"
    out = []
    for ids in ps:
        stdin.write(f"G {n} " + " ".join(map(str, ids)) + "\n")
        stdin.flush()
        while "tok" not in (r := json.loads(stdout.readline())):  # the gate sets CARTHAGE_GATE_DIGEST=1: each request
            pass                                                      # then also prints a {"logits_fnv64"} line (#54)
        out.append(r["tok"])
    stdin.close()
    p.wait(60)
    return out


@pytest.fixture(scope="module")
def ref64():
    """The certified session's tokens, computed BEFORE the in-process engine exists: the session process and the module
    engine (1.25 GB each) never coexist - in the 2026-10-18 fast check a third GPU process pushed the pair over the
    3600 MiB VRAM watchdog, which killed this suite (FOUND_ISSUES #48)."""
    return session_tokens(prompts(), 64)


@pytest.fixture(scope="module")
def eng(ref64):
    e = native_dense.NativeDense(CBIN, max_len=MAX_LEN)
    yield e
    e.close()


def gen(e, ids, n, **kw):
    toks = []
    k, st = e.stream(ids, n, on_token=lambda t: toks.append(t) or True, **kw)
    assert k == len(toks)
    return toks, st


def test_greedy_equals_certified_session(eng, ref64):
    """Acceptance 1: tokens identical to the certified session, every prompt, 64 tokens, 3 repeated calls."""
    ps, ref = prompts(), ref64
    for _ in range(3):
        for ids, r in zip(ps, ref, strict=True):
            got, st = gen(eng, ids, 64)
            assert got == r, f"first difference at {next((i for i, (a, b) in enumerate(zip(got, r, strict=False)) if a != b), min(len(got), len(r)))}"
            assert st["finish"] == "length"


def test_boundaries(eng, ref64):
    """Acceptance 1 (Amendment 1 #13): max_new 0 / 1 / 2, first-token stop, exact context capacity."""
    ids = prompts()[0]
    ref = ref64[0][:3]  # greedy is prefix-consistent: the 64-token session's first 3
    assert gen(eng, ids, 0)[0] == []
    assert gen(eng, ids, 1)[0] == ref[:1]
    assert gen(eng, ids, 2)[0] == ref[:2]
    toks, st = gen(eng, ids, 8, stop_ids=[ref[0]])
    assert toks == [] and st["finish"] == "stop"
    toks, st = gen(eng, ids, 8, stop_ids=[ref[2]])
    assert toks == ref[:2] and st["finish"] == "stop"
    full = MAX_LEN - len(ids)
    toks, _ = gen(eng, ids, full)
    assert len(toks) == full
    with pytest.raises(RuntimeError):
        gen(eng, ids, full + 1)


def test_callback_stop_and_reset(eng, ref64):
    """Acceptance 3 / Amendment 1 #5: on_token False stops at once; the next request is unaffected."""
    ids = prompts()[1]
    ref = ref64[1][:16]
    seen = []
    k, st = eng.stream(ids, 16, on_token=lambda t: seen.append(t) or len(seen) < 3)
    assert k == 3 and seen == ref[:3] and st["finish"] == "callback"
    assert gen(eng, ids, 16)[0] == ref


def test_callback_exception_propagates_and_engine_survives(eng):
    ids = prompts()[0]

    def boom(t):
        raise ValueError("client went away")
    with pytest.raises(ValueError):
        eng.stream(ids, 8, on_token=boom)
    assert len(gen(eng, ids, 4)[0]) == 4


@pytest.mark.parametrize("kw", [dict(temperature=float("nan")), dict(temperature=1.0, top_p=0.0),
                                dict(temperature=1.0, top_p=1.5), dict(temperature=1.0, top_p=float("inf"))])
def test_bad_sampling_args_rejected(eng, kw):
    with pytest.raises(RuntimeError):
        gen(eng, prompts()[0], 4, **kw)


def test_bad_prompt_rejected(eng):
    with pytest.raises(RuntimeError):
        gen(eng, [eng.vocab + 5], 4)
    with pytest.raises((RuntimeError, ValueError, TypeError)):
        gen(eng, [], 4)


def test_sampled_path_near_greedy(eng):
    """Amendment 1 #8: the step() + CPU sampler loop at temperature 1e-4 must reproduce greedy (it feeds the sampled
    token back and reads the right logits row); a divergence is allowed only at a near tie, reported."""
    for ids in prompts()[:4]:
        g, _ = gen(eng, ids, 32)
        s, _ = gen(eng, ids, 32, temperature=1e-4, top_p=1.0, seed=1)
        assert s == g, f"sampled path diverged from greedy at {next((i for i, (a, b) in enumerate(zip(s, g, strict=False)) if a != b), min(len(s), len(g)))}"


def test_sampling_seeded(eng):
    ids = prompts()[2]
    a, _ = gen(eng, ids, 32, temperature=0.8, top_p=0.95, seed=7)
    b, _ = gen(eng, ids, 32, temperature=0.8, top_p=0.95, seed=7)
    c, _ = gen(eng, ids, 32, temperature=0.8, top_p=0.95, seed=8)
    assert a == b and a != c


def _session_first(env_extra, n=32):
    p = subprocess.run([NATIVE, "session", CBIN, "1", str(MAX_LEN)], input=f"G {n} " + " ".join(map(str, prompts()[0])) + "\n",
                       capture_output=True, text=True, env=dict(os.environ, **env_extra), timeout=300)
    return p.returncode, p.stdout, p.stderr


def test_cs2_carveout_preference_changes_no_token_and_refuses_a_bad_value():
    """CS2 (kernels/carthage_carveout.cuh) on this 1.5B shape, which the release gate's 0.6B models do not cover: the
    same greedy tokens with the preference (default) and the driver default; an unknown value is refused."""
    on, off = _session_first({}), _session_first({"CARTHAGE_CACHECFG": "0"})
    assert on[0] == off[0] == 0
    tok = [json.loads(line)["tok"] for line in (on[1], off[1]) for line in line.splitlines()[1:2]]
    assert len(tok) == 2 and tok[0] == tok[1] and len(tok[0]) == 32
    bad = _session_first({"CARTHAGE_CACHECFG": "2"})
    assert bad[0] != 0 and "CARTHAGE_CACHECFG must be 0 or 1" in bad[1] + bad[2]


def test_dt1f_heads_per_block_changes_no_token_and_refuses_what_cannot_act():
    """N5 D18: CARTHAGE_DT1F_GB (the short class's query heads per block, for the in-graph sweep) on this 1.5B shape
    (GQ = 6): every compiled GB dividing 6 gives the default's greedy tokens (A14: bit-identical splits); a GB that is
    not compiled or does not divide 6, a non-number, or a model state without the FP16 short class is refused at load."""
    runs = [_session_first(e) for e in ({}, {"CARTHAGE_DT1F_GB": "1"}, {"CARTHAGE_DT1F_GB": "2"}, {"CARTHAGE_DT1F_GB": "6"})]
    assert [r[0] for r in runs] == [0, 0, 0, 0], [r[2][-300:] for r in runs]
    tok = [json.loads(r[1].splitlines()[1])["tok"] for r in runs]
    assert len(tok[0]) == 32 and all(t == tok[0] for t in tok)
    for bad in ("3", "4", "x", "1x"):
        r = _session_first({"CARTHAGE_DT1F_GB": bad})
        assert r[0] != 0 and "CARTHAGE_DT1F_GB must be a compiled GB" in r[1] + r[2], bad
    r = _session_first({"CARTHAGE_DT1F_GB": "1", "CARTHAGE_DT1F": "0"})
    assert r[0] != 0 and "CARTHAGE_DT1F_GB needs the DT1F FP16 short class" in r[1] + r[2]
