"""N5 G208 stage 1, tests first: the 7B engine end to end in KV8V (design I.2 / I.3 / I.5 / I.6 / I.7, R2 / R5-R8).
Every row runs in both reader families (CARTHAGE_BPTS_ATTN = kv8 = family B, dt1 = family A; amendment 6).
N, the claimed cap, is Q5's measurement; until then the design's expected 13,696 (G.3; override: G208_CAP).
Most rows drive the engine through a test-only stdin driver, `carthage-bpts kvtest MODEL MAX_LEN` (tests_first.md
lists it as an interface the design needs and does not name): one JSON command per line, one JSON reply per line -
  {"op": "prefill" | "prefill_verify" | "verify", "ids": [...]}   -> {"ok", "err"?, "len", "argmax": [...], "fnv"}
                                       ("dump": PATH also writes the logits rows there as raw float32, G274)
  {"op": "generate", "K": k, "n": n, "ids": [...]}                 -> {"ok", "tok": [...], "dig": [...] per position}
  {"op": "reset"} / {"op": "poison_stale"}                          -> {"ok", "len"}; poison_stale writes codes +-127 and
                                                                       scales 1e4 into every row past len (all layers)
  {"op": "state"}                                                   -> {"ok", "len", "state_fnv"}: FNV-1a of len and
                                                                       every cache byte (K / V / scale slabs of every
                                                                       layer and slot, the draft ring), no side effect
  {"op": "chain", "pos", "split", "n"} / {"op": "chains", "n", "reqs": [{"slot", "tok", "pos", "split"}]}
                                                                    -> {"ok", "err"?, "state_fnv_before", "state_fnv_after"}
  {"op": "kvdump", "layer", "slot", "pos": [...]}                   -> {"k", "v8", "vs", "k_pre", "v_pre"}: hex per row
                                                                       and head; any row < MAX_LEN, live or stale
  {"op": "family"}                                                  -> {"family", "knobs": {...}}
The fp16 rollback row needs no new code and runs today (q0a's frozen expected values). GPU, minutes per row: run
under tools/measuring_lock.py run --."""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from g208_pending import BIN, CBIN, Q0A, ROOT, require, require_kv_knob

N = int(os.environ.get("G208_CAP", "13696"))
FAMILIES = ["kv8", "dt1"]
TOKENS = ROOT / "models/wikitext2-test.qwen25.i32"
SERVED = {"CARTHAGE_DRAFT_TAU": "0.4", "CARTHAGE_LO_CACHE_MB": "0", "OMP_NUM_THREADS": "10", "OMP_WAIT_POLICY": "ACTIVE"}


def ids(n, off=0):
    t = np.fromfile(TOKENS, dtype=np.int32)
    assert len(t) >= off + n
    return t[off:off + n].tolist()


@pytest.fixture(scope="module")
def rope_n(tmp_path_factory):
    """A sidecar to N rows from tools/rope_extend.py (GPU: the model's rows reproduce only on CUDA)."""
    if N <= 10240:
        return str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin")
    out = tmp_path_factory.mktemp("rope") / f"rope{N}.bin"
    r = subprocess.run([sys.executable, str(ROOT / "tools/rope_extend.py"), str(CBIN), str(N), str(out)], capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return str(out)


def env_for(family: "str | None", rope: str, kv: "str | None" = "kv8v", **extra: str) -> "dict[str, str]":
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    e.update(SERVED)
    e.update({"CARTHAGE_GATE_DIGEST": "1", "CARTHAGE_ROPE_TABLE": rope})
    if kv:
        e["CARTHAGE_BPTS_KV"] = kv
    if family:
        e["CARTHAGE_BPTS_ATTN"] = family
    e.update(extra)
    return e


class Drive:
    """One `carthage-bpts kvtest` process."""

    def __init__(self, max_len, env):
        require("native/bpts_main.cpp", '"kvtest"')
        assert BIN.exists() and CBIN.exists(), "missing build/carthage-bpts or the 7B"  # fail, not skip
        self.max_len = max_len
        self.p = subprocess.Popen([str(BIN), "kvtest", str(CBIN), str(max_len)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=ROOT)
        assert self.p.stdout is not None and self.p.stdout.readline().strip() == "READY", self.p.stderr

    def __call__(self, **cmd):
        assert self.p.stdin is not None and self.p.stdout is not None
        self.p.stdin.write(json.dumps(cmd) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        assert line, self.p.stderr.read()[-3000:] if self.p.stderr else "kvtest died"
        return json.loads(line)

    def close(self):
        """Ends the process (idempotent); its stderr (the startup lines) is kept in self.err."""
        if not hasattr(self, "err"):
            _, self.err = self.p.communicate(timeout=120)  # closes stdin, drains stderr, waits
            # round 6 #3: a clean exit is part of the gate (an abort or double free at shutdown fails it)
            assert self.p.returncode == 0, f"kvtest exited {self.p.returncode}: {self.err[-3000:]}"
        return self.err


@pytest.fixture
def drive():
    made = []

    def make(max_len, env):
        d = Drive(max_len, env)
        made.append(d)
        return d
    yield make
    for d in made:
        d.close()


# --- I.6 fp16 rollback: the pre-change binary's digests, tokens and after-load VRAM (Q0a) ---------------------------

def q0a_session(kv):
    exp = json.loads((Q0A / "expected.json").read_text())["session_w10240_lo0"]
    rope = str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin")
    for k in (3, 0):
        out = ROOT / "build" / f"g208_rollback_k{k}.json"
        r = subprocess.run([sys.executable, str(Q0A / "q0a_session.py"), str(BIN), str(k), "10240", str(out)],
                           env=env_for(None, rope, kv=kv), capture_output=True, text=True, timeout=3600, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-3000:]
        got, want = json.loads(out.read_text()), exp[f"K{k}_base"]
        for g, w in zip(got["cases"], want["cases"], strict=True):
            assert (g["prompt_tokens"], g["tokens_sha256"], g["logits_fnv64"]) == \
                   (w["prompt_tokens"], w["tokens_sha256"], w["logits_fnv64"]), (k, g["prompt_tokens"])
        assert got["process_after_load_mib"] == want["process_after_load_mib"], (k, got["process_after_load_mib"])


def test_fp16_rollback_unset_equals_the_pre_change_binary():
    q0a_session(None)


def test_fp16_rollback_explicit_equals_the_pre_change_binary():
    require_kv_knob()
    q0a_session("fp16")


# --- I.2 / I.6 exactness: K3 == K0 position by position (tokens, logits digests, lengths) ---------------------------

def exact(d, prompt, n):
    """K3 == K0 on the Drive d (reset first): one engine per sequence, so two cap-sized engines never coexist on the
    4 GiB GPU (the caller passes the Drive it already holds)."""
    d(op="reset")
    k0 = d(op="generate", K=0, n=n, ids=prompt)
    d(op="reset")
    k3 = d(op="generate", K=3, n=n, ids=prompt)
    assert k0["ok"] and k3["ok"], (k0, k3)
    want = min(n, d.max_len - len(prompt))  # round 7 #2: two empty replies are equal but generate nothing
    assert len(k0["tok"]) == len(k0["dig"]) == want, (len(k0["tok"]), len(k0["dig"]), want)
    assert len(k3["tok"]) == len(k0["tok"]) and k3["tok"] == k0["tok"], (k3["tok"], k0["tok"])
    assert k3["dig"] == k0["dig"], [i for i, (a, b) in enumerate(zip(k3["dig"], k0["dig"], strict=True)) if a != b][:5]
    return k3


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("plen", [600, 4000, 9900, 12000, N - 200])
def test_k3_equals_k0_per_position(drive, rope_n, family, plen):
    exact(drive(N, env_for(family, rope_n)), ids(plen), 128)


@pytest.mark.parametrize("family", FAMILIES)
def test_k3_equals_k0_to_the_end_of_the_context(drive, rope_n, family):
    """The run to the end; positions 13,630-13,695 wrap the draft ring (E.2). The admission rule (I.5, :1058): a cache
    of N rows takes rows 0..N - 1. Prompt N - 300 fills rows 0..N - 301; each emitted token but the last is written
    back (its row N - 300 + j for emitted token j), and generate stops once len_ + 1 >= N (:1238 / :1825), so 299
    tokens are written (rows N - 300 .. N - 2, len N - 1) and 300 are emitted."""
    out = exact(drive(N, env_for(family, rope_n)), ids(N - 300), 400)
    assert len(out["tok"]) == 300, len(out["tok"])


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("plen", [60, 124])
def test_ring_wraps_keep_k3_equal_k0(drive, rope_n, family, plen):
    """E.2 wrap tests: chains at absolute positions 62-66 and 126-130 (the 64-row ring wraps)."""
    exact(drive(N, env_for(family, rope_n)), ids(plen, 5000), 16)


# --- I.5 admission and tails at the cap ------------------------------------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_admission_at_the_cap(drive, rope_n, family):
    d = drive(N, env_for(family, rope_n))  # one engine for the whole sequence (two at the cap do not fit)
    fresh = d(op="generate", K=3, n=1, ids=ids(N - 1))  # on the fresh process, before any refusal
    assert fresh["ok"] and len(fresh["tok"]) == 1
    d(op="reset")
    r = d(op="prefill", ids=ids(N - 1))
    assert r["ok"] and r["len"] == N - 1
    state_self_check(d)
    r = d(op="prefill", ids=ids(N - 1))  # state_self_check reset the engine: the same N - 1 rows again
    assert r["ok"] and r["len"] == N - 1
    r = d(op="verify", ids=[r["argmax"][-1]])  # the last legal row, N - 1
    assert r["ok"] and r["len"] == N
    d(op="reset")
    assert d(op="prefill", ids=ids(N))["len"] == N  # prompt N: accepted ...
    before = d(op="state")  # the full state (len and every cache byte) right around the refusal, before any reset
    r = d(op="verify", ids=[1])
    after = d(op="state")
    assert not r["ok"] and "bad verify" in r["err"] and r["len"] == N  # ... the next verify refused ...
    assert before["ok"] and after["ok"] and before["len"] == after["len"] == N, (before, after)
    assert before["state_fnv"] == after["state_fnv"], (before, after)  # ... nothing written (no row N, no other byte)
    d(op="reset")
    pre = d(op="state")  # the cache as the last run left it (len 0 after the reset, every byte kept)
    r = d(op="prefill", ids=ids(N + 1, 31337))  # round 6 #4: tokens unlike any cached row, so a write would show
    post = d(op="state")
    assert not r["ok"] and "bad prefill" in r["err"] and r["len"] == 0  # refused before any embed / forward
    assert pre["ok"] and post["ok"] and pre["len"] == post["len"] == 0, (pre, post)
    assert pre["state_fnv"] == post["state_fnv"], (pre, post)  # no row written before the refusal
    d(op="reset")
    again = d(op="generate", K=3, n=1, ids=ids(N - 1))
    assert again["tok"] == fresh["tok"] and again["dig"] == fresh["dig"]  # the refusals left the state intact


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("plen", [N, N - 112, N - 127, N - 111])
def test_prefill_tails_at_the_cap(drive, rope_n, family, plen):
    """At 13,696: 53 x 256 + 128 (last chunk 128 rows, PA2), 13,584 (16 rows, the family's row kernel), 13,569 (1 row,
    one-row), 13,585 (17 rows, PA2). The fast prefill's logits argmax equals the 16-row verify pipeline's (prefillcheck);
    below the cap, K3 to the end equals K0."""
    d = drive(N, env_for(family, rope_n))
    a = d(op="prefill", ids=ids(plen))
    d(op="reset")
    b = d(op="prefill_verify", ids=ids(plen))
    assert a["ok"] and b["ok"] and a["argmax"][-1] == b["argmax"][-1], (a, b)
    if plen < N:
        exact(d, ids(plen), N - plen)  # the same engine: never a second cap-sized one alongside it


# --- I.5 T-STALE ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("family", FAMILIES)
def test_stale_rows_past_len_change_nothing(drive, rope_n, family):
    """Rows past len_ filled with codes +-127 and scales 1e4 (poison_stale): tokens and per-position digests equal."""
    d = drive(N, env_for(family, rope_n))
    p = ids(3000, 777)
    clean = d(op="generate", K=3, n=96, ids=p)
    d(op="reset")
    d(op="prefill", ids=p[:1])
    assert d(op="poison_stale")["ok"]
    assert_poisoned(d, STALE_PROBE, live=[0])  # the poison is in the cache (kvdump), not only reported
    d(op="reset")
    dirty = d(op="generate", K=3, n=96, ids=p)
    for run in (clean, dirty):  # round 5 #4: two failed (empty) replies would compare equal
        assert run["ok"] and len(run["tok"]) == 96 and len(run["dig"]) == 96, run
    assert dirty["tok"] == clean["tok"] and dirty["dig"] == clean["dig"]
    assert_poisoned(d, [N - 1])  # past the dirty run's rows the poison is still there: the readers skipped it


STALE_PROBE = [1, 2, 1500, 3000, N - 1]  # rows past len 1, before the dirty run writes over most of them


def assert_poisoned(d, rows, live=()):
    """poison_stale's contract (T-STALE): codes +-127 and scales 1e4 in every stale row, every layer probed and head;
    a live row is not poisoned. kvdump reads the cache bytes, so a poison_stale that writes nothing fails here."""
    s16 = np.float16(1e4).tobytes()
    for li in (0, 27):
        r = d(op="kvdump", layer=li, slot=0, pos=[*rows, *live])
        for i, p in enumerate([*rows, *live]):
            for h in range(4):
                codes = np.frombuffer(bytes.fromhex(r["v8"][i][h]), np.int8)
                sc = bytes.fromhex(r["vs"][i][h])
                poisoned = np.all(np.abs(codes.astype(int)) == 127) and sc == s16 * (len(sc) // 2)
                assert poisoned == (i < len(rows)), (li, p, h, "poisoned" if poisoned else "clean")


def state_self_check(d):
    """state's contract before it is trusted (round 4 #5): its digest covers the cache bytes, not only len.
    1. A same-length mutation (poison_stale on the stale rows at len N - 1) changes state_fnv, len unchanged.
    2. Two different prompts of the same length N (every row live) give different digests.
    Leaves the engine reset."""
    a = d(op="state")
    assert d(op="poison_stale")["ok"]
    b = d(op="state")
    assert a["ok"] and b["ok"] and a["len"] == b["len"] == N - 1, (a, b)
    assert a["state_fnv"] != b["state_fnv"], "state_fnv ignores the cache bytes (a stale-row change kept it)"
    fnv = []
    for off in (0, 4242):
        d(op="reset")
        assert d(op="prefill", ids=ids(N, off))["len"] == N
        st = d(op="state")
        assert st["ok"] and st["len"] == N, st
        fnv.append(st["state_fnv"])
    assert fnv[0] != fnv[1], "state_fnv equal for two different full caches"
    d(op="reset")


# --- I.5 T-PF and R2: the cache holds exactly launch_rope_kv8 of the run's own pre-RoPE rows ---------------------------

def rope_rows(path, positions, D=128):
    b = open(path, "rb").read()
    rows = int.from_bytes(b[8:16], "little")
    c = np.frombuffer(b[32:32 + rows * D * 2], np.float16).reshape(rows, D)
    s = np.frombuffer(b[32 + rows * D * 2:32 + 2 * rows * D * 2], np.float16).reshape(rows, D)
    return c[positions], s[positions]


def kv8v_of(k_pre, v_pre, cos, sin, D=128):
    """launch_rope_kv8 (k8 false) on the host: fp16 rounding after each product and the sum, KV1 store; V quantised
    per 32 stored elements (quant_vals_warp)."""
    f = np.float32
    rot = np.concatenate([-k_pre[D // 2:], k_pre[:D // 2]])
    a = (k_pre.astype(f) * cos.astype(f)).astype(np.float16)
    b = (rot.astype(f) * sin.astype(f)).astype(np.float16)
    k = (a.astype(f) + b.astype(f)).astype(np.float16)
    col = np.array([(d % 32) * (D // 32) + d // 32 for d in range(D)])
    ks = np.empty(D, np.float16)
    ks[col] = k
    vst = np.empty(D, np.float32)
    vst[col] = v_pre.astype(f)
    codes, scales = np.empty(D, np.int8), np.empty(D // 32, np.float16)
    for g in range(D // 32):
        x = vst[32 * g:32 * g + 32]
        sh = np.float16(np.abs(x).max() / f(127))
        s = f(sh)
        scales[g] = sh
        codes[32 * g:32 * g + 32] = np.clip(np.rint(x / s), -127, 127) if s > 0 else 0
    return ks, codes, scales


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("case", ["one_token", "tail1", "tail2", "tail16", "tail17", "cross10240", "cap"])
def test_prefill_cache_is_rope_kv8_of_its_own_rows(drive, rope_n, family, case):
    plen = {"one_token": 1, "tail1": 257, "tail2": 258, "tail16": 272, "tail17": 273, "cross10240": 10300, "cap": N}[case]
    probe = sorted({0, plen - 1, *(p for p in (255, 256, 10239, 10240, 10241, N - 1) if p < plen)})
    d = drive(N, env_for(family, rope_n))
    assert d(op="prefill", ids=ids(plen))["ok"]
    cos, sin = rope_rows(rope_n, probe)
    for li in (0, 27):
        r = d(op="kvdump", layer=li, slot=0, pos=probe)
        # the captured pre-RoPE rows are real activations, not a constant a stub could return (zeros would convert to
        # zeros and pass): every head row has a nonzero norm and the probe positions' rows differ
        pre = [bytes.fromhex(r["k_pre"][i][h]) for i in range(len(probe)) for h in range(4)]
        assert all(np.any(np.frombuffer(b, np.float16) != 0) for b in pre), (li, "a zero k_pre row")
        assert len(set(pre)) == len(pre), (li, "repeated k_pre rows")
        for i, p in enumerate(probe):
            for h in range(4):
                kp = np.frombuffer(bytes.fromhex(r["k_pre"][i][h]), np.float16)
                vp = np.frombuffer(bytes.fromhex(r["v_pre"][i][h]), np.float16)
                k, c, s = kv8v_of(kp, vp, cos[i], sin[i])
                assert bytes.fromhex(r["k"][i][h]) == k.tobytes(), (li, p, h, "K")
                assert bytes.fromhex(r["v8"][i][h]) == c.tobytes(), (li, p, h, "V codes")
                assert bytes.fromhex(r["vs"][i][h]) == s.tobytes(), (li, p, h, "V scales")


# --- R2: sidecar refusals (existing errors, kept in both modes) --------------------------------------------------------

@pytest.mark.parametrize("kv", [None, "kv8v"])
@pytest.mark.parametrize("kind", ["short", "truncated", "first_row"])
def test_rope_sidecar_refusals(tmp_path, kv, kind):
    if kv:
        require_kv_knob()
    src = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.rope10240.bin"
    b = bytearray(src.read_bytes())
    max_len = 10240
    if kind == "short":
        max_len = 10241  # fewer rows than max_len
    elif kind == "truncated":
        b = b[:len(b) - 4096]
    else:
        b[32] ^= 1  # the first cos element differs from the model's table
    p = tmp_path / "rope.bin"
    p.write_bytes(bytes(b))
    want = {"short": "not an extension of this model's table to max_len", "truncated": "truncated",
            "first_row": "first rows differ"}[kind]
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); from runtime import native_bpts\n"
            f"native_bpts.NativeBpts({str(CBIN)!r}, max_len={max_len}, lo_cache_mb=0)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                       env=env_for(None, str(p), kv=kv))
    assert r.returncode > 0 and want in r.stderr, r.stderr[-1500:]  # an error exit, not a signal (a crash)


# --- E.2 the ring admission check (both modes) and round 3 #5 ---------------------------------------------------------

@pytest.mark.parametrize("kv", ["fp16", "kv8v"])
def test_ring_live_span_is_checked_before_any_state_change(drive, rope_n, kv):
    d = drive(2048, env_for("kv8" if kv == "kv8v" else None, rope_n, kv=kv))
    d(op="prefill", ids=ids(200))
    ok = d(op="chain", pos=199, split=136, n=1)  # live span 199 + 1 - 136 = 64
    assert ok["ok"], ok
    assert ok["state_fnv_before"] != ok["state_fnv_after"], ok  # an accepted chain writes the ring: a constant digest fails
    for split, pos in ((135, 199), (-1, 10), (11, 10)):  # 135: live span 65
        pre = d(op="state")  # round 7 #1: independent digests around each refusal, not the op's own report
        r = d(op="chain", pos=pos, split=split, n=1)
        post = d(op="state")
        assert not r["ok"] and pre["state_fnv"] == post["state_fnv"], (r, pre, post)
        if split == 135:
            assert "draft ring: live span 65 exceeds 64" in r["err"]


def test_start_chains_validates_every_request_first(drive, rope_n):
    """Round 3 #5: a valid first request and a span-65 second one: refused, zero state change in every slot."""
    d = drive(1024, env_for("kv8", rope_n, CARTHAGE_BATCH_DRAFT="1"))
    good = d(op="chains", n=1, reqs=[{"slot": 0, "tok": 1, "pos": 100, "split": 90}])
    assert good["ok"] and good["state_fnv_before"] != good["state_fnv_after"], good  # the digest sees an accepted write
    pre = d(op="state")
    r = d(op="chains", n=1, reqs=[{"slot": 0, "tok": 1, "pos": 100, "split": 90},
                                  {"slot": 1, "tok": 1, "pos": 199, "split": 135}])
    post = d(op="state")
    assert not r["ok"] and "live span 65" in r["err"]
    assert pre["state_fnv"] == post["state_fnv"], (pre, post)  # round 7 #1: independent of the op's own report


# --- Q2 probe, I.3 acceptance, the dense-only knobs, lifecycle and the multi-slot suite ------------------------------

def test_kvprobe_reports_the_family_rule():
    require("native/bpts_main.cpp", '"kvprobe"')
    r = subprocess.run([str(BIN), "kvprobe", str(CBIN)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    p = json.loads(r.stdout)
    KVH = 4
    assert p["PS"] == max(1, p["sms"] // (2 * KVH)) and p["PL"] == min(32, max(1, max(1, p["bps"]) * p["sms"] // KVH))
    assert p["MINPOS"] == 1024 and "B" in p["families"] and ("A" in p["families"]) == (p["bps"] > 0)


def stream_stats(env, prompt, n, K):
    code = (f"import json, sys; sys.path.insert(0, {str(ROOT)!r}); from runtime import native_bpts\n"
            f"e = native_bpts.NativeBpts({str(CBIN)!r}, max_len=8192, lo_cache_mb=0)\n"
            f"toks = []\nn, st = e.stream({prompt!r}, {n}, K={K}, on_token=lambda t: toks.append(t) or True)\n"
            "print(json.dumps({'tok': toks, 'st': st}))\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("family", FAMILIES)
def test_draft_acceptance_is_not_lost(rope_n, family):
    """I.3: K3 acceptance (accepted / drafted) at 4,000 tokens in KV8V >= the fp16 engine's - 5 points (a permuted
    draft attention would collapse it); the draft-proposal agreement at 600 tokens is reported (stderr), not gated."""
    require_kv_knob()
    p = ids(4000, 20000)
    a = stream_stats(env_for(None, rope_n, kv=None), p, 256, 3)["st"]
    b = stream_stats(env_for(family, rope_n), p, 256, 3)["st"]
    ra, rb = a["accepted"] / a["drafted"], b["accepted"] / b["drafted"]
    print(f"acceptance fp16 {ra:.3f} kv8v/{family} {rb:.3f}", file=sys.stderr)
    assert rb >= ra - 0.05, (ra, rb)


DENSE_ONLY = {"CARTHAGE_KV8V": "auto", "CARTHAGE_KV8": "1", "CARTHAGE_DT1": "1", "CARTHAGE_DT1F": "1", "CARTHAGE_PA2": "0",
              "CARTHAGE_KV1": "0", "CARTHAGE_O19": "1", "CARTHAGE_X5_VATT": "1"}


@pytest.mark.parametrize("kv", [None, "kv8v"])
def test_dense_only_knobs_change_no_7b_logits(rope_n, kv):
    """F.3 last row: the dense engine's knobs are not read by the 7B: setting them changes no logits digest."""
    if kv:
        require_kv_knob()
    p = " ".join(map(str, ids(600)))
    out = []
    for extra in ({}, DENSE_ONLY):
        r = subprocess.run([str(BIN), "session", str(CBIN), "3", "1024"], input=f"G 32 {p}\n", capture_output=True,
                           text=True, timeout=900, env=env_for("kv8" if kv else None, rope_n, kv=kv, **extra), cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
        out.append(json.loads(r.stdout.splitlines()[-1]))
    assert out[0]["tok"] == out[1]["tok"] and out[0]["logits_fnv64"] == out[1]["logits_fnv64"]


MULTI = ["tests/test_bpts_batch.py", "tests/test_bpts_batch_piece.py", "tests/test_bpts_batch_stream.py",
         "tests/test_bpts_reuse.py", "tests/test_bpts_reuse_cr1.py", "tests/test_bpts_draft_graph.py"]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("graph", ["0", "1"])
def test_multi_slot_suite_under_kv8v(family, graph):
    """I.7 / R6: the multi-slot, reuse and draft-graph suites, unchanged thresholds (solo == batched), in KV8V."""
    require_kv_knob()
    env = dict(os.environ, CARTHAGE_BPTS_KV="kv8v", CARTHAGE_BPTS_ATTN=family, CARTHAGE_DRAFT_GRAPH=graph)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", *MULTI], capture_output=True, text=True, timeout=7200,
                       env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:]


def test_the_family_line_names_the_resolved_family(drive, rope_n):
    """Round 4 #5: every release gate runs through auto and asserts the resolved family in the startup log."""
    require("native/engine_bpts.cu", "CARTHAGE_BPTS_ATTN")  # the feature (F.1's family selector); then plain asserts
    d = drive(1024, env_for("auto", rope_n))
    f = d(op="family")
    assert "family" in f, f"kvtest has no family op: {f}"
    assert f["family"] in ("A", "B") and f["knobs"]["kv"] == "kv8v"
    err = d.close()  # the op must agree with the engine's own F.2 startup line (an op that only reports is not trusted)
    assert f"BPTS KV8V: family {f['family']}," in err, err[-2000:]


def test_auto_runs_exact_and_equals_its_resolved_family(drive, rope_n):
    """Round 4 #3: a release runs through auto, so auto is exercised on a workload, not only on the family op: K3 ==
    K0 per position under auto at 4,000 + 128 and at the cap's last rows, and the tokens and per-position digests equal
    the forced run of the family auto resolved to (A = dt1, B = kv8); the family op agrees with the startup line."""
    require("native/engine_bpts.cu", "CARTHAGE_BPTS_ATTN")
    runs = {}
    for env_family in ("auto", None):
        if env_family is None:  # the resolved family, forced (after the auto engine is closed: one engine at a time)
            env_family = {"A": "dt1", "B": "kv8"}[runs["auto"]["family"]]
        d = drive(N, env_for(env_family, rope_n))
        fam = d(op="family")["family"]
        mid = exact(d, ids(4000), 128)
        end = exact(d, ids(N - 64, 99), 64)  # the last 64 positions under auto (and the forced family)
        err = d.close()
        assert f"BPTS KV8V: family {fam}," in err, err[-2000:]
        runs[env_family] = {"family": fam, "mid": mid, "end": end}
    forced = runs[{"A": "dt1", "B": "kv8"}[runs["auto"]["family"]]]
    assert forced["family"] == runs["auto"]["family"]
    for part in ("mid", "end"):
        assert runs["auto"][part]["tok"] == forced[part]["tok"] and runs["auto"][part]["dig"] == forced[part]["dig"], part


def test_q0a_artifacts_are_intact():
    """Every later gate compares against these: the frozen records still hash to SHA256SUMS. README.md is prose and
    was extended after the sums were written (its Codex section): not an input of any gate, so not checked here
    (FIXES G246)."""
    for line in (Q0A / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*")
        if name == "README.md":
            continue
        assert hashlib.sha256((Q0A / name).read_bytes()).hexdigest() == digest, name


# --- R2: the sidecar through the cap (tools/rope_extend.py; runs today) -------------------------------------------------

def test_rope_sidecar_through_the_cap(rope_n):
    """Rows 0..10,239 equal the frozen 10,240-row sidecar (sha256 in Q0a's expected.json) byte for byte, and the rows at
    10,239 / 10,240 / 10,241 / N - 1 are the model's fp32 formula: within 1e-3 of float64 cos / sin. The design's
    "fp16-exact vs float64" (I.5) is not the property: the model's own stored rows already differ from float64 in their
    last bit (row 4,095: 10 of 256 values, measured 2026-11-11), because the reference model computes RoPE in fp32."""
    base = ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.rope10240.bin"
    want = json.loads((Q0A / "expected.json").read_text())["inputs"]["models/cbin/qwen2.5-7b-bpts-gptq-had.rope10240.bin"]
    assert hashlib.sha256(base.read_bytes()).hexdigest() == want
    pos = [p for p in (4095, 10239, 10240, 10241, N - 1) if p < N]
    c, s = rope_rows(rope_n, pos)
    c0, s0 = rope_rows(str(base), [p for p in pos if p < 10240])
    assert c[:len(c0)].tobytes() == c0.tobytes() and s[:len(s0)].tobytes() == s0.tobytes()
    inv = 1.0 / (1e6 ** (np.arange(0, 128, 2) / 128.0))
    for i, p in enumerate(pos):
        a = np.concatenate([p * inv] * 2)
        assert np.abs(c[i].astype(np.float64) - np.cos(a)).max() < 1e-3, p
        assert np.abs(s[i].astype(np.float64) - np.sin(a)).max() < 1e-3, p


def test_an_out_of_range_token_id_is_refused_before_any_write(drive, rope_n):
    """Engine review round 2 (C3): a JSON id above int32 (2**32 + 1) would narrow to token 1; the driver refuses it
    and the cache is unchanged."""
    d = drive(2048, env_for("kv8", rope_n))
    assert d(op="prefill", ids=ids(64))["ok"]
    before = d(op="state")
    r = d(op="prefill", ids=[1, 2**32 + 1])
    after = d(op="state")
    assert not r["ok"] and "out of range" in r["err"], r
    assert before["state_fnv"] == after["state_fnv"] and before["len"] == after["len"], (before, after)


def test_chain_requests_out_of_int_range_are_refused_before_any_write(drive, rope_n):
    """Engine review round 3 (B1, C2): pos = split = INT_MAX (pos + n overflowed int) and a token above int32 are
    refused, with no state change."""
    d = drive(1024, env_for("kv8", rope_n, CARTHAGE_BATCH_DRAFT="1"))
    d(op="prefill", ids=ids(200))
    big = 2**31 - 1
    for req in ({"slot": 0, "tok": 1, "pos": big, "split": big}, {"slot": 0, "tok": 2**32 + 1, "pos": 199, "split": 190}):
        pre = d(op="state")
        r = d(op="chains", n=1, reqs=[req])
        post = d(op="state")
        assert not r["ok"] and pre["state_fnv"] == post["state_fnv"], (req, r, pre, post)
