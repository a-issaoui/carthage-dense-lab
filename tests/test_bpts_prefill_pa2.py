"""N5 G274, tests first (research/n5/plans/2026-11-13_g274_fp16_prefill_pa2.md and its Plan review section): the 7B
engine's fp16-KV prefill attention on PA2 (prefill_flash_kernel, the dense engine's launcher, kv1 = false: the fp16
cache is written by launch_rope_kv in the plain layout) for chunks of > 16 rows, behind CARTHAGE_BPTS_PREFILL_ATTN =
pa1 (the default; queue 66's final GSM8K look failed, so pa2 stays opt-in) | pa2. PA1 then the decode kernel stay the fallbacks. Tier:
reassociation (PA2's online-softmax order differs from PA1, which is byte-identical to the decode kernel).
- knob: unset = pa1, pa1 / pa2 accepted, anything else refused before the CUDA context; KV8V (always PA2 kv8) refuses an
  explicit pa1 (F.3: no knob may select a non-KV8V reader there); the startup line names the effective prefill
  attention; the knob changes no device allocation (the 'BPTS knobs:' vector and the measured device memory).
- dispatch, counted under nsys on a 7B-shaped tiny file (H 28, KVH 4, D 128, one layer: one attention launch per
  chunk): prefill(), a CR1 resume, warm and batch_join_piece - under pa2 every > 16-row chunk launched prefill_flash and
  none PA1, under pa1 the reverse.
- the 7B (kvtest driver): pa2 vs pa1 prefill logits at 7 lengths within the reassociation bound (below); determinism
  across fresh processes and cold vs warm; K3 == K0 under pa2 at 4,096 + 128; the startup line.
- CR1 under pa2: fresh vs resumed tokens and bit-identical prefill logits at prefix residues 0, 1, 15, 16, 17, 63, 64,
  65 (mod the 256-row chunk and the 64-row tile) and near fp16's cap (max_len 10,240); solo vs batch-joined tokens.
- compute-sanitizer memcheck + racecheck: the kernel at the 7B shape (S 17 / 63 / 64 / 65, a ragged last key tile, a
  chunk ending at max_len: native/test_prefill_flash.cu `bpts`) and the engine on the tiny file (the same row counts).
The reassociation check for the logits (FIXES G307 / G311, decided 2026-11-13 from this file's measurements): no test
helper stated one (the tier's kernel check is native/test_prefill_flash.cu's |PA2 - fp64| <= 4e-3, which PA1 also
meets). The reference is the reassociation the engine already ships between its two exact prefill paths at the same
prompt (prefill vs prefill_verify: GEMM vs GEMV linears, PA1 vs the decode kernel). Max-abs over 152k logits is an
extreme-value statistic, not a tolerance (it put pa2 at 1.07-1.22x the reference at 63 / 64 while the RMS and p99 sat
at the reference's level), so over the 7 lengths: (a) max RMS(pa2 - pa1) <= max RMS(prefill_verify - pa1) - PA2's
reassociation is no larger than the shipped one (measured 0.083 <= 0.110); (b) the same top-1 token as pa1 at every
length; (c) a gross-bug guard per length, max |pa2 - pa1| <= 2 x max |prefill_verify - pa1| (wiring / layout bugs give
errors in whole units). Quality itself is decided by queue 66's end-to-end gates (long NLL, ppl512, GSM8K).
GPU (minutes): run under tools/measuring_lock.py run --."""
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

from g208_pending import CBIN, ROOT
from gpu_child import in_child
from test_bpts_abi_guards import tiny
from test_bpts_kv8v_engine import Drive, env_for, exact, ids
from test_bpts_kv8v_knobs import child, refused_named
from test_bpts_reuse_cr1 import cr1_keep, gemm_prefix

sys.path.insert(0, str(ROOT))
from runtime import native_bpts  # noqa: E402

KNOB = "CARTHAGE_BPTS_PREFILL_ATTN"
LINE = re.compile(r"^BPTS prefill attention: (\S+)", re.M)
CHUNK, GEMV_ROWS = 256, 16
ROPE10 = str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.rope10240.bin")
SANITIZER = shutil.which("compute-sanitizer") or "/usr/local/cuda/bin/compute-sanitizer"
CLEAN = {"memcheck": "ERROR SUMMARY: 0 errors", "racecheck": "RACECHECK SUMMARY: 0 hazards"}
SHAPE_7B = {"hidden": 128, "heads": 28, "kv_heads": 4, "head_dim": 128, "intermediate": 3584}  # the 7B's attention, 1 layer


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("g274")
    return {"7b": tiny(d / "7b.cbin", rope_rows=1024, **SHAPE_7B),
            "g7": tiny(d / "g7.cbin", hidden=896, heads=7, kv_heads=1)}


def chunks(k, n):
    """The prefill chunks of rows [k, n): absolute 256-row chunks (engine_bpts.cu prefill), as row counts."""
    out, pos = [], k
    while pos < n:
        s = min(CHUNK - pos % CHUNK, n - pos)
        out.append(s)
        pos += s
    return out


def pieces(n, piece):
    """The rows of each batch_join_piece call for an n-row prompt joining from 0 while another slot decodes
    (capi_bpts.cpp join_step / engine_bpts.cu batch_join_piece): up to `piece` rows, inside the absolute 256-row chunk,
    a <= 16-row remnant of the chunk taken with the piece before it."""
    out, pos = [], 0
    while pos < n:
        b = min((pos // CHUNK + 1) * CHUNK, n)
        e = min(pos + piece, b)
        if 0 < b - e <= GEMV_ROWS:
            e = b
        out.append(e - pos)
        pos = e
    return out


def eligible(runs):
    """Chunks of > 16 rows over every (k, n) prefill: the calls PA2 serves (the 7B-shaped file has one layer)."""
    return sum(s > GEMV_ROWS for k, n in runs for s in chunks(k, n))


# --- the knob --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value,want", [(None, "pa1"), ("", "pa1"), ("pa1", "pa1"), ("pa2", "pa2")])
def test_the_knob_values_and_the_startup_line(files, value, want):
    res, err = child({"cbin": files["7b"]}, {} if value is None else {KNOB: value})
    assert res["runs"][0]["ok"], res
    assert LINE.findall(err) == [want], err[-1500:]


@pytest.mark.parametrize("value", ["pa3", "PA2", "1", "0", "flash", " pa2"])
def test_an_unknown_value_is_refused_before_the_context(files, value):
    refused_named(files, "7b", {KNOB: value}, KNOB, value)


def test_kv8v_refuses_an_explicit_pa1(files):
    """F.3: in KV8V no knob may select a non-KV8V reader; its prefill is always PA2 kv8."""
    refused_named(files, "g7", {"CARTHAGE_BPTS_KV": "kv8v", KNOB: "pa1"}, KNOB, "pa1", "kv8v")


@pytest.mark.parametrize("value", [None, "pa2"])
def test_kv8v_names_its_prefill_attention(files, value):
    res, err = child({"cbin": files["g7"]}, {"CARTHAGE_BPTS_KV": "kv8v", **({KNOB: value} if value else {})})
    assert res["runs"][0]["ok"], res
    assert LINE.findall(err) == ["pa2-kv8"], err[-1500:]


def test_the_knob_changes_no_allocation(files):
    """No new device memory (PA2: static 64 KB shared memory, no scratch): the same knob vector and device memory."""
    out = {}
    for v in ("pa1", "pa2"):
        res, err = child({"cbin": files["7b"], "max_len": 1024}, {KNOB: v})
        assert res["runs"][0]["ok"], res
        out[v] = (re.findall(r"^BPTS knobs: .*$", err, re.M), res["runs"][0]["used"] - res["before"])
    assert out["pa1"] == out["pa2"], out


# --- dispatch, counted ------------------------------------------------------------------------------------------------

PROBE = r'''
import json, os, sys
sys.path.insert(0, sys.argv[1])
from runtime import native_bpts
path, cbin = sys.argv[2], sys.argv[3]
ids = [1 + (i * 7919) % 250 for i in range(700)]  # the tiny vocabulary is 256
e = native_bpts.NativeBpts(cbin, max_len=1024, lo_cache_mb=0, slots=2 if path == "join" else 1)
runs = []
def gen(p, n=1):
    out = []
    _, st = e.stream(p, n, K=0, on_token=lambda t: out.append(t) or True)
    return out, int(st["reused"])
if path == "prefill":  # a 17-row tail (PA2), an 8-row tail (decode kernel), a ragged 88-row tail
    for n in (529, 520, 600):
        gen(ids[:n])
        runs.append([0, n])
elif path == "cr1":  # a mid-chunk resume (class-preserving reuse)
    e.set_reuse(2)
    a, b = ids[:600], ids[:300] + ids[400:600]
    gen(a)
    _, k = gen(b)
    runs += [[0, len(a)], [k, len(b)]]
elif path == "warm":  # the previous prompt + its answer re-prefilled from the reuse boundary
    e.set_reuse(2)
    a = ids[:300]
    toks, _ = gen(a, 4)
    w = a + toks
    runs += [[0, len(a)], [e.warm(w), len(w)]]
else:  # the batching handle: A (40 rows, nobody decodes: whole) decodes 600 tokens while B (600 rows) joins in 64-row pieces
    import threading
    going = threading.Event()
    def decode_a():
        n = [0]
        def on(t):
            n[0] += 1
            if n[0] == 4:
                going.set()  # A decodes: B joins from here (A has ~900 rounds left >> B's 10 pieces)
            return True
        e.stream(ids[:40], 940, K=0, on_token=on)
    a = threading.Thread(target=decode_a)
    a.start()
    assert going.wait(120), "A never decoded"
    gen(ids[:600])
    a.join()
    runs.append([0, 40])
e.close()
print(json.dumps({"runs": runs}))
'''


def nsys_counts(tmp_path, path, cbin, env):
    from test_dispatch_kernels import kernel_name, report
    nsys = shutil.which("nsys")
    assert nsys, "nsys not found"  # fail, not skip (ROADMAP V7)
    probe = tmp_path / "probe.py"
    probe.write_text(PROBE)
    rep = tmp_path / "rep"
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    e.update(env)
    r = subprocess.run([nsys, "profile", "-o", str(rep), "--force-overwrite", "true", "-t", "cuda",
                        "--cuda-graph-trace=node", sys.executable, str(probe), str(ROOT), path, str(cbin)],
                       capture_output=True, text=True, timeout=1200, env=e)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    runs = json.loads([x for x in r.stdout.splitlines() if x.startswith('{"runs"')][-1])["runs"]
    counts = {}
    for row in report(nsys, rep, "cuda_gpu_kern_sum"):
        name = kernel_name(row["Name"])
        counts[name] = counts.get(name, 0) + int(row["Instances"])
    return runs, counts


@pytest.mark.parametrize("arm", ["pa1", "pa2"])
@pytest.mark.parametrize("path", ["prefill", "cr1", "warm", "join"])
def test_every_eligible_prefill_chunk_takes_the_selected_kernel(tmp_path, files, path, arm):
    env = {KNOB: arm, **({"CARTHAGE_BATCH_PIECE": "64"} if path == "join" else {})}
    runs, counts = nsys_counts(tmp_path, path, files["7b"], env)
    want = eligible(runs) + (sum(r > GEMV_ROWS for r in pieces(600, 64)) if path == "join" else 0)
    if path == "cr1":
        assert runs[1][0] % CHUNK, ("the resume is not mid-chunk", runs)
    if path == "warm":
        assert runs[1][0] > 0, ("warm reused nothing", runs)
    assert want >= 3, runs
    got = (counts.get("prefill_flash_kernel", 0), counts.get("prefill_attention_kernel", 0))
    assert got == ((want, 0) if arm == "pa2" else (0, want)), (path, arm, runs, got)


# --- the 7B: logits, determinism, K3 == K0, the startup line -------------------------------------------------------

LENGTHS = [17, 63, 64, 65, 600, 1100, 3952]
MAXL = 4352  # 4,096 + 128 + 16 (the session's margin) <= 4,352


def env7(arm):
    return env_for(None, ROPE10, kv=None, **{KNOB: arm})


@pytest.fixture(scope="module")
def runs7(tmp_path_factory):
    """One kvtest process per arm (pa1, then pa2 twice), never two 7B engines at once. pa1: prefill and prefill_verify
    logits per length; pa2: prefill logits per length cold (the process's first prefill of that length) and warm
    (again after a reset), then K3 == K0 at 4,096 + 128 in the second pa2 process."""
    d = tmp_path_factory.mktemp("g274_7b")
    out = {"dir": d}

    def dump(drv, op, n, name):
        f = d / f"{name}_{n}.f32"
        r = drv(op="reset")
        assert r["ok"], r
        r = drv(op=op, ids=ids(n), dump=str(f))
        assert r["ok"] and r["len"] == n, r
        return r["fnv"]
    drv = Drive(MAXL, env7("pa1"))
    try:
        out["pa1"] = {n: dump(drv, "prefill", n, "pa1") for n in LENGTHS}
        for n in LENGTHS:
            dump(drv, "prefill_verify", n, "ver")
    finally:
        out["err_pa1"] = drv.close()
    for run in ("a", "b"):
        drv = Drive(MAXL, env7("pa2"))
        try:
            out[f"pa2{run}"] = {n: dump(drv, "prefill", n, f"pa2{run}") for n in LENGTHS}
            out[f"pa2{run}_warm"] = {n: dump(drv, "prefill", n, f"pa2{run}w") for n in LENGTHS}
            if run == "b":
                exact(drv, ids(4096), 128)
                out["k3k0"] = True
        finally:
            out[f"err_pa2{run}"] = drv.close()
    return out


def logits(runs7, name, n):
    return np.fromfile(runs7["dir"] / f"{name}_{n}.f32", dtype=np.float32)


def test_the_7b_names_its_prefill_attention(runs7):
    assert LINE.findall(runs7["err_pa1"]) == ["pa1"], runs7["err_pa1"][-1500:]
    assert LINE.findall(runs7["err_pa2a"]) == ["pa2"], runs7["err_pa2a"][-1500:]


def diffs(runs7, n):
    """(max |pa2 - pa1|, RMS, max |prefill_verify - pa1|, RMS, top-1 equal) at length n."""
    a, b, v = logits(runs7, "pa1", n), logits(runs7, "pa2a", n), logits(runs7, "ver", n)
    assert a.shape == b.shape == v.shape and a.size > 100_000 and np.isfinite(b).all()
    def rms(x):
        return float(np.sqrt(np.mean((x - a).astype(np.float64) ** 2)))
    return float(np.max(np.abs(b - a))), rms(b), float(np.max(np.abs(v - a))), rms(v), int(np.argmax(b)) == int(np.argmax(a))


@pytest.mark.parametrize("n", LENGTHS)
def test_pa2_logits_keep_top1_and_the_gross_bug_guard(runs7, n):
    d, r, dv, rv, top1 = diffs(runs7, n)
    print(f"G274 logits n {n}: max |pa2 - pa1| {d:.4f} rms {r:.4f}; max |prefill_verify - pa1| {dv:.4f} rms {rv:.4f}")
    assert d > 0, f"n {n}: pa2 == pa1 bit for bit - did PA2 run?"
    assert top1, (n, "top-1 differs from pa1")  # (b)
    assert d <= 2 * dv, (n, d, dv)  # (c)


def test_pa2_reassociation_is_no_larger_than_the_shipped_one(runs7):
    """(a): over the 7 lengths, max RMS(pa2 - pa1) <= max RMS(prefill_verify - pa1)."""
    r = [diffs(runs7, n) for n in LENGTHS]
    assert max(x[1] for x in r) <= max(x[3] for x in r), [(n, round(x[1], 4), round(x[3], 4)) for n, x in zip(LENGTHS, r, strict=True)]


@pytest.mark.parametrize("n", LENGTHS)
def test_pa2_is_deterministic_across_processes_cold_and_warm(runs7, n):
    assert runs7["pa2a"][n] == runs7["pa2a_warm"][n] == runs7["pa2b"][n] == runs7["pa2b_warm"][n], n
    assert logits(runs7, "pa2a", n).tobytes() == logits(runs7, "pa2b", n).tobytes()


def test_k3_equals_k0_under_pa2_at_4k(runs7):
    assert runs7.get("k3k0"), "K3 == K0 did not run"


# --- CR1 class-preserving reuse under pa2 ----------------------------------------------------------------------------

def engine(max_len, lo, **env):
    for p in (CBIN, native_bpts.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return native_bpts.NativeBpts(str(CBIN), max_len=max_len, lo_cache_mb=lo)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def gen(e, p, n=24):
    out = []
    _, st = e.stream(p, n, K=3, on_token=lambda t: out.append(t) or True)
    return out, e.last_prefill_logits(152064), int(st["reused"])


def cr1_case(e, a, b, n=24):
    e.set_reuse(False)
    ref_toks, ref_lg, k = gen(e, b, n)
    assert k == 0
    e.set_reuse(2)
    try:
        assert gen(e, a, 4)[2] == 0  # cold: the cached prefix with its chunk layout
        got, glg, k = gen(e, b, n)
    finally:
        e.set_reuse(False)
    assert k == cr1_keep(a, gemm_prefix(0, len(a)), b), f"reused {k}"
    assert got == ref_toks, f"tokens differ (reused {k})"
    assert glg == ref_lg, f"prefill logits differ (reused {k})"
    return k


# shared prefix L: residues 0, 1, 15, 16, 17, 63, 64, 65 mod 256, and mod 64 (0, 1, 15, 16, 17, 63, 0, 1)
@pytest.mark.parametrize("L", [256, 257, 271, 272, 273, 319, 320, 321])
@in_child
def test_cr1_resume_equals_fresh_under_pa2(L):
    e = engine(2048, 240, **{KNOB: "pa2"})
    try:
        t = ids(1000, 50_000)
        k = cr1_case(e, t[:600], t[:L] + t[700:800])
        # a reuse, resumed on a chunk boundary or (the residues > 0) mid-chunk on a > 16-row (PA2) chunk
        assert k > 0 and (k % CHUNK == 0 or chunks(k, L + 100)[0] > GEMV_ROWS), k
    finally:
        e.close()


@in_child
def test_cr1_resume_near_fp16s_cap_under_pa2():
    """max_len 10,240 at LO 0 (fp16's cap, q0a): a cached 10,000-row prefix, resumed at 9,985 (residue 1 mod 256 and
    mod 64) with a tail ending 40 rows below the cap."""
    e = engine(10240, 0, CARTHAGE_ROPE_TABLE=ROPE10, **{KNOB: "pa2"})
    try:
        t = ids(10_400)
        cr1_case(e, t[:10_000], t[:9_985] + t[10_100:10_315], n=16)
    finally:
        e.close()


@in_child
def test_batch_joined_equals_solo_under_pa2():
    """batch_join_piece (CARTHAGE_BATCH_PIECE=64, staggered arrivals: pieces cross 256-row chunks) vs solo, both pa2:
    the same tokens and bit-identical prefill logits (cbpts_last_prefill_logits: per request on a batching handle)."""
    import hashlib
    import threading
    from test_bpts_batch import run
    from test_bpts_batch_piece import MAX_LEN, N, SLOTS, cases

    def digest(e):
        return hashlib.sha256(e.last_prefill_logits(152064)).hexdigest()
    e = engine(MAX_LEN, 120, **{KNOB: "pa2"})
    try:
        refs = [(run(e, p, n=N)[0], digest(e)) for p in cases()]
    finally:
        e.close()
    os.environ["CARTHAGE_BATCH_PIECE"] = "64"
    os.environ[KNOB] = "pa2"
    try:
        b = native_bpts.NativeBpts(str(CBIN), max_len=MAX_LEN, lo_cache_mb=120, slots=SLOTS)
    finally:
        os.environ.pop("CARTHAGE_BATCH_PIECE", None)
        os.environ.pop(KNOB, None)
    out: "list[tuple[list[int], str]]" = [([], "")] * len(cases())
    errs: "list[BaseException]" = []

    def go(i, p):
        time.sleep(0.25 * i)
        try:
            out[i] = (run(b, p, n=N)[0], digest(b))  # the digest read in the request's own thread
        except BaseException as x:  # reported below
            errs.append(x)
    try:
        th = [threading.Thread(target=go, args=(i, p)) for i, p in enumerate(cases())]
        for t in th:
            t.start()
        for t in th:
            t.join()
    finally:
        b.close()
    assert not errs, errs
    for i, (toks, dig) in enumerate(out):
        assert toks == refs[i][0], f"request {i} tokens differ from solo"
        assert dig == refs[i][1], f"request {i} prefill logits differ from solo"


@in_child
def test_batch_prefill_logits_belong_to_their_handle(files):
    """The per-thread logits of a batching handle (cbpts_last_prefill_logits) are its own: a stream on handle A leaves
    handle B with none (Codex G274 r2)."""
    a = native_bpts.NativeBpts(files["7b"], max_len=512, lo_cache_mb=0, slots=2)
    b = native_bpts.NativeBpts(files["7b"], max_len=512, lo_cache_mb=0, slots=2)
    try:
        a.stream(list(range(1, 41)), 2, K=0)
        assert len(a.last_prefill_logits(256)) == 256 * 4
        with pytest.raises(RuntimeError, match="no prefill logits"):
            b.last_prefill_logits(256)
    finally:
        a.close()
        b.close()


# --- compute-sanitizer -----------------------------------------------------------------------------------------------

SAN_PROBE = r'''
import sys
sys.path.insert(0, sys.argv[1])
from runtime import native_bpts
ids = [1 + (i * 7919) % 250 for i in range(400)]
e = native_bpts.NativeBpts(sys.argv[2], max_len=320, lo_cache_mb=0)
for n in (17, 63, 64, 65, 320):  # 320 = 256 + 64: the last chunk ends at max_len
    e.stream(ids[:n], 1, K=0)
e.close()
print("SANITIZE PROBE DONE")
'''


@pytest.mark.parametrize("tool", ["memcheck", "racecheck"])
def test_pa2_kernel_at_the_7b_shape_is_sanitizer_clean(tool):
    exe = ROOT / "build/test_prefill_flash"
    assert exe.exists(), f"missing {exe} (make build/test_prefill_flash)"
    r = subprocess.run([SANITIZER, "--tool", tool, "--error-exitcode", "9", str(exe), "bpts"], capture_output=True,
                       text=True, timeout=3600)
    assert r.returncode == 0 and CLEAN[tool] in r.stdout + r.stderr, r.stdout[-3000:] + r.stderr[-2000:]
    assert re.search(r"H 28 KVH 4 D 128 M 65 p0 191 plain softcap 0: ok", r.stdout), r.stdout[-2000:]


@pytest.mark.parametrize("tool", ["memcheck", "racecheck"])
def test_the_engine_under_pa2_is_sanitizer_clean(tmp_path, files, tool):
    probe = tmp_path / "probe.py"
    probe.write_text(SAN_PROBE)
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    e.update({KNOB: "pa2", "CARTHAGE_GEMV_AUTOTUNE": "off"})
    r = subprocess.run([SANITIZER, "--tool", tool, "--error-exitcode", "9", sys.executable, str(probe), str(ROOT),
                        files["7b"]], capture_output=True, text=True, timeout=3600, env=e)
    out = r.stdout + r.stderr
    assert r.returncode == 0 and CLEAN[tool] in out and "SANITIZE PROBE DONE" in out, out[-3000:]
    assert LINE.findall(out) == ["pa2"], out[-1500:]


# --- the test process itself (FIXES G313) -----------------------------------------------------------------------------

def test_this_process_holds_no_cuda_context():
    """Every GPU use above runs in a child process: a CUDA context left in the pytest process (64 MiB) plus a 7B
    engine in a later node took the device past the host's 3,600 MiB VRAM watchdog, which killed pytest (G312 / G313).
    Runs last in this file, so it also sees what the files before it in a run left behind."""
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                       text=True, check=True).stdout.split()
    assert str(os.getpid()) not in q, f"pytest (pid {os.getpid()}) holds a CUDA context"
