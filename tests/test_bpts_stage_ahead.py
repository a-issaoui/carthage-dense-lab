"""N5 G213 b1: the 7B verify enqueues one stage ahead behind a one-thread gate kernel (research/n5/plans/
2026-11-10_g213_b1_stage_ahead.md; the binding parts: "Final spec resolutions" as amended by rounds 14-22).

- exactness: tokens and the raw logits of every pass (CARTHAGE_GATE_DIGEST=1) are byte-identical with b1 on and off
  (the served file, the 11 l1_specplain prompts x 64 tokens, K3 and K0, CARTHAGE_ZERO_COPY on and off), and so are the
  per-stage hashes of every stage's residual input and output (CARTHAGE_TEST_STAGE_HASH);
- failures: CARTHAGE_TEST_FAIL_STAGE=N:WHERE (wait / evq / publish / flush) raises, never hangs, and the next call on
  the same engine gives the reference tokens (zero-copy on / off, with and without PCIe-streamed layers); teardown after
  a failure;
- startup / eligibility: build/carthage-bpts (the dedicated launcher sets both loading variables EAGER and re-execs),
  runtime/native_bpts.py and build/carthage-server (never set them), each row asserting the reported module loading
  mode, the path and the reason line;
- the probe: CARTHAGE_TEST_PROBE_HANG latch (sequential creates, and concurrent probes), a new context re-probes,
  17 contexts exhaust the 16-key cache, launch serialization is detected, the normal probe takes < 100 ms;
- fork: a forked child gets the PID guard's static message from cbpts_create / cbpts_stage_ahead_state while another
  thread of the parent holds the probe mutex.
Needs the GPU, build/carthage-bpts, build/libcarthage_bpts.so, build/libcarthage_bpts_test.so, build/carthage-server
and the 7B artifact; run under tools/measuring_lock.py run --."""
import json
import os
import re
import select
import subprocess
import sys
import textwrap
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
PROMPTS = os.path.join(ROOT, "research/x5/results/l1_specplain_prompts.json")
BPTS = os.path.join(ROOT, "build/carthage-bpts")
SERVER = os.path.join(ROOT, "build/carthage-server")
TESTLIB = os.path.join(ROOT, "build/libcarthage_bpts_test.so")
TOKDIR = os.path.join(ROOT, "models/hf/Qwen2.5-1.5B-Instruct")  # the Qwen2.5 tokenizer (shared by the 7B)
PDEATH = ["setpriv", "--pdeathsig", "TERM"]
CLEAR = ("CUDA_MODULE_LOADING", "CUDA_MODULE_DATA_LOADING", "CUDA_LAUNCH_BLOCKING", "CUDA_INJECTION64_PATH",
         "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION", "CARTHAGE_STAGE_AHEAD", "CARTHAGE_STAGE_AHEAD_EXEC",
         "CARTHAGE_PIPELINE", "CARTHAGE_TEST_FAIL_STAGE", "CARTHAGE_TEST_STAGE_HASH", "CARTHAGE_TEST_PROBE_HANG",
         "CARTHAGE_TEST_FAKE_CC", "CARTHAGE_TEST_SKIP_ENV_CHECKS", "CARTHAGE_TEST_EXEC_FAIL", "CARTHAGE_GATE_DIGEST",
         "CARTHAGE_ZERO_COPY", "CARTHAGE_STREAM_LAYERS")
EAGER = {"CUDA_MODULE_LOADING": "EAGER", "CUDA_MODULE_DATA_LOADING": "EAGER"}
SA_LINE = re.compile(r"^BPTS stage-ahead: (on \(eager\)|off \((.*)\))$")


def env(**kw):
    """The served configuration (CARTHAGE_DRAFT_TAU 0.4, LO 240, OpenMP as served), no stage-ahead or loading
    variable inherited from the caller, b1 opted in (CARTHAGE_STAGE_AHEAD=1), then kw (None removes a variable)."""
    e = {k: v for k, v in os.environ.items() if k not in CLEAR}
    e.update(CARTHAGE_DRAFT_TAU="0.4", CARTHAGE_LO_CACHE_MB="240", OMP_WAIT_POLICY="ACTIVE", OMP_NUM_THREADS="10",
             VRAM_KILL_MB="3500", CARTHAGE_STAGE_AHEAD="1")  # b1 is opt-in until its timed gate (FIXES G213)
    for k, v in kw.items():
        if v is None:
            e.pop(k, None)
        else:
            e[k] = v
    return e


def prompts():
    with open(PROMPTS) as f:
        return [c["prompt"] for c in json.load(f)["cases"]]


@pytest.fixture(scope="module", autouse=True)
def need():
    for p in (CBIN, PROMPTS, BPTS, SERVER, TESTLIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)


def sa_state(text):
    """(path, reason) from the engine's startup line: ('on', None) or ('off', reason)."""
    lines = [m for m in (SA_LINE.match(ln) for ln in text.splitlines()) if m]
    assert lines, text[-3000:]
    m = lines[-1]
    return ("on", None) if m.group(1).startswith("on") else ("off", m.group(2))


def loading(text):
    m = re.findall(r"^BPTS module loading: (\w+)$", text, re.M)
    assert m, text[-3000:]
    return m[-1]


def environ_of(pid):
    with open(f"/proc/{pid}/environ", "rb") as f:
        return dict(kv.split(b"=", 1) for kv in f.read().split(b"\0") if b"=" in kv)


def startup(cmd, e, timeout=180):
    """Runs cmd until the engine prints its stage-ahead line (or the process exits); returns (stderr text, the
    process's environment at that time, exit code or None), then kills it."""
    p = subprocess.Popen([*PDEATH, *cmd], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=e, cwd=ROOT)
    assert p.stderr is not None
    fd, out, envs, t0 = p.stderr.fileno(), b"", {}, time.time()
    try:
        while time.time() - t0 < timeout:
            r, _, _ = select.select([fd], [], [], 1.0)
            if r:
                chunk = os.read(fd, 65536)
                if not chunk:
                    break
                out += chunk
                if b"BPTS stage-ahead: o" in out:
                    try:
                        envs = environ_of(p.pid)
                    except OSError:
                        pass
                    break
            elif p.poll() is not None:
                break
        else:
            pytest.fail(f"no stage-ahead line within {timeout} s: {out.decode()[-2000:]}")
    finally:
        if p.poll() is None:
            p.kill()
        code = p.wait(30)
    return out.decode(errors="replace"), envs, code


def bench_cmd():
    return [BPTS, "prof", CBIN, "4"]  # one 4-row verify pass x 6: the cheapest single-slot subcommand


# ----------------------------------------------------------------------------------------------------- exactness


def session(e, K, ids_list, n):
    """build/carthage-bpts session: per prompt (tokens, logits digest of every pass); and the stderr text."""
    lines = "".join(f"G {n} {' '.join(map(str, ids))}\n" for ids in ids_list)
    r = subprocess.run([*PDEATH, BPTS, "session", CBIN, str(K), "2048"], input=lines, capture_output=True, text=True,
                       env=e, cwd=ROOT, timeout=1800)
    assert r.returncode == 0, r.stderr[-3000:]
    rows = [json.loads(ln) for ln in r.stdout.splitlines() if ln.startswith("{")]
    assert len(rows) == len(ids_list), r.stdout[-2000:]
    return [(row["tok"], row.get("logits_fnv64")) for row in rows], r.stderr


@pytest.mark.parametrize("K", [3, 0], ids=["K3", "K0"])
@pytest.mark.parametrize("zc", ["1", "0"], ids=["zc1", "zc0"])
def test_tokens_and_logits_byte_identical(K, zc):
    ps = prompts()
    on, err_on = session(env(CARTHAGE_GATE_DIGEST="1", CARTHAGE_ZERO_COPY=zc), K, ps, 64)
    assert sa_state(err_on) == ("on", None) and loading(err_on) == "EAGER"
    ops = [int(x) for x in re.findall(r"max (\d+) operations behind a gate", err_on)]
    assert ops and max(ops) <= 64, err_on[-2000:]  # the bound is enforced (> 64 throws), and reported at release
    off, err_off = session(env(CARTHAGE_GATE_DIGEST="1", CARTHAGE_ZERO_COPY=zc, CARTHAGE_STAGE_AHEAD="0", **EAGER), K, ps, 64)
    assert sa_state(err_off) == ("off", "disabled")
    for i, (a, b) in enumerate(zip(on, off, strict=True)):
        assert a[0] == b[0], f"prompt {i}: tokens differ"
        assert a[1] == b[1], f"prompt {i}: logits digest differs"
    assert all(len(t) == 64 for t, _ in on)


@pytest.mark.parametrize("zc", ["1", "0"], ids=["zc1", "zc0"])
def test_stage_hashes_identical(zc, tmp_path):
    ps = prompts()[5:8]
    files = []
    for arm, extra in (("on", {}), ("off", {"CARTHAGE_STAGE_AHEAD": "0", **EAGER})):
        f = tmp_path / f"hash_{arm}.txt"
        _, err = session(env(CARTHAGE_TEST_STAGE_HASH=str(f), CARTHAGE_ZERO_COPY=zc, **extra), 3, ps, 32)
        assert sa_state(err)[0] == arm
        files.append(f.read_text().splitlines())
    on, off = files
    assert len(on) == len(off) > 20  # one line per verification pass (28 here: 3 prompts x 32 tokens at K3)
    for p, (a, b) in enumerate(zip(on, off, strict=True)):
        sa, sb = a.split(), b.split()
        assert len(sa) == 28 * 7 * 2  # every linear of every layer: (residual input, output) hashes
        bad = [i for i, (x, y) in enumerate(zip(sa, sb, strict=True)) if x != y]
        assert not bad, f"pass {p}: stage hashes differ at {bad[:8]}"


# ------------------------------------------------------------------------------------------------------ failures

CHILD = textwrap.dedent("""
    import json, os, sys
    sys.path.insert(0, {root!r})
    from runtime import native_bpts
    cfg = json.loads(sys.argv[1])
    e = native_bpts.NativeBpts({cbin!r}, max_len=1024, lo_cache_mb=240)
    if cfg["stream"]:
        e.set_stream_layers(cfg["stream"])
    res = []
    for i in range(cfg["calls"]):
        out = []
        try:
            e.stream(cfg["ids"], 24, K=3, on_token=lambda t: out.append(t) or True)
            res.append({{"ok": out}})
        except RuntimeError as x:
            res.append({{"err": str(x)}})
    e.close()
    print("RESULT " + json.dumps(res), flush=True)
""").format(root=ROOT, cbin=CBIN)


def child(cfg, e, timeout=240):
    r = subprocess.run([*PDEATH, sys.executable, "-c", CHILD, json.dumps(cfg)], capture_output=True, text=True, env=e,
                       cwd=ROOT, timeout=timeout)
    assert r.returncode == 0, r.stderr[-3000:]
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads(line[0][7:]), r.stderr


@pytest.mark.parametrize("stream", [0, 2], ids=["cpu_layers", "ring_layers"])
@pytest.mark.parametrize("zc", ["1", "0"], ids=["zc1", "zc0"])
def test_failure_injection_recovers(stream, zc):
    """One injection per process (it fires once): the first call raises at that point, the next two calls on the same
    engine give the reference tokens (the b1-off path's), then the destroy; and a process whose only call fails, then
    destroys (teardown after a failure). Stages: 0 (the first, evq parity 0), 1 (parity 1); with 2 streamed layers (8
    cached, CPU layers 8-12, layer 13 streamed) stage 19 is a CPU stage completed at a ring (GER) layer's split.
    flush: the final flush after the head (its N is ignored). A CPU stage followed by a cached layer does not occur:
    the cached layers are the first 8."""
    ids = prompts()[7]
    points = ["0:wait", "1:wait", "0:evq", "1:evq", "0:publish", "1:publish", "0:flush"]
    if stream:
        points += ["19:wait", "19:evq", "19:publish"]
    cfg = {"ids": ids, "stream": stream, "calls": 3}
    ref, err_ref = child(dict(cfg, calls=1), env(CARTHAGE_ZERO_COPY=zc, CARTHAGE_STAGE_AHEAD="0", **EAGER))
    assert sa_state(err_ref) == ("off", "disabled") and len(ref[0]["ok"]) == 24
    for pt in points:
        n, where = pt.split(":")
        t0 = time.time()
        res, err = child(cfg, env(CARTHAGE_ZERO_COPY=zc, CARTHAGE_TEST_FAIL_STAGE=pt, **EAGER), timeout=60)
        assert sa_state(err) == ("on", None)
        assert time.time() - t0 < 60
        assert "err" in res[0] and f"injected failure at stage {n} ({where})" in res[0]["err"], (pt, res[0])
        assert res[1] == ref[0] and res[2] == ref[0], (pt, res[1:])
    res, err = child(dict(cfg, calls=1), env(CARTHAGE_ZERO_COPY=zc, CARTHAGE_TEST_FAIL_STAGE="2:publish", **EAGER),
                     timeout=60)
    assert "err" in res[0] and "BPTS engine: resources kept" not in err  # the destroy after a failure freed normally


def test_terminal_engine_refuses_every_call():
    """Codex code r2 #1: after a failed drain (CARTHAGE_TEST_FAIL_DRAIN: the drain runs, then counts as failed) the
    engine refuses stream and set_stream_layers (no CUDA work against a poisoned context) and close keeps its resources."""
    code = textwrap.dedent("""
        import os, sys
        sys.path.insert(0, {root!r})
        from runtime import native_bpts
        e = native_bpts.NativeBpts({cbin!r}, max_len=1024, lo_cache_mb=240)
        out = []
        for call in ("stream", "stream", "layers"):
            try:
                if call == "stream":
                    e.stream({ids!r}, 8, K=3, on_token=lambda t: True)
                else:
                    e.set_stream_layers(2)
                out.append("ok")
            except RuntimeError as x:
                out.append(str(x))
        e.close()
        print("RESULT " + "|".join(out), flush=True)
    """).format(root=ROOT, cbin=CBIN, ids=prompts()[7])
    r = subprocess.run([*PDEATH, sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=120,
                       env=env(CARTHAGE_TEST_FAIL_STAGE="0:wait", CARTHAGE_TEST_FAIL_DRAIN="1", **EAGER))
    assert r.returncode == 0, r.stderr[-3000:]
    res = next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:].split("|")
    assert "injected failure at stage 0 (wait)" in res[0], res
    assert "unusable" in res[1], res
    # cbpts_set_stream_layers returns -1 and the binding reports it generically; the refusal is SA_IDLE(), the
    # function's first statement, so no CUDA work ran
    assert res[2] == "native BPTS engine: set_stream_layers failed", res
    assert "resources kept (stage-ahead terminal)" in r.stderr


# ------------------------------------------------------------------------------------------- startup / eligibility


@pytest.mark.parametrize("row", [
    # (env, expected loading mode, expected path, reason, the launcher re-exec'd with the sentinel)
    ({}, "EAGER", "on", None, True),
    ({"CARTHAGE_STAGE_AHEAD_EXEC": "1"}, "EAGER", "on", None, True),  # a stale sentinel: set and re-exec anyway
    (EAGER, "EAGER", "on", None, False),  # pre-set EAGER / EAGER: eligible, no re-exec (no sentinel)
    ({"CUDA_MODULE_LOADING": "LAZY"}, "LAZY", "off", "lazy module loading", False),
    ({"CARTHAGE_STAGE_AHEAD": "0"}, "LAZY", "off", "disabled", False),
    ({"CUDA_MODULE_LOADING": "EAGER", "CUDA_MODULE_DATA_LOADING": "LAZY"}, "EAGER", "off", "lazy data loading", False),
    ({"CUDA_MODULE_LOADING": "EAGER", "CUDA_MODULE_DATA_LOADING": "DEFAULT"}, "EAGER", "off", "lazy data loading", False),
    ({**EAGER, "CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION": "1"}, "EAGER", "off", "lazy function finalization", False),
    ({"CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION": "1"}, "LAZY", "off", "lazy function finalization", False),
    ({"CUDA_LAUNCH_BLOCKING": "1"}, "LAZY", "off", "CUDA_LAUNCH_BLOCKING=1", False),
    ({"CUDA_INJECTION64_PATH": ""}, "LAZY", "off", "injected tool (CUDA_INJECTION64_PATH)", False),
    ({"CARTHAGE_PIPELINE": "2"}, "LAZY", "off", "pipeline", False),
    ({"CARTHAGE_TEST_FAKE_CC": "6.1"}, "EAGER", "off", "compute capability < 7.0", True),
], ids=["unset", "stale_sentinel", "preset_eager", "lazy", "disabled", "data_lazy", "data_default", "lff_eager",
        "lff", "launch_blocking", "injection", "pipeline", "fake_cc61"])
def test_launcher_matrix(row):
    extra, mode, path, reason, reexec = row
    text, envs, _ = startup(bench_cmd(), env(**extra))
    assert loading(text) == mode, text[-2000:]
    assert sa_state(text) == (path, reason), text[-2000:]
    assert (envs.get(b"CARTHAGE_STAGE_AHEAD_EXEC") == b"1") == (reexec or "CARTHAGE_STAGE_AHEAD_EXEC" in extra), envs
    for var in ("CUDA_MODULE_LOADING", "CUDA_MODULE_DATA_LOADING"):  # never forced unless the launcher could use b1
        want = extra.get(var, "EAGER" if reexec else None)
        assert envs.get(var.encode()) == (want.encode() if want is not None else None), (var, envs.get(var.encode()))
    assert ("re-exec" in text) == (reexec and "CUDA_MODULE_LOADING" not in extra), text[-2000:]


def test_launcher_multi_slot_keeps_lazy():
    text, envs, _ = startup([BPTS, "multi", CBIN, PROMPTS, "2", "3", "8"], env())
    assert loading(text) == "LAZY" and sa_state(text) == ("off", "multi-slot")
    assert b"CUDA_MODULE_LOADING" not in envs and b"CARTHAGE_STAGE_AHEAD_EXEC" not in envs


def test_launcher_exec_failure_fails_closed():
    r = subprocess.run([*PDEATH, *bench_cmd()], capture_output=True, text=True, env=env(CARTHAGE_TEST_EXEC_FAIL="1"),
                       cwd=ROOT, timeout=60)
    assert r.returncode == 1
    assert "stage-ahead re-exec failed" in r.stderr and "CARTHAGE_STAGE_AHEAD=0" in r.stderr
    assert "BPTS" not in r.stderr  # no engine, no probe: it exits before any CUDA call


NB = textwrap.dedent("""
    import ctypes, os, sys
    sys.path.insert(0, {root!r})
    from runtime import native_bpts
    if os.environ.get("INIT_CUDART"):  # CUDA initialised in this process (LAZY), then EAGER requested
        rt = ctypes.CDLL(os.environ["INIT_CUDART"])
        assert rt.cudaFree(None) == 0
        os.environ.update(CUDA_MODULE_LOADING="EAGER", CUDA_MODULE_DATA_LOADING="EAGER")
    e = native_bpts.NativeBpts({cbin!r}, max_len=1024, lo_cache_mb=240)
    print("STATE " + native_bpts.stage_ahead_state(), flush=True)
    e.close()
""").format(root=ROOT, cbin=CBIN)


@pytest.mark.parametrize("row", [
    ({}, "LAZY", "off", "lazy module loading"),
    ({"CUDA_MODULE_LOADING": "EAGER"}, "EAGER", "off", "lazy data loading"),
    (EAGER, "EAGER", "on", None),
    ({"INIT_CUDART": "1"}, "LAZY", "off", "loading variables changed after process start"),
], ids=["unset", "data_unset", "eager", "cuda_initialised_lazy"])
def test_native_bpts_matrix(row):
    extra, mode, path, reason = row
    if "INIT_CUDART" in extra:
        import glob
        import shutil
        nvcc = shutil.which("nvcc")
        assert nvcc, "nvcc not on PATH (its CUDA's libcudart initialises CUDA first)"
        cuda = os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
        extra = {"INIT_CUDART": sorted(glob.glob(os.path.join(cuda, "lib64", "libcudart.so*")))[-1]}
    r = subprocess.run([*PDEATH, sys.executable, "-c", NB], capture_output=True, text=True, env=env(**extra), cwd=ROOT,
                       timeout=240)
    assert r.returncode == 0, r.stderr[-3000:]
    assert loading(r.stderr) == mode and sa_state(r.stderr) == (path, reason), r.stderr[-2000:]
    assert ("STATE on" if path == "on" else "STATE unknown") in r.stdout, r.stdout


@pytest.mark.parametrize("row", [
    ({}, "LAZY", "off", "lazy module loading"),
    ({"CUDA_MODULE_LOADING": "EAGER"}, "EAGER", "off", "lazy data loading"),
    (EAGER, "EAGER", "on", None),
    ({**EAGER, "CARTHAGE_STAGE_AHEAD": "0"}, "EAGER", "off", "disabled"),
], ids=["unset", "data_unset", "eager", "disabled"])
def test_server_matrix(row):
    extra, mode, path, reason = row
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    cmd = [SERVER, "--model-dir", TOKDIR, "--cbin", CBIN, "--bpts", "--max-len", "1024", "--insecure-local", "--port",
           str(port), "--model-id", "q7", "--rate-per-minute", "0"]
    text, envs, _ = startup(cmd, env(**extra))
    assert loading(text) == mode and sa_state(text) == (path, reason), text[-2000:]
    for var in ("CUDA_MODULE_LOADING", "CUDA_MODULE_DATA_LOADING"):  # the server never sets them
        assert envs.get(var.encode()) == (extra[var].encode() if var in extra else None), var


# --------------------------------------------------------------------------------------------------------- probe

HANG = textwrap.dedent("""
    import ctypes, sys, threading
    lib = ctypes.CDLL({lib!r})
    lib.cbpts_create.restype = ctypes.c_void_p
    lib.cbpts_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double, ctypes.c_char_p, ctypes.c_int]
    lib.cbpts_stage_ahead_state.restype = ctypes.c_char_p
    lib.cbpts_test_probe.restype = ctypes.c_int
    lib.cbpts_test_probe.argtypes = [ctypes.c_char_p, ctypes.c_int]
    errs = []
    def create():
        err = ctypes.create_string_buffer(512)
        h = lib.cbpts_create({cbin!r}.encode(), 1024, 240.0, err, 512)
        errs.append(("HANDLE" if h else "") + err.value.decode())
    def probe(barrier):
        barrier.wait()
        buf = ctypes.create_string_buffer(512)
        rc = lib.cbpts_test_probe(buf, 512)
        errs.append(("OK " if rc == 0 else "") + buf.value.decode())
    if sys.argv[1] == "sequential":
        create(); create()
    else:
        b = threading.Barrier(2)
        ts = [threading.Thread(target=probe, args=(b,)) for _ in range(2)]
        [t.start() for t in ts]; [t.join() for t in ts]
    for e in errs: print("ERR " + e, flush=True)
    print("STATE " + lib.cbpts_stage_ahead_state().decode(), flush=True)
""").format(lib=TESTLIB, cbin=CBIN)


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
def test_probe_hang_latches(mode):
    """CARTHAGE_TEST_PROBE_HANG=1: the probe never publishes; the first probe times out (fatal, the latch set, every
    probe resource kept), the next one fails on the latch before any CUDA work of its own, no handle is returned and
    the process exits by itself (the stuck probe stream is never synchronised). Concurrent: two threads probe at once
    through the test library's hook (the same mutex / latch / cache path as the engine's init; two 7B engines do not
    fit the device at once)."""
    t0 = time.time()
    r = subprocess.run([*PDEATH, sys.executable, "-c", HANG, mode], capture_output=True, text=True,
                       env=env(CARTHAGE_TEST_PROBE_HANG="1", **EAGER), cwd=ROOT, timeout=240)
    assert r.returncode == 0, r.stderr[-3000:]
    errs = [ln[4:] for ln in r.stdout.splitlines() if ln.startswith("ERR ")]
    assert len(errs) == 2 and not any(e.startswith(("HANDLE", "OK")) for e in errs), r.stdout
    assert sum("did not complete within 1 s" in e for e in errs) == 1, errs
    assert sum("a previous stage-ahead probe left the CUDA context unusable" in e for e in errs) == 1, errs
    assert "STATE fatal" in r.stdout
    assert time.time() - t0 < 200


PROBE = textwrap.dedent("""
    import ctypes, json, sys, threading
    lib = ctypes.CDLL({lib!r})
    lib.cbpts_stage_ahead_state.restype = ctypes.c_char_p
    lib.cbpts_test_probe.restype = ctypes.c_int
    lib.cbpts_test_probe.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.cbpts_test_device_reset.restype = ctypes.c_int
    stop, seen = [], set()
    def watch():  # lock-free reads of the published record throughout
        while not stop:
            seen.add(lib.cbpts_stage_ahead_state().decode())
    w = threading.Thread(target=watch); w.start()
    out = []
    for i in range(int(sys.argv[1])):
        buf = ctypes.create_string_buffer(512)
        out.append([lib.cbpts_test_probe(buf, 512), buf.value.decode()])
        assert lib.cbpts_test_device_reset() == 0
    stop.append(1); w.join()
    print("RESULT " + json.dumps({{"probes": out, "seen": sorted(seen)}}), flush=True)
""").format(lib=TESTLIB)


def test_probe_cache_keys_and_exhaustion():
    """Each new context (cudaDeviceReset between probes) is a new key and runs the probe again; the 17th distinct key
    is answered by the static off("probe cache exhausted") record, never written; a concurrent reader of
    cbpts_stage_ahead_state only ever sees whole published records."""
    r = subprocess.run([*PDEATH, sys.executable, "-c", PROBE, "17"], capture_output=True, text=True, env=env(**EAGER),
                       cwd=ROOT, timeout=240)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads([ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")][0][7:])
    assert [p[0] for p in res["probes"]] == [0] * 16 + [-1], res
    assert res["probes"][-1][1] == "off: probe cache exhausted"
    assert r.stderr.count("BPTS stage-ahead probe: ran") == 16, r.stderr[-2000:]
    assert set(res["seen"]) <= {"unknown", "on", "off: probe cache exhausted"}, res["seen"]
    ms = [float(x) for x in re.findall(r"probe: ran, on in ([\d.]+) ms", r.stderr)]
    assert len(ms) == 16 and max(ms) < 100, ms  # round 22 #4: the normal (asynchronous) probe returns in < 100 ms


def test_engine_reprobes_after_device_reset():
    code = textwrap.dedent("""
        import ctypes
        lib = ctypes.CDLL({lib!r})
        lib.cbpts_create.restype = ctypes.c_void_p
        lib.cbpts_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double, ctypes.c_char_p, ctypes.c_int]
        lib.cbpts_destroy.argtypes = [ctypes.c_void_p]
        for i in range(2):
            err = ctypes.create_string_buffer(512)
            h = lib.cbpts_create({cbin!r}.encode(), 1024, 240.0, err, 512)
            assert h, err.value
            lib.cbpts_destroy(h)
            assert lib.cbpts_test_device_reset() == 0
        print("DONE", flush=True)
    """).format(lib=TESTLIB, cbin=CBIN)
    r = subprocess.run([*PDEATH, sys.executable, "-c", code], capture_output=True, text=True, env=env(**EAGER), cwd=ROOT,
                       timeout=300)
    assert r.returncode == 0 and "DONE" in r.stdout, r.stderr[-3000:]
    assert r.stderr.count("BPTS stage-ahead probe: ran") == 2, r.stderr[-2000:]
    assert r.stderr.count("BPTS stage-ahead: on (eager)") == 2


def test_probe_detects_launch_serialization():
    """CUDA_LAUNCH_BLOCKING=1 with the environment checks bypassed: the gate's launch blocks until the probe's
    publisher thread fires (2 s); the probe drains normally and reports the serialization, no hang."""
    t0 = time.time()
    text, _, _ = startup(bench_cmd(), env(CUDA_LAUNCH_BLOCKING="1", CARTHAGE_TEST_SKIP_ENV_CHECKS="1", **EAGER),
                         timeout=600)
    assert sa_state(text) == ("off", "launch serialization observed"), text[-2000:]
    ms = [float(x) for x in re.findall(r"probe: ran, off: launch serialization observed in ([\d.]+) ms", text)]
    assert ms and 1900 < ms[0] < 4000, text[-2000:]
    assert time.time() - t0 < 600


def test_forked_child_gets_the_pid_guard_message():
    code = textwrap.dedent("""
        import ctypes, os, sys, threading, time
        lib = ctypes.CDLL({lib!r})
        lib.cbpts_create.restype = ctypes.c_void_p
        lib.cbpts_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double, ctypes.c_char_p, ctypes.c_int]
        lib.cbpts_destroy.argtypes = [ctypes.c_void_p]
        lib.cbpts_stage_ahead_state.restype = ctypes.c_char_p
        lib.cbpts_test_hold_probe_mutex.argtypes = [ctypes.c_int]
        err = ctypes.create_string_buffer(512)
        h = lib.cbpts_create({cbin!r}.encode(), 1024, 240.0, err, 512)
        assert h, err.value
        held, release = threading.Event(), threading.Event()
        def hold():
            lib.cbpts_test_hold_probe_mutex(1); held.set(); release.wait(); lib.cbpts_test_hold_probe_mutex(0)
        t = threading.Thread(target=hold); t.start(); held.wait()
        pid = os.fork()
        if pid == 0:
            e2 = ctypes.create_string_buffer(512)
            h2 = lib.cbpts_create({cbin!r}.encode(), 1024, 240.0, e2, 512)
            s = lib.cbpts_stage_ahead_state().decode()
            os.write(1, ("CHILD %s|%s|%s\\n" % (h2 is None, e2.value.decode(), s)).encode())
            os._exit(0)
        t0 = time.time()
        while time.time() - t0 < 10:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, 9); print("CHILD HUNG", flush=True)
        release.set(); t.join()
        lib.cbpts_destroy(h)
        print("DONE", flush=True)
    """).format(lib=TESTLIB, cbin=CBIN)
    r = subprocess.run([*PDEATH, sys.executable, "-c", code], capture_output=True, text=True, env=env(**EAGER), cwd=ROOT,
                       timeout=240)
    assert r.returncode == 0 and "DONE" in r.stdout, r.stderr[-3000:]
    msg = "BPTS: CUDA cannot be used in a forked child"
    assert f"CHILD True|{msg}|{msg}" in r.stdout, r.stdout


def test_fork_before_any_create_is_guarded():
    """Codex code r1 #3 / #4: the guard holds the library-load PID, so a child forked before any engine exists (CUDA
    initialised by another component: cudaFree(0)) is refused too, and the test hook export is guarded as well."""
    code = textwrap.dedent("""
        import ctypes, os
        rt = ctypes.CDLL("libcudart.so")
        rt.cudaFree(ctypes.c_void_p(0))  # another component initialises CUDA in the parent
        lib = ctypes.CDLL({lib!r})
        lib.cbpts_create.restype = ctypes.c_void_p
        lib.cbpts_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_double, ctypes.c_char_p, ctypes.c_int]
        lib.cbpts_test_hold_probe_mutex.argtypes = [ctypes.c_int]
        pid = os.fork()
        if pid == 0:
            lib.cbpts_test_hold_probe_mutex(1)  # a no-op in the child (guarded): must not block or touch state
            lib.cbpts_test_device_reset.restype = ctypes.c_int
            assert lib.cbpts_test_device_reset() == -1  # guarded (Codex code r2 #2): no CUDA call in the child
            e = ctypes.create_string_buffer(512)
            h = lib.cbpts_create({cbin!r}.encode(), 1024, 240.0, e, 512)
            os.write(1, ("CHILD %s|%s\\n" % (h is None, e.value.decode())).encode())
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        print("DONE", status, flush=True)
    """).format(lib=TESTLIB, cbin=CBIN)
    r = subprocess.run([*PDEATH, sys.executable, "-c", code], capture_output=True, text=True, env=env(**EAGER), cwd=ROOT,
                       timeout=120)
    assert r.returncode == 0 and "DONE 0" in r.stdout, (r.stdout, r.stderr[-3000:])
    assert "CHILD True|BPTS: CUDA cannot be used in a forked child" in r.stdout, r.stdout


def test_cuda_initialised_before_the_engine_keeps_b1_off():
    """Codex code r3 #2: CUDA initialised before the engine (here with lazy data loading), then the environment changed
    in-process to EAGER: the variables no longer describe the running CUDA, so b1 must be off (the exec-time environment,
    /proc/self/environ, differs from getenv)."""
    code = textwrap.dedent("""
        import ctypes, os, sys
        rt = ctypes.CDLL("libcudart.so")
        rt.cudaFree(ctypes.c_void_p(0))  # CUDA starts under the inherited (lazy data) environment
        os.environ["CUDA_MODULE_DATA_LOADING"] = "EAGER"  # too late for CUDA, visible to getenv
        sys.path.insert(0, {root!r})
        from runtime import native_bpts
        e = native_bpts.NativeBpts({cbin!r}, max_len=1024, lo_cache_mb=240)
        print("STATE " + native_bpts.stage_ahead_state(), flush=True)
        e.close()
    """).format(root=ROOT, cbin=CBIN)
    r = subprocess.run([*PDEATH, sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=180,
                       env=env(CUDA_MODULE_LOADING="EAGER", CUDA_MODULE_DATA_LOADING="LAZY"))
    assert r.returncode == 0, r.stderr[-3000:]
    assert "BPTS stage-ahead: off (loading variables changed after process start)" in r.stderr, r.stderr[-3000:]


def test_b1_is_opt_in():
    """Until b1 passes its timed gate it is off unless CARTHAGE_STAGE_AHEAD=1: the launcher then forces no loading
    variable and the engine reports why."""
    text, envs, _ = startup(bench_cmd(), env(CARTHAGE_STAGE_AHEAD=None))
    assert sa_state(text) == ("off", "not enabled (CARTHAGE_STAGE_AHEAD=1 opts in)"), text[-2000:]
    assert b"CUDA_MODULE_LOADING" not in envs and b"CARTHAGE_STAGE_AHEAD_EXEC" not in envs
