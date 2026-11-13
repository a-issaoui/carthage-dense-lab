"""N5 G208 stage 1, tests first: one startup-selected cache format (R11, design B.1 / F, Codex rounds 3 #6, 5 #5, 6) and
the engine's lifecycle in it (I.7 T-REFUSE / T-LIFE). Tiny all-zero BPTS files (tests/test_bpts_abi_guards.py's
generator, other attention shapes) drive the refusals; each construction runs in its own process so the device memory
it leaves behind is measured on its own (cudaMemGetInfo through the CUDA runtime, the same primary context).
- CARTHAGE_BPTS_KV = fp16 | kv8v (default fp16), CARTHAGE_BPTS_ATTN = auto | dt1 | kv8: parsed once at init, any
  other spelling refused, named.
- In KV8V every knob that could select a non-KV8V reader or writer is refused before any device allocation:
  CARTHAGE_DRAFT_ATTN=old, CARTHAGE_O18B=1; a (head_dim, G) outside the KV8V draft list; dt1 where family A is not
  capable (refused at point 2, after the context, before the arena).
- The dense-only knobs (CARTHAGE_KV8V=auto ...) are not refused (shared envs keep working).
- The memory-affecting knob vector is derived from the code and printed at init; a certified vector binds a cap.
- T-LIFE: construct / destroy cycles and CARTHAGE_TEST_DMALLOC_FAIL=n at every allocation leave 0 MiB behind.
Needs the GPU and build/libcarthage_bpts.so; run under tools/measuring_lock.py run --."""
import json
import os
import pathlib
import re
import subprocess
import sys

import pytest

from g208_pending import ROOT, require_feature, require_kv_knob
from test_bpts_abi_guards import tiny

CUDART = os.environ.get("CUDA_PATH", "/usr/local/cuda") + "/lib64/libcudart.so"
# one construction in a fresh process: device memory used before (context only) and after, the error, the stderr
CHILD = r'''
import ctypes, json, os, sys
sys.path.insert(0, sys.argv[1])
rt = ctypes.CDLL(sys.argv[2])
def used():
    f, t = ctypes.c_size_t(), ctypes.c_size_t()
    assert rt.cudaMemGetInfo(ctypes.byref(f), ctypes.byref(t)) == 0
    return (t.value - f.value) / 2**20
spec = json.loads(sys.argv[3])
ctx = spec.get("ctx", True)
if ctx:
    rt.cudaFree(None)  # the primary context, so "before" includes it
from runtime import native_bpts
before = used() if ctx else None
out = []
cycles = spec.get("cycles", 1)
each = spec.get("env_each") or [{}] * cycles
for i in range(cycles):
    os.environ.update(each[i])
    e = None
    try:
        e = native_bpts.NativeBpts(spec["cbin"], max_len=spec.get("max_len", 64), lo_cache_mb=spec.get("lo_cache_mb", 0),
                                   slots=spec.get("slots", 1))
        if spec.get("stream_layers"):  # after init, as the server does (set_stream_layers raises when refused)
            e.set_stream_layers(spec["stream_layers"])
        if "graph_limit_mib" in spec:  # X5's post-init cap on optional graph memory (no Python wrapper)
            e._lib.cbpts_set_graph_limit.restype = ctypes.c_int
            e._lib.cbpts_set_graph_limit.argtypes = [ctypes.c_void_p, ctypes.c_double]
            if e._lib.cbpts_set_graph_limit(e._h, float(spec["graph_limit_mib"])) != 0:
                raise RuntimeError("cbpts_set_graph_limit refused graph_limit_mib")
        out.append({"ok": True})
    except RuntimeError as ex:
        out.append({"ok": False, "err": str(ex)})
    finally:
        if e is not None:
            e.close()
    out[-1]["used"] = used()
print(json.dumps({"before": before, "runs": out}))
'''


def child(spec, env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    e.update(env)
    r = subprocess.run([sys.executable, "-c", CHILD, str(ROOT), CUDART, json.dumps(spec)], capture_output=True, text=True,
                       env=e, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1]), r.stderr


def no_context_left(spec, env):
    """A refusal at point 1 happens before the CUDA context: this process never appears on the device."""
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); from runtime import native_bpts\n"
            f"try:\n    native_bpts.NativeBpts({spec['cbin']!r}, max_len=64, lo_cache_mb=0)\nexcept RuntimeError as e:\n"
            "    print('REFUSED', e)\nimport os, subprocess\n"
            "q = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True,"
            " text=True, check=True).stdout.split()\nprint('ONDEVICE' if str(os.getpid()) in q else 'OFFDEVICE')\n")
    e = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    e.update(env)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=e, timeout=300)
    # round 6: no ignored exit code - the probe exits 0 (a failed nvidia-smi raises: an empty list would read OFFDEVICE),
    # and the construction was refused (else OFFDEVICE proves nothing)
    assert r.returncode == 0 and "REFUSED" in r.stdout, r.stdout[-1500:] + r.stderr[-1500:]
    return r.stdout


RESIDUE_MIB = 1.0  # what a first successful construction may leave (lazily loaded kernel modules), never a cache
SHAPES = {"g1": {}, "g7": {"hidden": 896, "heads": 7, "kv_heads": 1}, "g3": {"hidden": 384, "heads": 3, "kv_heads": 1},
          "d64": {"hidden": 128, "heads": 2, "kv_heads": 1, "head_dim": 64}}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("kv8v")
    return {k: tiny(d / f"{k}.cbin", **v) for k, v in SHAPES.items()}


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_fp16_mode_loads_every_tiny_shape(files, shape):
    """The baseline the refusals are measured against: today's engine (fp16) loads each shape and leaves only the
    one-time runtime residue of its first kernels behind (64 KiB measured 2026-11-11: module code), under 1 MiB."""
    res, err = child({"cbin": files[shape]}, {})
    assert res["runs"][0]["ok"], res
    assert 0 <= res["runs"][0]["used"] - res["before"] < RESIDUE_MIB, (res, err[-1000:])


def refused_named(files, shape, env, *names, point1=True):
    require_kv_knob()
    res, err = child({"cbin": files[shape]}, env)
    run = res["runs"][0]
    assert not run["ok"], f"{env} on {shape} was accepted"
    for n in names:
        assert n.lower() in run["err"].lower(), (n, run["err"])
    assert run["used"] == res["before"], f"{env}: {run['used'] - res['before']} MiB left after the refusal"
    if point1:  # before the CUDA context and any device allocation
        assert "OFFDEVICE" in no_context_left({"cbin": files[shape]}, env)


@pytest.mark.parametrize("value", ["kv8", "KV8V", "int8", "1", "fp32"])
def test_unknown_kv_mode_is_refused(files, value):
    refused_named(files, "g1", {"CARTHAGE_BPTS_KV": value}, "CARTHAGE_BPTS_KV", value)


@pytest.mark.parametrize("value", ["DT1", "a", "b", "2", "kv8v"])
def test_unknown_attention_family_is_refused(files, value):
    refused_named(files, "g1", {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": value}, "CARTHAGE_BPTS_ATTN", value)


@pytest.mark.parametrize("env,names", [
    ({"CARTHAGE_DRAFT_ATTN": "old"}, ("CARTHAGE_DRAFT_ATTN",)),
    ({"CARTHAGE_O18B": "1"}, ("CARTHAGE_O18B",)),
    ({"CARTHAGE_O18B": "yes"}, ("CARTHAGE_O18B",)),  # round 3 #6: an unknown spelling is refused, not read as "on"
    ({"CARTHAGE_DRAFT_ATTN": "bogus"}, ("CARTHAGE_DRAFT_ATTN",)),
])
def test_kv8v_refuses_a_non_kv8v_reader_knob(files, env, names):
    refused_named(files, "g7", {"CARTHAGE_BPTS_KV": "kv8v", **env}, *names)


def test_kv8v_refuses_a_shape_outside_the_draft_list(files):
    """(head_dim 128, G 3) has no KV8V draft attention instantiation (design C.2 / F.2 point 1); fp16 loads it (the old
    draft kernel)."""
    refused_named(files, "g3", {"CARTHAGE_BPTS_KV": "kv8v"}, "kv8v", "G 3")


def test_dt1_family_on_an_incapable_shape_is_refused_at_the_probe(files):
    """F.2 point 2: head_dim 64 is in the KV8V draft list but DT1 needs 128: CARTHAGE_BPTS_ATTN=dt1 is refused after
    the context, before the arena (nothing allocated); auto and kv8 load it with family B."""
    refused_named(files, "d64", {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": "dt1"}, "CARTHAGE_BPTS_ATTN", "dt1",
                  point1=False)
    for fam in ("auto", "kv8"):
        res, err = child({"cbin": files["d64"]}, {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": fam})
        assert res["runs"][0]["ok"], res
        assert re.search(r"BPTS KV8V: family B", err), err[-1000:]


def gpu_identity():
    """(cc major, cc minor, SMs) of device 0, from the CUDA runtime (the engine's own probe inputs), read in a child
    process: the pytest process holds no CUDA context (FIXES G313)."""
    code = ("import ctypes, sys\nrt = ctypes.CDLL(sys.argv[1])\nvals = []\n"
            "for attr in (75, 76, 16):  # cudaDevAttrComputeCapabilityMajor / Minor, cudaDevAttrMultiProcessorCount\n"
            "    v = ctypes.c_int()\n    assert rt.cudaDeviceGetAttribute(ctypes.byref(v), attr, 0) == 0\n"
            "    vals.append(v.value)\nprint(*vals)\n")
    r = subprocess.run([sys.executable, "-c", code, CUDART], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    major, minor, sms = map(int, r.stdout.split())
    return major, minor, sms


# FIXES G285: Q6 (research/n5/results/q63/q6/selection.json) measured family A faster on this GPU only
MEASURED_AUTO = {(7, 5, 14): "A"}


@pytest.mark.parametrize("fam", ["auto", None])
def test_auto_resolves_to_the_measured_per_gpu_family(files, fam):
    """G285: auto (and unset) take the family Q6 measured on this GPU (cc, SMs) where that family is capable, else
    B; the source is printed on its own line, the `BPTS KV8V: family X, SMs ...` line keeps its format."""
    env = {"CARTHAGE_BPTS_KV": "kv8v", **({"CARTHAGE_BPTS_ATTN": fam} if fam else {})}
    res, err = child({"cbin": files["g7"]}, env)
    assert res["runs"][0]["ok"], res
    measured = gpu_identity() in MEASURED_AUTO and (MEASURED_AUTO[gpu_identity()] != "A" or dt1_capable_here(files)[0])
    want = MEASURED_AUTO[gpu_identity()] if measured else "B"
    assert re.search(rf"^BPTS KV8V: family {want}, SMs \d+", err, re.M), err[-1500:]
    src = "measured" if measured else "unmeasured"
    assert re.search(rf"^BPTS KV8V auto: family {want} \({src}", err, re.M), err[-1500:]


def dt1_capable_here(files):
    res, err = child({"cbin": files["g7"]}, {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": "dt1"})
    return res["runs"][0]["ok"], res, err


@pytest.mark.parametrize("gpu,shape,want,src", [("7.5.14", "g7", "A", "measured"), ("9.9.99", "g7", "B", "unmeasured"),
                                                ("7.5.14", "d64", "B", "unmeasured")])
def test_auto_table_lookup_by_identity(files, gpu, shape, want, src):
    """G285 (Codex r1 #2): the table itself, on any GPU, through the CARTHAGE_TEST_AUTO_GPU identity hook: the
    measured GPU gives A, an unmeasured one B, and the measured GPU on a DT1-incapable shape (head_dim 64) B."""
    if want == "A" and not dt1_capable_here(files)[0]:
        pytest.skip("DT1 is not resident on this GPU for the G7 shape: family A cannot be selected")
    res, err = child({"cbin": files[shape]}, {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_TEST_AUTO_GPU": gpu})
    assert res["runs"][0]["ok"], res
    assert re.search(rf"^BPTS KV8V: family {want}, SMs", err, re.M), err[-1500:]
    assert re.search(rf"^BPTS KV8V auto: family {want} \({src}", err, re.M), err[-1500:]


@pytest.mark.parametrize("bad", ["7.5", "7.5.14x", "a.b.c", "-1.5.14", "7.-1.14", "7.5.0", "4294967303.5.14", "7..14", " 7.5.14"])
def test_a_malformed_auto_gpu_hook_is_refused(files, bad):
    res, _ = child({"cbin": files["g7"]}, {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_TEST_AUTO_GPU": bad})
    assert not res["runs"][0]["ok"] and "CARTHAGE_TEST_AUTO_GPU" in res["runs"][0]["err"], res


@pytest.mark.parametrize("fam,want", [("kv8", "B"), ("dt1", "A")])
def test_a_forced_family_is_not_resolved_by_auto(files, fam, want):
    """Codex r1 #3: dt1 is required to load only where DT1 is capable; elsewhere it is the named refusal."""
    res, err = child({"cbin": files["g7"]}, {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": fam,
                                             "CARTHAGE_TEST_AUTO_GPU": "7.5.14"})
    assert "BPTS KV8V auto:" not in err
    if fam == "dt1" and not res["runs"][0]["ok"]:
        assert "CARTHAGE_BPTS_ATTN=dt1" in res["runs"][0]["err"], res
        return
    assert res["runs"][0]["ok"], res
    assert re.search(rf"^BPTS KV8V: family {want}, SMs", err, re.M), err[-1500:]


@pytest.mark.parametrize("env", [{}, {"CARTHAGE_O18B": "0"}, {"CARTHAGE_DRAFT_GRAPH": "0"}, {"CARTHAGE_BATCH_DRAFT": "0"},
                                 {"CARTHAGE_PIPELINE": "2"}, {"CARTHAGE_KV8V": "auto"}, {"CARTHAGE_KV8": "1"},
                                 {"CARTHAGE_DT1F": "1"}, {"CARTHAGE_PA2": "0"}, {"CARTHAGE_LONG_MIN_POS": "2048"}])
def test_kv8v_accepts_the_compatible_knobs(files, env):
    """F.3: knobs that cannot select a non-KV8V path, and the dense-only ones, load; one startup line names the family
    and its parts (F.2)."""
    require_kv_knob()
    res, err = child({"cbin": files["g7"]}, {"CARTHAGE_BPTS_KV": "kv8v", **env})
    assert res["runs"][0]["ok"], (env, res)
    m = re.search(r"BPTS KV8V: family ([AB]).*SMs (\d+).*bps (\d+).*PS (\d+).*PL (\d+).*MINPOS (\d+)", err)
    assert m, err[-1500:]
    if env.get("CARTHAGE_LONG_MIN_POS"):
        assert m.group(6) == env["CARTHAGE_LONG_MIN_POS"]


@pytest.mark.parametrize("value", ["fp16", None])
def test_fp16_spelling_and_unset_are_the_same_engine(files, value):
    require_kv_knob()
    res, err = child({"cbin": files["g7"]}, {"CARTHAGE_BPTS_KV": value} if value else {})
    assert res["runs"][0]["ok"], res
    assert "BPTS KV8V" not in err


# --- T-LIFE ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("family", ["kv8", "dt1"])
def test_construct_destroy_cycles_return_every_byte(files, family):
    require_kv_knob()
    res, _ = child({"cbin": files["g1"], "cycles": 3, "slots": 2}, {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": family})
    assert all(r["ok"] for r in res["runs"]), res
    first = res["runs"][0]["used"]
    assert 0 <= first - res["before"] < RESIDUE_MIB, res  # the one-time module residue only
    assert [r["used"] for r in res["runs"]] == [first] * 3, res  # cycles 2 and 3 return to cycle 1's level exactly


def expected_dmallocs(cbin, family, err):
    """The number of device allocations construction makes (round 4 #7), derived, not hard-coded: the VRAM model's
    allocation list (tools/vram_model_bpts.py, design G.1's order, one entry per dmalloc, replay-verified) for this
    file at the child's max_len 64, 1 slot, LO 0, KV8V and the family's DT1 grid PG = max(PS, PL) from the F.2 startup
    line (family A; family B has no DT1 scratch). PF-OV and V1 are on (their defaults)."""
    sys.path.insert(0, str(ROOT / "tools"))
    import vram_model_bpts as vm
    m = re.search(r"BPTS KV8V: family ([AB]), SMs \d+, bps \d+, PS (\d+), PL (\d+)", err)
    assert m, err[-1500:]
    assert m.group(1) == ("A" if family == "dt1" else "B"), m.group(0)
    pg = max(int(m.group(2)), int(m.group(3))) if family == "dt1" else 0
    groups, _ = vm.allocations(vm.header(cbin), 64, 1, 0.0, **{"kv": "kv8v", "dt1_parts": pg})
    assert groups["kv"] and (groups["dt1"] != []) == (family == "dt1"), groups  # the slabs, and DT1 only in A
    return sum(len(v) for v in groups.values())


@pytest.mark.parametrize("family", ["kv8", "dt1"])
def test_allocation_failure_at_every_dmalloc_frees_everything(files, family):
    """CARTHAGE_TEST_DMALLOC_FAIL=n throws at the n-th dmalloc: every n up to the first construction that succeeds.
    Each failure propagates (named), leaves 0 MiB, and the next construction in the same process succeeds. The sweep
    ends at exactly n = (the model's allocation count) + 1 (round 4 #7): an allocation that bypasses dmalloc (raw
    cudaMalloc) shortens the sweep, and one the model lacks lengthens it - either fails."""
    require_feature(("native/engine_bpts.cu", "CARTHAGE_BPTS_KV"), ("native/engine_bpts.cu", "CARTHAGE_TEST_DMALLOC_FAIL"))
    env = {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": family}
    _, err = child({"cbin": files["g1"]}, env)
    want = expected_dmallocs(files["g1"], family, err)
    n = 1
    while True:
        res, _ = child({"cbin": files["g1"], "cycles": 2, "env_each": [{"CARTHAGE_TEST_DMALLOC_FAIL": str(n)},
                                                                       {"CARTHAGE_TEST_DMALLOC_FAIL": "0"}]}, env)
        first, second = res["runs"]
        assert second["ok"] and 0 <= second["used"] - res["before"] < RESIDUE_MIB, (n, res)
        if first["ok"]:
            break
        # a failure before any kernel ran leaves exactly nothing; after one, at most the module residue
        assert "CARTHAGE_TEST_DMALLOC_FAIL" in first["err"] and 0 <= first["used"] - res["before"] < RESIDUE_MIB, (n, first)
        n += 1
        assert n <= want + 1, f"construction still fails at dmalloc {n - 1}: more allocations than the model's {want}"
    assert n == want + 1, f"the sweep ended at n = {n}, the model has {want} allocations (want n = {want + 1})"


# --- the certified, code-derived knob vector (Codex round 6) ---------------------------------------------------------

VECTOR_MIN = {"kv", "family", "dt1_pg", "max_len", "slots", "lo_mb", "draft_graph", "prebuild_graphs", "graph_limit_mib",
              "pf_overlap", "v1", "zero_copy", "ger", "stream_layers", "draft_vocab_n"}
# the vector fields that are not an env knob: init / API parameters and values derived from them (dt1_pg: the family's
# DT1 grid, from the hardware); every other field is the bpts_memory key of a registry knob
PARAM_FIELDS = {"max_len", "slots", "lo_mb", "stream_layers", "graph_limit_mib", "dt1_pg"}


def make_words(text, name):
    """The words of a `NAME := ...` Makefile variable (continuation lines joined), $(VAR) expanded recursively."""
    m = re.search(rf"^{name}\s*:=((?:.*\\\n)*.*)$", text, re.M)
    assert m, f"Makefile has no {name} :="
    out = []
    for w in m.group(1).replace("\\\n", " ").split():
        v = re.fullmatch(r"\$\((\w+)\)", w)
        out += make_words(text, v.group(1)) if v else [w]
    return out


def bpts_sources():
    """Every source of the 7B's build (round 3 #4), derived, not listed by hand: the translation units of
    build/carthage-bpts and build/libcarthage_bpts.so ($(BPTS_SRC) + the two mains + the CPU residual), every local
    header they include (transitively), and the Python wrapper (it reads CARTHAGE_LO_CACHE_MB)."""
    mk = (ROOT / "Makefile").read_text()
    for target, main in (("build/carthage-bpts", "native/bpts_main.cpp"), ("build/libcarthage_bpts.so", "native/capi_bpts.cpp")):
        assert re.search(rf"^{re.escape(target)}:\s*{re.escape(main)}\b", mk, re.M), (target, main)
        assert re.search(rf"\s{re.escape(main)} \$\(BPTS_SRC\) build/cpu_residual_pic\.o", mk), (target, "recipe")
    todo = make_words(mk, "BPTS_SRC") + ["native/bpts_main.cpp", "native/capi_bpts.cpp", "native/cpu_residual.cpp"]
    seen = {"runtime/native_bpts.py"}
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for inc in re.findall(r'^\s*#\s*include\s+"([^"]+)"', (ROOT / f).read_text(), re.M):
            for d in (str(pathlib.PurePosixPath(f).parent), "native", "kernels"):
                cand = f"{d}/{inc}"
                if (ROOT / cand).exists():
                    todo.append(os.path.normpath(cand))  # kernels/../native/x.h -> native/x.h
                    break
    return sorted(seen)


def bpts_knobs_read():
    """Every CARTHAGE_* name inside any string literal of the 7B's sources: getenv, env_int-style helpers, macros,
    named constants."""
    read = set()
    for p in bpts_sources():
        for lit in re.findall(r'"((?:[^"\\\n]|\\.)*)"', (ROOT / p).read_text()):
            read |= set(re.findall(r"\bCARTHAGE_[A-Z0-9_]+", lit))
    return read


def memory_fields():
    """The complete code-derived set of vector fields: the bpts_memory key of every memory-affecting knob the sources
    read, plus the parameter fields. G208Pending only while neither the stage nor any classification exists."""
    # round 5 #3: one feature with the stage marker - once CARTHAGE_BPTS_KV exists, zero classifications is a failure
    require_feature(("native/engine_bpts.cu", "CARTHAGE_BPTS_KV"), ("tools/knob_registry.json", '"bpts_memory"'))
    knobs = json.loads((ROOT / "tools/knob_registry.json").read_text())["knobs"]
    read = bpts_knobs_read()
    assert any("bpts_memory" in knobs.get(k, {}) for k in read), "no knob the 7B reads carries bpts_memory"
    unclassified = sorted(k for k in read if "bpts_memory" not in knobs.get(k, {}))
    assert not unclassified, f"BPTS knobs without bpts_memory: {unclassified}"
    bad = sorted(k for k in read if not (knobs[k]["bpts_memory"] is False or isinstance(knobs[k]["bpts_memory"], str)))
    assert not bad, f"bpts_memory must be false or the vector key: {bad}"
    # round 6 #2: one key per memory-affecting knob - two knobs on one key would collapse into one set element, and
    # the second would get no INCREASES case (a parameter field may share its key with the knob that sets it)
    keys = {}
    for k in sorted(read):
        if knobs[k]["bpts_memory"]:
            keys.setdefault(knobs[k]["bpts_memory"], []).append(k)
    shared = {key: ks for key, ks in keys.items() if len(ks) > 1}
    assert not shared, f"bpts_memory keys shared by several knobs: {shared}"
    return set(keys) | PARAM_FIELDS


def test_the_bpts_sources_are_derived_from_the_build():
    src = bpts_sources()
    for f in ("native/bpts.cu", "native/engine_bpts.cu", "native/engine_bpts.h", "native/bpts_main.cpp",
              "native/capi_bpts.cpp", "native/draft_vocab.h", "kernels/carthage_qlinear.cu", "runtime/native_bpts.py"):
        assert f in src, (f, src)
    assert all((ROOT / f).exists() for f in src), src


def test_every_bpts_knob_is_classified_for_memory():
    """Round 6: the vector is exhaustive by construction - every CARTHAGE_* knob of the 7B's sources (every string
    literal of every source of its build, round 2 #7 / round 3 #4) carries a registry field bpts_memory: false, or the
    vector key its value sets (it changes a device or pinned allocation)."""
    fields = memory_fields()
    assert VECTOR_MIN <= fields, sorted(VECTOR_MIN - fields)


def test_the_knob_vector_is_printed_at_init(files):
    """Round 3 #5: the printed vector is exactly the code-derived set of memory fields, no more, no fewer."""
    require_feature(("native/engine_bpts.cu", "CARTHAGE_BPTS_KV"), ("native/engine_bpts.cu", "BPTS knobs:"))
    _, err = child({"cbin": files["g7"]}, {"CARTHAGE_BPTS_KV": "kv8v"})
    m = re.search(r"BPTS knobs: (\{.*\})", err)
    assert m, err[-1500:]
    vec = json.loads(m.group(1))
    fields = memory_fields()
    assert set(vec) == fields, sorted(set(vec) ^ fields)
    assert vec["kv"] == "kv8v" and vec["family"] in ("A", "B")


def test_every_code_derived_memory_field_has_an_increase_case():
    """Round 3 #5: a field the code adds to the vector needs its INCREASES case in the same change."""
    fields = memory_fields()
    assert set(INCREASES) == fields - {"dt1_pg"}, sorted(set(INCREASES) ^ (fields - {"dt1_pg"}))


# memory-increasing deviations from a certified vector at its cap (each alone): refused, named. One case per
# memory-increasing field of VECTOR_MIN (round 2 #8): the env knobs, the init parameters (max_len above the certified
# cap, slots, LO MiB) and the post-init setters (stream layers, the graph limit). dt1_pg is derived from the family
# (DT1 scratch exists only in family A), so the family case may name either key.
CERT_LEN = 32  # the certified cap of the tiny file (its RoPE table has 64 rows, so 2 x CERT_LEN still loads)
BASE = {"CARTHAGE_BPTS_KV": "kv8v", "CARTHAGE_BPTS_ATTN": "kv8", "CARTHAGE_PREBUILD_GRAPHS": "0", "CARTHAGE_PF_OVERLAP": "0",
        "CARTHAGE_V1": "0", "CARTHAGE_DRAFT_GRAPH": "0", "CARTHAGE_ZERO_COPY": "1", "CARTHAGE_GER": "0"}
# (env change, spec change, the keys of which one must be named, refused after init)
INCREASES = {
    "kv": ({"CARTHAGE_BPTS_KV": "fp16"}, {}, ("kv",), False),
    "family": ({"CARTHAGE_BPTS_ATTN": "dt1"}, {}, ("family", "dt1_pg"), False),
    "max_len": ({}, {"max_len": 2 * CERT_LEN}, ("max_len",), False),
    "slots": ({}, {"slots": 2}, ("slots",), False),
    "lo_mb": ({}, {"lo_cache_mb": 1}, ("lo_mb",), False),
    "draft_graph": ({"CARTHAGE_DRAFT_GRAPH": "1"}, {}, ("draft_graph",), False),
    "prebuild_graphs": ({"CARTHAGE_PREBUILD_GRAPHS": "1"}, {}, ("prebuild_graphs",), False),
    "pf_overlap": ({"CARTHAGE_PF_OVERLAP": "1"}, {}, ("pf_overlap",), False),
    "v1": ({"CARTHAGE_V1": "1"}, {}, ("v1",), False),
    "zero_copy": ({"CARTHAGE_ZERO_COPY": "0"}, {}, ("zero_copy",), False),  # off: device copies of the LO outputs
    "ger": ({"CARTHAGE_GER": "1"}, {}, ("ger",), False),  # on: GER's output buffers for streamed layers
    "draft_vocab_n": ({"CARTHAGE_DRAFT_VOCAB_N": "64"}, {}, ("draft_vocab_n",), False),  # + the sidecar (below)
    "stream_layers": ({}, {"stream_layers": 1}, ("stream_layers",), True),
    "graph_limit_mib": ({}, {"graph_limit_mib": 200}, ("graph_limit_mib",), True),  # above the certified 100
}
MEMORY_FIELDS = VECTOR_MIN - {"dt1_pg"}  # every field of the vector can raise memory; dt1_pg follows the family


def test_every_memory_field_has_an_increase_case():
    """The design's minimum, checked today; the code-derived set is checked once classified (above)."""
    assert set(INCREASES) == MEMORY_FIELDS, sorted(set(INCREASES) ^ MEMORY_FIELDS)


def draft_vocab_sidecar(cbin, out):
    """A valid sidecar of the tiny file (tools/make_draftvocab.py's writer): the identity order of its vocabulary."""
    sys.path.insert(0, str(ROOT / "tools"))
    import numpy as np
    import make_draftvocab as mdv
    size, sha, header = mdv.cbin_index(str(cbin))
    mdv.write(str(out), np.arange(header["config"]["vocab"], dtype=np.int32), size, sha, {"test": "g208 round 2 #8"})
    return str(out)


@pytest.mark.parametrize("key", sorted(INCREASES))
def test_a_certified_cap_refuses_a_memory_increasing_knob(files, tmp_path, key):
    """Round 5 #5 / round 6: a cap certified with knob vector X (CARTHAGE_BPTS_CERT, the Q5 record) refuses at that
    max_len a vector that differs from X in a memory-increasing direction; the certified vector and a decrease load.
    The certified graph limit is 100 MiB: init applies it, a later set_graph_limit above it (or 0, unlimited) is refused."""
    require_feature(("native/engine_bpts.cu", "CARTHAGE_BPTS_KV"), ("native/engine_bpts.cu", "BPTS knobs:"),
                    ("native/engine_bpts.cu", "CARTHAGE_BPTS_CERT"))  # one feature: the certified cap
    change, spec, keys, post_init = INCREASES[key]
    if key == "draft_vocab_n":
        change = {**change, "CARTHAGE_DRAFT_VOCAB": draft_vocab_sidecar(files["g7"], tmp_path / "g7.draftvocab.bin")}
    base_spec = {"cbin": files["g7"], "max_len": CERT_LEN}
    _, err = child(base_spec, BASE)
    m = re.search(r"BPTS knobs: (\{.*\})", err)
    assert m, err[-1500:]
    vec = json.loads(m.group(1))
    assert vec["max_len"] == CERT_LEN and vec["slots"] == 1 and vec["lo_mb"] == 0, vec
    vec["graph_limit_mib"] = 100
    cert = tmp_path / "cert.json"
    cert.write_text(json.dumps({"certified": [{"max_len": CERT_LEN, "knobs": vec}]}))
    with_cert = {**BASE, "CARTHAGE_BPTS_CERT": str(cert)}
    ok, _ = child(base_spec, with_cert)
    assert ok["runs"][0]["ok"], ok
    if key == "graph_limit_mib":
        for lower in (100, 50):  # the certified value and a decrease are accepted
            low, _ = child({**base_spec, "graph_limit_mib": lower}, with_cert)
            assert low["runs"][0]["ok"], (lower, low)
    bad, _ = child({**base_spec, **spec}, {**with_cert, **change})
    run = bad["runs"][0]
    assert not run["ok"] and any(k in run["err"] for k in keys), (key, bad)
    if post_init:  # refused by the setter: the engine was built and closed, so at most the module residue remains
        assert 0 <= run["used"] - bad["before"] < RESIDUE_MIB, bad
    else:  # refused at init: nothing allocated
        assert run["used"] == bad["before"], bad
    if key == "graph_limit_mib":
        unlimited, _ = child({**base_spec, "graph_limit_mib": 0}, with_cert)  # 0 = no limit: an increase too
        assert not unlimited["runs"][0]["ok"] and "graph_limit_mib" in unlimited["runs"][0]["err"], unlimited


def test_auto_resolving_to_a_is_checked_against_the_certificate_after_the_probe(files, tmp_path):
    """G285 (Codex r1 #1): auto is provisionally B before the context, so only the post-probe check sees A: on the
    measured identity a family-B certificate refuses auto (before the arena: nothing allocated) and a family-A one loads."""
    if not dt1_capable_here(files)[0]:
        pytest.skip("DT1 is not resident on this GPU for the G7 shape: auto cannot resolve to A")
    base_spec = {"cbin": files["g7"], "max_len": CERT_LEN}
    auto = {k: v for k, v in BASE.items() if k != "CARTHAGE_BPTS_ATTN"} | {"CARTHAGE_TEST_AUTO_GPU": "7.5.14"}
    certs = {}
    for fam, env in (("B", BASE), ("A", auto)):
        _, err = child(base_spec, env)
        m = re.findall(r"BPTS knobs: (\{.*\})", err)
        assert m, err[-1500:]
        vec = {**json.loads(m[-1]), "graph_limit_mib": 100}  # the post-probe vector (the last line)
        assert vec["family"] == fam, vec
        certs[fam] = tmp_path / f"cert_{fam}.json"
        certs[fam].write_text(json.dumps({"certified": [{"max_len": CERT_LEN, "knobs": vec}]}))
    bad, _ = child(base_spec, {**auto, "CARTHAGE_BPTS_CERT": str(certs["B"])})
    run = bad["runs"][0]
    assert not run["ok"] and "family" in run["err"], bad
    assert run["used"] == bad["before"], bad  # refused after the context, before the arena: nothing allocated
    ok, _ = child(base_spec, {**auto, "CARTHAGE_BPTS_CERT": str(certs["A"])})
    assert ok["runs"][0]["ok"], ok


def test_a_certificate_without_a_graph_limit_is_refused(files, tmp_path):
    """Engine review round 1 (B1): a certified entry that omits graph_limit_mib would read as 0 (no limit), so it is
    refused at init, before any allocation."""
    base_spec = {"cbin": files["g7"], "max_len": CERT_LEN}
    _, err = child(base_spec, BASE)
    m = re.search(r"BPTS knobs: (\{.*\})", err)
    assert m, err[-1500:]
    vec = json.loads(m.group(1))
    vec.pop("graph_limit_mib")
    cert = tmp_path / "cert.json"
    cert.write_text(json.dumps({"certified": [{"max_len": CERT_LEN, "knobs": vec}]}))
    bad, _ = child(base_spec, {**BASE, "CARTHAGE_BPTS_CERT": str(cert)})
    run = bad["runs"][0]
    assert not run["ok"] and "graph_limit_mib" in run["err"], bad
    assert run["used"] == bad["before"], bad


@pytest.mark.parametrize("field,value", [("family", "garbage"), ("kv", "int4")])
def test_a_certificate_with_an_unknown_string_value_is_refused(files, tmp_path, field, value):
    """Engine review round 2 (B2): an unknown family or kv value in a certified entry is refused, not ranked."""
    base_spec = {"cbin": files["g7"], "max_len": CERT_LEN}
    _, err = child(base_spec, BASE)
    m = re.search(r"BPTS knobs: (\{.*\})", err)
    assert m, err[-1500:]
    vec = {**json.loads(m.group(1)), "graph_limit_mib": 100, field: value}
    cert = tmp_path / "cert.json"
    cert.write_text(json.dumps({"certified": [{"max_len": CERT_LEN, "knobs": vec}]}))
    bad, _ = child(base_spec, {**BASE, "CARTHAGE_BPTS_CERT": str(cert)})
    run = bad["runs"][0]
    assert not run["ok"] and field in run["err"], bad
    assert run["used"] == bad["before"], bad


def test_a_nan_index_beyond_int_is_refused(files):
    """Engine review round 3 (B5): 0:2**32 wrapped to index 0 before the range check; now refused at point 1."""
    refused_named(files, "g1", {"CARTHAGE_TEST_NAN_LOGITS": f"0:{2**32}"}, "CARTHAGE_TEST_NAN_LOGITS")


def test_kvprobe_does_not_offer_family_b_on_a_shape_kv8v_refuses(files):
    """Engine review round 3 (C1): G 3 has no KV8V draft attention (init refuses it), so the probe lists no family."""
    from g208_pending import BIN
    r = subprocess.run([str(BIN), "kvprobe", files["g3"]], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-1500:]
    assert json.loads(r.stdout.strip().splitlines()[-1])["families"] == [], r.stdout
