"""Every decode-GEMV instantiation the engine can select vs a defined-order CPU reference (ROADMAP V7; ported from
gpu:tests/test_gemv_nc_exact.py, which native/test_gemv_ref.cu cites). Not ported: the CUPTI launch-coverage test
(needs gpu:build/libcutrace.so). Inputs missing is a failure (ROADMAP rule 8). GPU: run under the measuring lock."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from release_gate import sass_hashes  # noqa: E402

EXE = ROOT / "build/carthage-native"
REF = ROOT / "build/test_gemv_ref"
MODEL = ROOT / "models/cbin/qwen3-0.6b-gptq-w4.cbin"  # GPTQ: zero-point offsets, the path that hid the NC=1 bug
ITEMS = ROOT / "data/wikitext2-test-32x128.llscore"
# {} = CARTHAGE_GEMV=2 (the default); 1 = the legacy 1-column qgemv_kernel
# CARTHAGE_GEMV_PF=d with CARTHAGE_GEMV_PF_FORCE=1: the depth-d prefetching kernel on every eligible one-row NC = 1 GEMV (G164)
GEMV_SETTINGS = [{}, {"CARTHAGE_GEMV_NC1": "0"}, {"CARTHAGE_GEMV": "4"}, {"CARTHAGE_GEMV": "4", "CARTHAGE_GEMV_NC1": "0"},
                 {"CARTHAGE_GEMV": "1"}] + [{"CARTHAGE_GEMV_PF": d, "CARTHAGE_GEMV_PF_FORCE": "1"} for d in "123"]  # G164 / E69
# G191: the KS 4 one-row kernels on every eligible launch, plain and at each PF depth
GEMV_SETTINGS += [{"CARTHAGE_KTUNE_FORCE_KS": "4", "CARTHAGE_GEMV_PF": "0"}] + [
    {"CARTHAGE_KTUNE_FORCE_KS": "4", "CARTHAGE_GEMV_PF": d, "CARTHAGE_GEMV_PF_FORCE": "1"} for d in "123"]
# N5 G202: the 5-7-row band's load-time candidates forced on every eligible launch (the clamped form, NC 4)
GEMV_SETTINGS += [{"CARTHAGE_GEMV_M8": "clamp"}, {"CARTHAGE_GEMV_M8": "nc4"}]
F2_FAMILIES = ("add_rms_norm_quant_kernel", "silu_mul_quant_kernel", "rope_kv_norm_kernel")
F2_BASE = ("10add_kernel", "15silu_mul_kernel", "14rope_kv_kernel", "15rms_norm_kernel")


@pytest.fixture(autouse=True)
def _inputs():  # ROADMAP rule 8: fail, not skip
    missing = [str(p) for p in (EXE, REF, MODEL, ITEMS) if not p.exists()]
    assert not missing, f"missing: {missing}"


def clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    return {**env, **extra}


def ref(**extra):
    return subprocess.run([str(REF)], env=clean_env(**extra), capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("extra", GEMV_SETTINGS, ids=lambda e: ",".join(f"{k}={v}" for k, v in e.items()) or "default")
def test_gemv_matches_defined_order_reference(extra):
    """Reference-based, not snapshot-based: a toolchain that re-contracted every instantiation the same way still fails."""
    r = ref(**extra)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-500:]


def test_quantizer_instantiations_identical():
    runs = {q: ref(**({"CARTHAGE_QUANT": q} if q else {})) for q in ("", "row")}
    assert all(r.returncode == 0 for r in runs.values()), {q: r.stdout[-1000:] for q, r in runs.items()}
    hashes = {q: [l for l in r.stdout.split("\n") if l.startswith("quantizer hash")] for q, r in runs.items()}
    assert hashes[""] and hashes[""] == hashes["row"], hashes


def test_fused_kernels_tested_as_compiled():
    """One source can compile differently per binary: every fused (F2) instantiation in the engine, and the unfused
    kernels it was compared with, must have the SASS of the reference binary that tested it."""
    eng, rb = sass_hashes(EXE), sass_hashes(REF)
    f2 = [k for k in eng if any(f in k for f in F2_FAMILIES)]
    base = [k for k in eng if any(n in k for n in F2_BASE)]
    assert len(f2) == 5 and len(base) == 4, (f2, base)
    assert all(rb.get(k) == eng[k] for k in f2 + base), [k for k in f2 + base if rb.get(k) != eng[k]]


def test_nc1_matches_nc2_on_an_offset_model(tmp_path):
    """The 32-column GEMV (NC=1) gives the bytes of the 64-column one on a model with zero-point offsets (left to the
    compiler, the two once contracted sc*isum + of*as in opposite orders; offset-free models hid it)."""
    out = {}
    for nc1 in ("1", "0"):
        o = tmp_path / f"nc1_{nc1}.out"
        r = subprocess.run([str(EXE), "llscore", str(MODEL), str(ITEMS), str(o)],
                           env=clean_env(CARTHAGE_MAX_LEN="512", CARTHAGE_GEMV_NC1=nc1), capture_output=True, text=True,
                           timeout=900)
        assert r.returncode == 0, r.stderr[-1000:]
        out[nc1] = o.read_bytes()
    assert out["1"] and out["1"] == out["0"]


SPEC = r"""
import sys
sys.path.insert(0, sys.argv[1])
from runtime import native_dense
e = native_dense.NativeDense(sys.argv[2], max_len=2048)
ids = [1000 + (i * 7919) % 50000 for i in range(200)] * 3   # repeats: the lookup proposer drafts, verify runs 2-8 rows
# (measured 2026-11-09: 48 tokens in ~72 ms decode = ~1.5 ms / token vs ~6.4 one-row: multi-row verify dominates)
toks = []
n, st = e.stream(ids, 48, lookup=-8, on_token=lambda t: toks.append(t) or True)
print(toks)
e.close()
"""


def test_the_5_to_7_row_forms_give_the_same_tokens():  # N5 G202: a verify-heavy stream, every band form
    model = ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"
    assert model.exists(), f"missing {model}"
    out = {}
    for form in ("rule", "clamp", "nc4"):
        r = subprocess.run([sys.executable, "-c", SPEC, str(ROOT), str(model)],
                           env=clean_env(CARTHAGE_GEMV_M8=form), capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-1500:]
        out[form] = r.stdout.strip().splitlines()[-1]
    assert out["rule"] and out["rule"] == out["clamp"] == out["nc4"], out


@pytest.mark.parametrize("bits", ["4", "8"])
def test_the_5_to_7_row_forms_give_the_same_bytes(bits):  # N5 G202, Codex #2: raw output bytes, random inputs
    hashes = {}
    for form in ("rule", "clamp", "nc4"):
        for m in ("5", "6", "7"):
            r = subprocess.run([str(REF), "bench", bits, "64", m], env=clean_env(CARTHAGE_GEMV_M8=form,
                               CARTHAGE_GEMV_AUTOTUNE="off"), capture_output=True, text=True, timeout=600)
            assert r.returncode == 0, r.stderr[-500:]
            for b, mm, n, k, h in re.findall(r"bits (\d) M (\d+) N\s+(\d+) K\s+(\d+)\s+[\d.]+ us  hash (\w+)", r.stdout):
                hashes.setdefault((b, mm, n, k), {})[form] = h
    assert len(hashes) == 39 and all(len(set(v.values())) == 1 and len(v) == 3 for v in hashes.values()), hashes
