"""N5 G208 stage 1, tests first: the host-only pieces (build/test_kv_layout, native/test_kv_layout.cpp; CPU only).
- KvLayout (design D.1, amendment 7, R3 row C3): explicit size_t offsets, the overflow / D / N refusals, slot_s ==
  slot_kv / 32.
- dt1_parts (design C.5, FIXES G231): one DT1 part rule; both engines call it (source check below).
- score_row (FIXES G236): one row-NLL helper; ppl, ppllong and specplain's finite check use it, ppl no longer carries
  its own copy of the arithmetic (FIXES H: one implementation)."""
import re
import subprocess

import pytest

from g208_pending import ROOT, pending, require, require_feature

EXE = ROOT / "build/test_kv_layout"


def section(name, header):
    require(header)  # G208Pending until stage 1 adds the header
    assert EXE.exists(), f"missing {EXE} (make build/test_kv_layout)"  # fail, not skip (ROADMAP V7)
    r = subprocess.run([str(EXE), name], capture_output=True, text=True, timeout=60)
    if r.returncode == 3 and "NOT IMPLEMENTED" in r.stdout:  # a stale binary built before the header existed
        raise AssertionError(f"build/test_kv_layout predates {header}: rebuild it")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert f"PASS {name}" in r.stdout


@pending
def test_kv_layout_offsets_and_refusals():
    section("layout", "native/kv_layout.h")


@pending
def test_dt1_parts_rule():
    section("parts", "native/dt1_parts.h")


@pending
def test_score_row_refuses_non_finite_logits():
    section("score", "native/bpts_score.h")


@pending
def test_both_engines_call_the_one_dt1_part_rule():
    """G231: the dense engine's inline rule (native/engine_load.cu) is replaced by the shared function, which the 7B
    calls too; no second copy of the formula remains in either engine."""
    require_feature(("native/dt1_parts.h", ""), ("native/engine_load.cu", "dt1_parts("), ("native/engine_bpts.cu", "dt1_parts("))
    dense = (ROOT / "native/engine_load.cu").read_text()
    assert "sms / (2 * cfg_.kv_heads)" not in dense, "the inline PS formula is still in engine_load.cu"


@pending
def test_quality_modes_share_the_row_scorer():
    """G236: ppl, ppllong and specplain each reach score_row (or its finite check); ppl's private exp loop is gone."""
    require("native/bpts_score.h")  # the feature; once it exists, every check below is a plain assertion
    src = (ROOT / "native/bpts_main.cpp").read_text()
    assert "bpts_score.h" in src, "native/bpts_main.cpp does not include bpts_score.h"
    blocks = {}
    for mode in ("ppl", "ppllong", "specplain"):
        m = re.search(r'!strcmp\(argv\[1\], "' + mode + r'"\)\)(.*?)\n        if \(argc', src, re.S)
        assert m, f"mode {mode} not found"
        blocks[mode] = m.group(1)
    private = [mode for mode, body in blocks.items() if "score_row" not in body and "check_finite" not in body]
    assert not private, f"modes {private} do not use the shared scorer"
    assert "std::exp(l[0] - mx)" not in blocks["ppl"], "ppl keeps its own copy of the NLL arithmetic (FIXES H)"


def test_the_host_test_builds_without_the_new_headers():
    """The guarded sections keep `make tests` (and the lint of native/*.cpp) green before stage 1 lands."""
    assert EXE.exists(), f"missing {EXE} (make build/test_kv_layout)"
    for name in ("layout", "parts", "score"):
        r = subprocess.run([str(EXE), name], capture_output=True, text=True, timeout=60)
        header = {"layout": "kv_layout.h", "parts": "dt1_parts.h", "score": "bpts_score.h"}[name]
        if (ROOT / "native" / header).exists():
            assert r.returncode == 0, r.stdout
        else:
            assert r.returncode == 3 and "NOT IMPLEMENTED" in r.stdout, r.stdout


@pytest.mark.parametrize("name", ["layout", "parts", "score"])
def test_unknown_section_is_refused(name):
    assert EXE.exists(), f"missing {EXE}"
    r = subprocess.run([str(EXE), name + "x"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2


@pending
def test_one_implementation_of_the_kv1_helpers():
    """Design C.2 / L.3-L.4 (FIXES H): kv1_dim (the inverse KV1 index) and the kv_load / kv8_load row loaders live in
    kernels/carthage_kv8.cuh, used by DT1, PA2, decode_attention and the draft variants; the private copies go."""
    require_feature(*(("kernels/carthage_kv8.cuh", n) for n in ("kv1_dim(", "kv8_load", "kv_load")))
    attn = (ROOT / "kernels/carthage_attention.cu").read_text()
    assert not re.search(r"__device__[^;{]*\bkv8?_load\s*\(", attn), "a loader is still defined in carthage_attention.cu"
    tiled = (ROOT / "kernels/carthage_decode_tiled.cu").read_text()
    assert not re.search(r"\bdt_dim\s*\(int", tiled), "dt_dim still has its own definition"
    flash = (ROOT / "kernels/carthage_prefill_flash.cu").read_text()
    assert "(je % EPL) * 32 + je / EPL" not in flash, "PA2 keeps its inline inverse"


@pytest.mark.parametrize("stage", [False, True])
def test_gates_are_pending_only_before_the_stage_lands(monkeypatch, stage):
    """The gate rule (round 5 sweep): a missing feature is G208Pending only while CARTHAGE_BPTS_KV is absent; once the
    stage marker is in, every gate (require, require_feature, a wholly absent feature) is a hard AssertionError."""
    import g208_pending as g
    monkeypatch.setattr(g, "stage_in", lambda: stage)
    gates = [lambda: g.require("native/no_such_file.h"), lambda: g.require("Makefile", "no such needle 208"),
             lambda: g.require_feature(("native/no_such_file.h", ""), ("Makefile", "no such needle 208"))]
    for gate in gates:
        with pytest.raises(AssertionError) as e:
            gate()
        assert isinstance(e.value, g.G208Pending) == (not stage), (stage, e.value)
    with pytest.raises(AssertionError) as e:  # a partial feature is a hard failure either way
        g.require_feature(("Makefile", ""), ("native/no_such_file.h", ""))
    assert not isinstance(e.value, g.G208Pending)
