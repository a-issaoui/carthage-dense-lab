"""N5 H28: tools/carthage_cost (the per-launch decode cost model on launch plans joined with captures). CPU only: the
plans and captures are on record (research/n5/cost/captures.json), the models' headers are read, nothing runs."""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from carthage_cost import data, fit, terms  # noqa: E402


def test_every_capture_joins_its_plan():
    """Each capture's launches are its plan's, slot by slot (plan_vs_capture's diff), and every launch has a term."""
    for c in data.captures():
        r = data.rows(c)
        assert r["launches"] and all(l["algo"] in ("gemv", "attention", "small") for l in r["launches"]), c["capture"]
        assert all(l["bytes"] > 0 for l in r["launches"] if l["algo"] == "gemv"), c["capture"]


def test_gemv_shape_reads_bits_groups_and_k_slices():
    cap = data.rows(next(c for c in data.captures() if c["capture"] == "q39/0.5b_def_128"))
    o = next(l for l in cap["launches"] if l["op"] == "o" and l["layer"] == 0)
    assert terms.gemv_shape(cap, o) == {"bits": 4, "ngroups": 14, "ks": 8}  # K 896 in groups of 64, 8 k-slice warps
    head = next(l for l in cap["launches"] if l["algo"] == "gemv" and l["layer"] < 0)
    assert terms.gemv_shape(cap, head)["bits"] == 8  # the head is W8


def test_the_fit_recovers_known_constants():
    """Synthetic launches priced by d19kb with known constants: the fit finds them (the loss is well posed)."""
    p = [2.9, 180.0, 22.0, 0.3]
    caps = [{"launches": []}]
    for grid, b, bits, ng in ((28, 451584, 4, 14), (152, 4902912, 4, 14), (28, 2451456, 4, 76), (2374, 140388864, 8, 14),
                              (4, 64768, 4, 14), (64, 1572864, 8, 12), (112, 9437184, 4, 24), (14, 786432, 8, 48)):
        f = {"grid": grid, "b": b, "bits": bits, "ngroups": ng, "ks": 8, "sms": 14}
        caps[0]["launches"].append({"algo": "gemv", "us": terms.gemv_d19kb(f, p), "_f": f})
    real = terms.gemv_features
    try:
        terms.gemv_features = lambda c, l: l["_f"]
        got = fit.fit_gemv(caps, "d19kb")
    finally:
        terms.gemv_features = real
    assert all(math.isclose(a, b, rel_tol=0.02) for a, b in zip(got, p, strict=True)), got


def test_small_kernels_fall_back_by_level_and_never_guess():
    cap = {"rows_m": 1, "sms": 14, "config": {"hidden": 896}, "launches": [
        {"algo": "small", "kernel": "k<1>", "regime": "k short", "base": "k", "us": 2.0},
        {"algo": "small", "kernel": "k<2>", "regime": "k long", "base": "k", "us": 4.0}]}
    f = {"form": "d19kb", "gemv": [0, 0, 0, 0], "small": fit.fit_small([cap]), "gap": 0.0}
    seen = {"algo": "small", "kernel": "k<1>", "regime": "k short", "base": "k", "us": 0}
    regime = {"algo": "small", "kernel": "k<3>", "regime": "k long", "base": "k", "us": 0}
    base = {"algo": "small", "kernel": "k<4>", "regime": "k mid", "base": "k", "us": 0}
    unseen = {"algo": "small", "kernel": "u<1>", "regime": "u short", "base": "u", "us": 0}
    got = fit.predict({**cap, "launches": [seen, regime, base, unseen]}, f)
    assert [(t, lv) for _, t, lv in got] == [(2.0, "kernel"), (4.0, "regime"), (3.0, "base"), (None, None)]


def test_held_out_validation_stays_inside_its_recorded_error():
    """D19's progress guard [measured, research/n5/results/carthage_cost_shape.json]: every one-row capture predicted with
    its whole shape (all quantisation variants) left out, worst token 3.85% over the predicted part; a change that loses
    accuracy fails here. The target (<= 1-2% per token) is FIXES D19's."""
    rep = fit.validate([data.rows(c) for c in data.captures()], "shape")
    errors = [r["token_error"] for r in rep["captures"].values()]
    assert all(math.isfinite(e) and abs(e) <= 0.0386 for e in errors), errors  # a NaN fails too (Codex cc r1 #3)
    assert all(r["coverage"] > 0.5 for r in rep["captures"].values())
    assert len(rep["out_of_scope"]) == sum(c["rows"] > 1 for c in data.captures())  # M > 1: reported, not dropped


def test_plans_drop_every_inherited_knob(monkeypatch):
    """Codex cc r2 #3: an ambient CARTHAGE_* knob the capture does not name must not reach its plan."""
    from carthage_cost import plans
    seen = {}

    class R:
        returncode, stdout, stderr = 0, "{}", ""

    def run(cmd, env, **kw):
        seen.update(env)
        return R()
    monkeypatch.setenv("CARTHAGE_KV8V", "0")
    monkeypatch.setenv("CARTHAGE_GPU_LOCK_HELD", "1")
    monkeypatch.setattr(plans.subprocess, "run", run)
    plans.plan({"capture": "x", "model": "m", "env": {"CARTHAGE_GEMV_PF": "0"}, "rows": 1, "long": False})
    assert "CARTHAGE_KV8V" not in seen and seen["CARTHAGE_GEMV_PF"] == "0" and seen["CARTHAGE_GPU_LOCK_HELD"] == "1"
