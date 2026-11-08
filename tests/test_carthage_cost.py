"""N5 H28: tools/carthage_cost (the per-launch decode cost model on launch plans joined with captures). CPU only: the
plans and captures are on record (research/n5/cost/captures.json), the models' headers are read, nothing runs."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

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


def test_the_block_form_recovers_known_constants_and_prices_the_tail_wave():
    """d19blk (FIXES D19's bandwidth sweep): synthetic launches priced with known constants are fitted back; a tail wave
    of a few blocks streams below the shared asymptote (the sweep's 56 + 8 blocks: +9.8%), and equal bytes over equal
    blocks in flight cost the same whatever the grid."""
    p = [2.8, 187.0, 68.0]
    caps = [{"launches": []}]
    for grid, b, bits, slots in ((28, 451584, 4, 42), (152, 4902912, 4, 56), (28, 2451456, 4, 42), (2374, 140388864, 8, 56),
                                 (4, 64768, 4, 56), (64, 25362432, 4, 56), (32, 12681216, 4, 56), (280, 15482880, 4, 56)):
        f = {"grid": grid, "b": b, "bits": bits, "slots": slots}
        caps[0]["launches"].append({"algo": "gemv", "us": terms.gemv_d19blk(f, p), "_f": f})
    real = terms.gemv_features
    try:
        terms.gemv_features = lambda c, l: l["_f"]
        got = fit.fit_gemv(caps, "d19blk")
    finally:
        terms.gemv_features = real
    assert all(math.isclose(a, b, rel_tol=0.02) for a, b in zip(got, p, strict=True)), got
    # units (Codex D19blk r1 #4): one block of 1,000 bytes at 1 / R = 1 / 2 + 1 / 2 GB/s = 1 GB/s is 1 us
    assert math.isclose(terms.gemv_d19blk({"grid": 1, "slots": 1, "b": 1000, "bits": 4}, [0.0, 2.0, 2.0]), 1.0)
    with pytest.raises(ValueError, match="no block slots"):
        terms.gemv_d19blk({"grid": 1, "slots": 0, "b": 1000, "bits": 4}, p)
    one = {"bits": 4, "slots": 56}
    full = terms.gemv_d19blk(one | {"grid": 56, "b": 56e6}, p) - p[0]
    tail = terms.gemv_d19blk(one | {"grid": 64, "b": 64e6}, p) - p[0]  # the same per-block bytes, 8 more blocks
    assert tail - full > 8 / 56 * full  # the 8 tail blocks cost more than their share of a full wave
    assert math.isclose(terms.gemv_d19blk(one | {"grid": 112, "b": 9e6}, p),  # two full waves = one at twice the bytes
                        terms.gemv_d19blk(one | {"grid": 56, "b": 9e6}, p))


def test_the_gemv_fit_refuses_no_launches():
    with pytest.raises(ValueError, match="no GEMV launch"):
        fit.fit_gemv([{"launches": [{"algo": "small"}]}], "d19kb")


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


def test_a_one_point_attention_key_borrows_its_kernels_slope_and_nothing_else_does():
    """D20 (queue 46): an attention instantiation seen at one context takes its kernel's slope over the attended work and
    fits only its fixed cost; a small kernel seen at one width keeps c = 0 (another instantiation's slope moved
    add_rms_norm_quant_ilv 31 classes past 4%)."""
    def cap(pos, hidden, launches):
        return {"rows_m": 1, "sms": 14, "positions": pos, "config": {"hidden": hidden, "heads": 2, "head_dim": 4},
                "launches": launches}

    def att(kernel, us):
        return {"algo": "attention", "kernel": kernel, "regime": "a short", "base": "a", "grid": 1, "bps": 1, "us": us}

    def small(kernel, us):
        return {"algo": "small", "kernel": kernel, "regime": "s short", "base": "s", "us": us}

    # a<1> at 10 and 20 positions (n = positions x 2 x 2 x 4 = 160, 320): 1 + 0.05 n; a<2> once, at 10 (n 160): 20 us
    caps = [cap(10, 64, [att("a<1>", 9.0), small("s<1>", 2.0)]), cap(20, 128, [att("a<1>", 17.0), small("s<2>", 6.0)]),
            cap(10, 64, [att("a<2>", 20.0)])]
    f = fit.fit_small(caps)
    assert math.isclose(f[("kernel", "a<1>")][1], 0.05)  # two contexts: its own line
    a, c = f[("kernel", "a<2>")]
    slope = float(np.polyfit([160, 320, 160], [9.0, 17.0, 20.0], 1)[0])  # the context class's line over all three
    assert c > 0 and math.isclose(c, slope) and math.isclose(a, 20.0 - c * 160)  # borrowed slope, its own fixed cost
    assert f[("kernel", "s<1>")] == (2.0, 0.0) and f[("kernel", "s<2>")] == (6.0, 0.0)  # no borrowing
    assert f[("base", "s")][1] > 0  # although the kernel level has a slope


def test_held_out_validation_stays_inside_its_recorded_error():
    """D19's progress guard [measured, research/n5/results/carthage_cost_shape.json]: every one-row capture predicted with
    its whole shape (all quantisation variants) left out, worst token 2.20% over the predicted part (45 captures, queue 46
    in; d19blk, was 3.71% with d19kb), the least coverage 0.465 (the 0.6B at 4,096: its as1 and rope_kv_norm run on no other shape, FIXES D20); a
    change that loses accuracy fails here. The target (<= 1-2% per token) is FIXES D19's."""
    rep = fit.validate([data.rows(c) for c in data.captures()], "shape")
    errors = [r["token_error"] for r in rep["captures"].values()]
    assert all(math.isfinite(e) and abs(e) <= 0.0221 for e in errors), errors  # a NaN fails too (Codex cc r1 #3)
    assert all(r["coverage"] >= 0.46 for r in rep["captures"].values())
    assert len(rep["out_of_scope"]) == sum(c["rows"] > 1 for c in data.captures())  # M > 1: reported, not dropped


def test_the_multi_row_stage_stays_inside_its_recorded_error():
    """D20's M > 1 stage [measured, research/n5/results/carthage_cost_rows.json]: each of the 15 multi-row captures (2-16
    rows) predicted from the other shapes' multi-row captures on its own constants: mean 4.48%, worst 9.86% (the 8-row
    passes: MM = 8 FULL, the last graph size). Without the row terms they missed -10 .. -68%."""
    rep = fit.validate_rows([data.rows(c) for c in data.captures()])
    errors = [r["token_error"] for r in rep["captures"].values()]
    assert len(errors) == sum(c["rows"] > 1 for c in data.captures()) >= 15
    assert all(math.isfinite(e) and abs(e) <= 0.0995 for e in errors), errors
    assert sum(abs(e) for e in errors) / len(errors) <= 0.046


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


def test_a_spec_predicts_as_its_capture_does(tmp_path):
    """carthage_cost predict prices a capture from its plan alone: a manifest capture given as a spec (its context
    shifted by the table's excluded tokens, so the median position is the same) predicts the token fit.predict gives
    the joined capture, and planned() is rows() without the measured fields."""
    c = next(c for c in data.captures() if c["capture"] == "q39/0.5b_def_128")
    r = data.rows(c)
    cap = json.loads(Path(f"{data.prefix(c)}.launches.json").read_text())
    spec = c | {"context": c["context"] + cap["tokens_excluded"], "tokens": cap["tokens"]}
    f = {"form": "d19kb", "gemv": [2.6, 185.0, 15.0, 0.5], "small": fit.fit_small([r]), "gap": 0.2}
    got = fit.predict_specs(f, [spec])["specs"][c["capture"]]
    want = sum(t for _, t, _ in fit.predict(r, f)) + f["gap"] * len(r["launches"])
    assert got["unpredicted"] == [] and math.isclose(got["token_us"], want, rel_tol=1e-12)
    assert got["positions"] == r["positions"]
    plain = data.planned(spec, json.loads(Path(f"{data.prefix(c)}.plan.json").read_text()), r["positions"])
    assert plain["launches"] == [{k: v for k, v in x.items() if k not in ("us", "spread", "gap")} for x in r["launches"]]


def test_a_spec_with_an_unseen_kernel_is_unpredicted():
    """A launch whose kernel the fit never saw leaves the token None and names the kernel (refused, never guessed)."""
    c = next(c for c in data.captures() if c["capture"] == "q39/0.5b_def_128")
    r = data.rows(c)
    small = {k: v for k, v in fit.fit_small([r]).items() if "rope_kv" not in k[1]}
    got = fit.predict_specs({"form": "d19kb", "gemv": [2.6, 185.0, 15.0, 0.5], "small": small, "gap": 0.2},
                            [c | {"tokens": 128}])["specs"][c["capture"]]
    assert got["token_us"] is None and got["unpredicted"] == ["rope_kv_kv1_kernel"]
