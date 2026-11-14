"""N5 G196: the DT1F schedule rule. native/dt1_rule.h (via build/test_dt1_rule, host only) equals tools/dt1_rule.py bit
for bit on the GTX 1650 and on synthetic hardware; the GTX 1650 schedules are frozen (a change of the rule or its
coefficients changes attention numerics and must show up here); every schedule is a legal launch."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/test_dt1_rule"
sys.path.insert(0, str(ROOT / "tools"))
import dt1_rule  # noqa: E402

GTX1650 = (14, 6001000, 128, (2, 1, 1, 1, 1, 1))  # 192.032 GB/s
SHAPES = [(12, 2), (14, 2), (16, 2), (16, 4), (16, 8), (28, 4), (32, 8), (32, 32), (24, 8), (40, 8), (8, 8), (64, 8)]
HW = [GTX1650, (40, 7000000, 256, (2, 2, 1, 1, 1, 1)), (80, 1215000, 5120, (2, 2, 2, 1, 1, 1)), (28, 6001000, 128, (1, 1, 1, 1, 1, 1))]


def cxx(sms, khz, bus, bps, h, kvh):
    assert EXE.exists(), f"missing {EXE}"  # fail, not skip
    r = subprocess.run([str(EXE), str(sms), str(khz), str(bus), ",".join(map(str, bps)), str(h), str(kvh)], capture_output=True,
                       text=True, timeout=60, check=True)
    return json.loads(r.stdout)


def py(sms, khz, bus, bps, h, kvh):
    return dt1_rule.schedule(sms, khz, bus, dict(zip(dt1_rule.GBS, bps, strict=True)), h, kvh)


@pytest.mark.parametrize("hw", HW)
@pytest.mark.parametrize("shape", SHAPES)
def test_cxx_equals_the_reference(hw, shape):
    a, b = cxx(*hw, *shape), py(*hw, *shape)
    if b is not None:
        b = {**b, "objective": float(repr(b["objective"]))}
    assert a == b


# research/n5/results/g196_sweep: scored on the measurements (plan 2026-11-09_dynamic_selection.md, G196)
FROZEN = {(12, 2): (2, 2, 5, 1722, 7), (14, 2): (1, 1, 1, 304, 7), (16, 2): (2, 1, 1, 861, 7), (16, 4): (2, 1, 1, 512, 3),
          (16, 8): (2, 1, 1, 2048, 3), (28, 4): (7, 3, 1, 4871, 7), (32, 8): (4, 1, 1, 1218, 3)}


@pytest.mark.parametrize("shape", sorted(FROZEN))
def test_gtx1650_schedules_are_frozen(shape):
    s = cxx(*GTX1650, *shape)
    assert (s["gb_short"], s["parts_short"], s["tpp_short"], s["switch"], s["parts_long"]) == FROZEN[shape]


@pytest.mark.parametrize("shape", [(32, 32), (8, 8), (24, 8), (40, 8), (16, 3), (0, 1), (16, 0)])
def test_not_eligible(shape):  # MHA (G 1: the production kernel measured faster), G 3 / 5 not compiled (G199), bad shapes
    assert cxx(*GTX1650, *shape) is None


@pytest.mark.parametrize("hw", HW)
@pytest.mark.parametrize("shape", [s for s in SHAPES if s not in ((32, 32), (8, 8), (24, 8), (40, 8))])
def test_every_schedule_is_a_legal_launch(hw, shape):
    s = cxx(*hw, *shape)
    g = shape[0] // shape[1]
    assert s["gb_short"] in dt1_rule.GBS and g % s["gb_short"] == 0
    assert 1 <= s["parts_short"] <= dt1_rule.MAX_P and 1 <= s["tpp_short"] <= dt1_rule.MAX_TPP
    assert 1 <= s["parts_long"] <= dt1_rule.MAX_P and (s["switch"] == 0 or s["switch"] in dt1_rule.GRID)


def test_occupancy_zero_for_the_group_is_not_eligible():
    assert cxx(14, 6001000, 128, (2, 1, 1, 1, 0, 1), 28, 4) is None


@pytest.mark.parametrize("bad", ["1,2", "a,1,1,1,1,1", "1,1,1,1,1,1,1"])
def test_cli_refuses_bad_occupancy(bad):
    r = subprocess.run([str(EXE), "14", "6001000", "128", bad, "12", "2"], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2


def brute_force(sms, khz, bus, bps, h, kvh):
    """Every (short, switch, long) of the reduced space, its objective summed directly (independent of the reference's
    per-switch decomposition)."""
    g = h // kvh
    bps_of: dict[int, int] = dict(zip(dt1_rule.GBS, bps, strict=True))
    gbs = [x for x in dt1_rule.GBS if x <= g and g % x == 0 and bps_of[x] >= 1]
    peak = 2.0 * khz * bus / 8.0 / 1000.0
    T = dt1_rule.GRID
    wt = [float(T[0])] + [float(T[i] - T[i - 1]) for i in range(1, len(T))]
    cost = {(gb, p): [dt1_rule.launch_us(sms, peak, bps_of[gb], kvh, g, t, gb, p) for t in T] for gb in gbs
            for p in range(1, dt1_rule.MAX_P + 1)}
    acc, cb = 0.0, []
    for j in range(len(T)):
        acc += wt[j] * min(v[j] for v in cost.values())
        cb.append(acc)
    best = None
    for gb in gbs:
        for pm in range(1, dt1_rule.MAX_P + 1):
            for tpp in range(1, dt1_rule.MAX_TPP + 1):
                for i in range(len(T) + 1):
                    for pl in range(1, dt1_rule.MAX_P + 1):
                        x, a = [], 0.0
                        for j, t in enumerate(T):
                            a += wt[j] * (cost[(gb, dt1_rule.short_parts(pm, tpp, t))][j] if j < i else cost[(g, pl)][j])
                            x.append(a)
                        v = sum(xx / c for xx, c in zip(x, cb, strict=True)) / len(T)
                        if best is None or v < best:
                            best = v
    return best


@pytest.mark.parametrize("shape", [(12, 2), (16, 2), (28, 4), (32, 8)])
def test_the_decomposed_search_finds_the_global_minimum(monkeypatch, shape):  # Codex G196 #4
    monkeypatch.setattr(dt1_rule, "MAX_P", 6)
    monkeypatch.setattr(dt1_rule, "MAX_TPP", 4)
    s = py(*GTX1650, *shape)
    assert s is not None
    assert s["objective"] == pytest.approx(brute_force(*GTX1650, *shape), rel=1e-12)


def test_huge_block_counts_do_not_overflow():  # Codex G196 #2: bps x SMs past 2^31
    hw = (1 << 30, 1, 8, (1, 2, 1, 1, 1, 1))
    assert cxx(*hw, 2, 1) == py(*hw, 2, 1)


def test_the_grid_literal_is_the_quarter_octave_grid():
    assert dt1_rule.GRID == tuple(int(round(64 * 2 ** (k / 4))) for k in range(4, 37))
    assert f"return {{{', '.join(map(str, dt1_rule.GRID))}}};" in (ROOT / "native/dt1_rule.h").read_text()
