"""N5 H28 / E75: tools/plan_vs_capture.py compares slot by slot (base name, grid, block, registers in allocation units)
and reports exact register differences, flagging any that is not a round-up."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import plan_vs_capture as pvc  # noqa: E402


def plan(*ks):
    return {"launches": [{"kernel": f"void {k}<4, 1>(int const*)", "grid": [g, 1, 1], "block": [32, 8, 1], "regs": r}
                         for k, g, r in ks]}


def cap(*ks):
    return {"slots": [{"kernel": f"{k}<", "grid": g, "block": 256, "regs": r} for k, g, r in ks]}


def test_equal_launches_and_allocation_units():
    assert pvc.diff(plan(("a", 28, 80), ("b", 1, 14)), cap(("a", 28, 80), ("b", 1, 16))) == []  # 14 -> 16: one unit
    assert pvc.exact_regs(plan(("b", 1, 14)), cap(("b", 1, 16))) == {"differ": [["b", 14, 16]], "all_round_up": True,
                                                                    "at_or_above_16": 0}
    assert pvc.exact_regs(plan(("c", 1, 19)), cap(("c", 1, 24)))["at_or_above_16"] == 1


def test_differences_are_reported():
    assert pvc.diff(plan(("a", 28, 80)), cap(("a", 32, 80))) == ["slot 0: plan ('a', 28, 256, 10) != capture ('a', 32, 256, 10)"]
    assert pvc.diff(plan(("a", 28, 80), ("b", 1, 8)), cap(("a", 28, 80))) == ["plan 2 launches, capture 1"]
    assert not pvc.exact_regs(plan(("b", 1, 14)), cap(("b", 1, 24)))["all_round_up"]  # two units: not a rounding


def test_dimensions_compare_when_the_capture_has_them():
    p = plan(("a", 8, 80))
    p["launches"][0]["grid"] = [2, 4, 1]
    c = {"slots": [{"kernel": "a<", "grid": [4, 2, 1], "block": [32, 8, 1], "regs": 80}]}
    assert pvc.diff(p, c) != []  # Codex: equal sizes, different dimensions
    c["slots"][0]["grid"] = [2, 4, 1]
    assert pvc.diff(p, c) == []
