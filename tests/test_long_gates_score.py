"""research/n1/long_gates.py's needle scoring (N5 G46): the gate is strict; a digit-grouped answer is counted only in
the separate normalised score. CPU only."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("long_gates", ROOT / "research/n1/long_gates.py")
assert _spec and _spec.loader
long_gates = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(long_gates)


@pytest.mark.parametrize("text,strict,normalised", [
    (" 70,000.", False, True),   # the 3B's answer in queue 05 / 13: a miss for the gate
    (" 70 000 ", False, True),
    (" 70000. Remember", True, True),
    (" 7,0000", False, False),   # not a thousands grouping
    (" 71237.", False, False),
])
def test_needle_scores(text, strict, normalised):
    assert ("70000" in text) == strict
    assert ("70000" in long_gates.normalise_number(text)) == normalised
