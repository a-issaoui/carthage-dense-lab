"""ROADMAP A2 (structural gate): every certified dense family's engine graph against transformers on W8-exact tiny
fixtures - full forward, chunked prefill and token-by-token decode - within twice transformers' own fp16 noise floor,
and every planted wiring bug detected (tools/a2_oracle.py). GPU: run under the measuring lock."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import a2_oracle as A  # noqa: E402



@pytest.mark.parametrize("family", list(A.FAMILIES))
def test_family_matches_transformers(family):
    assert torch.cuda.is_available(), "A2 needs the GPU (ROADMAP rule 8: fail, never skip)"
    r = A.check(family)
    assert r["pass"], r


@pytest.mark.parametrize("family,bug", [(f, b) for b, fams in A.PLANTED_ON.items() for f in fams])
def test_planted_bug_is_detected(family, bug):
    r = A.check(family, bug)
    assert any(p["nerr"] > p["bound"] for p in r["paths"].values()), r  # the numeric bound itself catches it


def test_a_measured_blind_spot_stays_documented():
    # the activation variant is invisible to the structural bound (measured); its guard is an elementwise kernel test
    assert "gelu_tanh" in A.BLIND_SPOTS and "gelu_tanh" not in A.PLANTED_ON
