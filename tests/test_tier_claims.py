"""bench/baselines/tier_claims.py and score_llamacpp.py: the gate on unrounded CIs, the unclipped NLL (CPU only)."""
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench/baselines"))
import score_llamacpp as sl  # noqa: E402
import tier_claims as tc  # noqa: E402


def test_a_lower_ci_just_below_the_threshold_fails_although_it_rounds_to_it():
    ppl = (-0.01, [-0.02, 0.004])
    assert not tc.claim("c", "l", ppl, (0.5, [-3.04, 4.0], 619), (0.0, [-4.0, 4.0], 500), ppl)["gsm_pass"]
    r = tc.claim("c", "l", ppl, (0.5, [-3.0, 4.0], 619), (0.0, [-4.0, 4.0], 500), ppl)
    assert r["gsm_pass"] and r["status"] == "claimed"


def test_the_perplexity_rule_is_the_upper_ci_bound():
    gsm, ok = (1.0, [-2.0, 4.0], 619), (0.0, [-0.01, 0.005])
    assert tc.claim("c", "l", (0.0, [-0.01, 0.0051]), gsm, gsm, ok)["status"] == "not claimed"
    assert tc.claim("c", "l", ok, gsm, gsm, ok)["status"] == "claimed"


def test_a_pass_only_with_the_unclipped_nll_is_provisional():
    gsm = (1.0, [-2.0, 4.0], 619)
    r = tc.claim("c", "l", (-0.011, [-0.024, 0.002]), gsm, gsm, (-0.003, [-0.016, 0.010]))
    assert r["ppl_pass"] and not r["ppl_pass_clipped"] and r["status"] == "provisional"


def test_running_estimates_give_the_per_chunk_nll():
    nll = [2.0, 3.0, 2.5]
    log = "perplexity: calculating\n" + "".join(
        f"[{k}]{math.exp(sum(nll[:k]) / k):.4f}," for k in range(1, 4)) + "\nFinal estimate: PPL = 1.0\n"
    assert sl.running_chunk_nll(log, 3) == pytest.approx(nll, abs=1e-3)
    with pytest.raises(SystemExit, match="expected chunks 1..4"):
        sl.running_chunk_nll(log, 4)
