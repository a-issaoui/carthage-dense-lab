"""bench/baselines/tier_claims.py: the gate is applied to unrounded CIs (CPU only)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench/baselines"))
import tier_claims as tc  # noqa: E402


def test_a_lower_ci_just_below_the_threshold_fails_although_it_rounds_to_it():
    ppl = (-0.01, [-0.02, 0.004])
    assert not tc.claim("c", "l", ppl, (0.5, [-3.04, 4.0], 619), (0.0, [-4.0, 4.0], 500))["gsm_pass"]
    r = tc.claim("c", "l", ppl, (0.5, [-3.0, 4.0], 619), (0.0, [-4.0, 4.0], 500))
    assert r["gsm_pass"] and r["claimed"]


def test_the_perplexity_rule_is_the_upper_ci_bound():
    gsm = (1.0, [-2.0, 4.0], 619)
    assert not tc.claim("c", "l", (0.0, [-0.01, 0.0051]), gsm, gsm)["claimed"]
    assert tc.claim("c", "l", (0.0, [-0.01, 0.005]), gsm, gsm)["claimed"]
