"""Minimal V5: tools/soak.py verdicts on synthetic runs (GPU-free) and the fingerprint's fields."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import soak  # noqa: E402


def rows(n=60, rate=lambda i: 200.0, vram=lambda i: 900, noise=1.0, seed=1):
    rng = random.Random(seed)
    return [{"tok_s": rate(i) + rng.gauss(0, noise), "vram_mib": vram(i), "latency_s": 0.7, "temp_c": 60,
             "sm_mhz": 1785, "throttle": "0x0"} for i in range(n)]


def test_a_steady_run_passes():
    r = soak.analyze_rows(rows())
    assert r["verdict"] == "PASS" and r["why"] == [] and 0.98 < r["R_last_over_first"] < 1.02


def test_a_slowing_run_fails():
    r = soak.analyze_rows(rows(rate=lambda i: 200.0 - 0.5 * i))  # -15% by the end
    assert r["verdict"] == "FAIL" and "slows down" in r["why"][0]


def test_vram_growth_after_warm_up_fails_but_warm_up_does_not():
    assert soak.analyze_rows(rows(vram=lambda i: 900 if i > 3 else 800))["verdict"] == "PASS"
    r = soak.analyze_rows(rows(vram=lambda i: 900 + (i > 40)))
    assert r["verdict"] == "FAIL" and "VRAM grew 1 MiB" in r["why"][0]


def test_vram_over_the_cap_fails():
    r = soak.analyze_rows(rows(vram=lambda i: 3401))
    assert r["verdict"] == "FAIL" and any("cap" in w for w in r["why"])


def test_too_few_generations_fail():
    assert soak.analyze_rows(rows(n=24))["verdict"] == "FAIL"


def test_fingerprint_names_what_timing_depends_on():
    fp = soak.fingerprint()
    assert {"gpu", "driver", "nvcc", "kernel", "cpu", "tuned", "epp", "thermal_mode", "commit", "binary_sha256",
            "model_sha256"} <= set(fp)
