"""tools/gpu_probe.Sampler (N5 E61): samples while a block runs and summarises min / median / max (CPU only)."""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import gpu_probe  # noqa: E402


def test_sampler_records_the_clocks_during_the_block(monkeypatch):
    clocks = iter([1200, 1500, 1590] + [1590] * 1000)
    monkeypatch.setattr(gpu_probe, "telemetry", lambda index=0: {"clock_sm_mhz": next(clocks), "clock_mem_mhz": 4001})
    with gpu_probe.Sampler(period_s=0.005) as s:
        time.sleep(0.1)
    summ = s.summary()
    assert summ["samples"] >= 3 and summ["clock_sm_mhz"][0] == 1200 and summ["clock_sm_mhz"][2] == 1590
    assert summ["clock_mem_mhz"] == [4001, 4001, 4001]


def test_a_failing_probe_is_recorded_not_raised(monkeypatch):
    def boom(index=0):
        raise RuntimeError("lost GPU")
    monkeypatch.setattr(gpu_probe, "telemetry", boom)
    with gpu_probe.Sampler(period_s=0.005) as s:
        time.sleep(0.03)
    assert s.samples and all(x.get("error") == "RuntimeError" for x in s.samples)
