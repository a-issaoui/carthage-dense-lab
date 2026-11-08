"""N5 E89 (2): tools/clock_reasons.py, the clock event reasons below boost from nvidia-smi samples. CPU only."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import clock_reasons  # noqa: E402

HEAD = ("timestamp, clocks.current.sm [MHz], power.draw [W], clocks_event_reasons.gpu_idle, "
        "clocks_event_reasons.sw_power_cap\n")


def test_sub_boost_samples_and_their_named_reasons(tmp_path):
    csv = tmp_path / "a.csv"
    csv.write_text(HEAD + "1, 300, 3.0, Active, Not Active\n2, 1785, 40.0, Not Active, Not Active\n"
                   "3, 1530, 38.0, Not Active, Active\n4, 1380, 30.0, Not Active, Not Active\n"
                   "5, 1785, [N/A], Not Active, Not Active\n6, 1785, 41.0, Not Active, Not Active, extra\n")
    s = clock_reasons.summary(str(csv))  # [N/A] power and a malformed row are skipped (Codex q51 r1 #2)
    assert (s["busy"], s["top_mhz"], s["sub_boost"], s["sub_boost_named"]) == (3, 1785, 2, 1)
    assert s["reasons"]["sw_power_cap"] == 1 and s["reasons"]["gpu_idle"] == 0  # idle at 3 W is not busy
    out = tmp_path / "o.json"
    assert clock_reasons.main([str(out), f"m={csv}"]) == 0
    assert json.loads(out.read_text())["all"]["sub_boost_named_share"] == 0.5


def test_no_busy_samples_is_reported_not_a_crash(tmp_path):
    csv = tmp_path / "z.csv"
    csv.write_text(HEAD + "1, 300, 0.0, Active, Not Active\n2, 300, 0.0, Active, Not Active\n")
    assert clock_reasons.summary(str(csv))["busy"] == 0  # Codex q51 r1 #3
    out = tmp_path / "o.json"
    clock_reasons.main([str(out), f"z={csv}"])
    assert json.loads(out.read_text())["all"]["sub_boost_named_share"] is None
