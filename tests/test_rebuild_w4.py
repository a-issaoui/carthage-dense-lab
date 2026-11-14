"""N5 G289: build/test_rebuild_w4 runs launch_rebuild_w4 on every 7B matrix shape and small edges, random and fixed
bit patterns, both low-plane layouts, against the pre-G289 per-code loop as a host oracle (bit for bit). GPU: run
under tools/measuring_lock.py."""
import subprocess
from pathlib import Path

EXE = Path(__file__).resolve().parents[1] / "build/test_rebuild_w4"


def test_rebuild_matches_the_per_code_oracle_on_both_layouts():
    assert EXE.exists(), f"missing {EXE}"  # fail, not skip (ROADMAP V7)
    r = subprocess.run([str(EXE)], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr
    assert r.stdout.splitlines()[-1] == "64 cases, 0 mismatches", r.stdout[-500:]
