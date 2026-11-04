"""N5 G121: the prefill GEMM's byte-identity claims. build/test_qgemm_eq hashes launch_qlinear's output at M > 16 for
W4 / W8, groups 64 / 128, three shapes and nine row counts (64-row tails of every kind); the hashes must be identical
with qgemm2 + its 64-row tail (default), with whole 128-row tiles (CARTHAGE_QGEMM_T64=0) and with the legacy
qgemm_kernel (CARTHAGE_QGEMM2=0). GPU: run under tools/measuring_lock.py."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/test_qgemm_eq"


def run(**env):
    assert EXE.exists(), f"missing {EXE}"  # fail, not skip (ROADMAP V7)
    base = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_QGEMM")}  # Codex c3 #9
    r = subprocess.run([str(EXE)], env={**base, **env}, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.splitlines()
    assert lines[-1] == "108 cases", lines[-1]
    return lines


def test_qgemm2_and_its_t64_tail_are_byte_identical_to_the_reference_gemm():
    default = run()
    assert run(CARTHAGE_QGEMM_T64="0") == default, "the 64-row tail differs from whole 128-row tiles"
    assert run(CARTHAGE_QGEMM2="0") == default, "qgemm2 differs from qgemm_kernel"
