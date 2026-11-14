"""test_dt1_ref's bench refuses a context list it cannot use (N5 E10: an empty DT1_BENCH_T gave std::max_element an
empty range, undefined behaviour). The refusal comes before any CUDA call, so no GPU work runs."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/test_dt1_ref"


@pytest.mark.parametrize("value", ["", "abc", "0,1024", "1024,-8", "2147483647"])  # the last: Codex c2 #4
def test_bench_refuses_a_bad_context_list(value):
    assert EXE.exists(), f"missing {EXE}"  # fail, not skip (ROADMAP V7)
    r = subprocess.run([str(EXE), "bench", "12", "2"], env={**os.environ, "DT1_BENCH_T": value},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "DT1_BENCH_T must be a comma list of positive contexts" in r.stderr


@pytest.mark.parametrize("value", ["", "abc", "0", "-1", "1001", "999999999999999999999999", "0001x"])
def test_bench_refuses_a_bad_iteration_count(value):  # G198: DT1_BENCH_ITERS=1 lets a sanitizer see each launch once
    assert EXE.exists(), f"missing {EXE}"
    r = subprocess.run([str(EXE), "bench", "12", "2"], env={**os.environ, "DT1_BENCH_T": "300", "DT1_BENCH_ITERS": value},
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "DT1_BENCH_ITERS must be 1 to 1000" in r.stderr
