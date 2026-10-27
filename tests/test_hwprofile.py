"""Hardware-profile resolution and the runtime's hardware helpers (tools/hwprofile, runtime/hw.py): no GPU needed."""
import copy
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import hwprofile  # noqa: E402
from hwprofile import detect  # noqa: E402
from runtime import hw  # noqa: E402

CURRENT = {"identity": {"gpu": "x"}, "software": {"driver": "1"}, "policy": {"cap": 0},
           "conditions": {"governor": "performance", "power_limit_w": 50, "pcie_width_current": 8}}


def _write(d: Path, name: str, conditions: dict):
    fp = copy.deepcopy(CURRENT)
    fp["conditions"] = conditions
    data = {"profile_version": 2, "fingerprint": fp, "provenance": {k: "detected" for k in hwprofile.EXECUTION_FACTS}}
    data.update({k: {} for k in hwprofile.EXECUTION_FACTS})
    (d / name).write_text(json.dumps(data))


def test_resolve_prefers_current_profile_over_earlier_stale_one(tmp_path):
    """Red-team 15.16: a stale profile sorting first used to raise before a later current one was looked at."""
    _write(tmp_path, "a.v2.json", dict(CURRENT["conditions"], power_limit_w=75))
    _write(tmp_path, "b.v2.json", CURRENT["conditions"])
    prof = hwprofile.resolve(cache_dir=tmp_path, detect_fn=lambda: CURRENT)
    assert prof.source.endswith("b.v2.json") and prof.condition_drift == {}


def test_resolve_still_rejects_only_stale_profiles(tmp_path):
    _write(tmp_path, "a.v2.json", dict(CURRENT["conditions"], power_limit_w=75))
    with pytest.raises(hwprofile.ProfileError, match="stale"):
        hwprofile.resolve(cache_dir=tmp_path, detect_fn=lambda: CURRENT)
    prof = hwprofile.resolve(cache_dir=tmp_path, detect_fn=lambda: CURRENT, allow_condition_drift=True)
    assert prof.condition_drift == {"power_limit_w": (75, 50)}


def test_detect_run_times_out(monkeypatch):
    """Red-team 15.18: a wedged discovery command fails with the explicit detection error instead of hanging."""
    monkeypatch.setattr(detect, "TIMEOUT_S", 0.2)
    t = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        detect._run(["sleep", "5"])
    assert time.monotonic() - t < 3


@pytest.mark.parametrize("rc,stdout", [
    (9, "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n"),
    (0, ""),
    (None, None),  # timeout
])
def test_gpu_memory_reports_unknown_when_nvidia_smi_fails(monkeypatch, rc, stdout):
    """Red-team 15.19: a failing nvidia-smi prints its error on stdout; that line was unpacked as CSV (ValueError)."""
    def fake_run(cmd, **kw):
        if rc is None:
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout") or 0.0)
        return subprocess.CompletedProcess(cmd, rc, stdout, "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    assert hw.gpu_memory() == (0, 0, "unknown")


def test_gpu_memory_parses_a_row(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, "1024, 4096, NVIDIA GeForce GTX 1650\n", ""))
    assert hw.gpu_memory() == (1024 << 20, 4096 << 20, "NVIDIA GeForce GTX 1650")


def test_apply_omp_is_applied_once_across_threads(monkeypatch):
    """Red-team 15.17: two threads both saw no first application and both applied / recorded one."""
    from hwprofile import tuning
    calls = []

    def slow_apply(engine, binary=None, model=None):
        calls.append(engine)
        time.sleep(0.2)  # widen the check-then-record window
        return {"OMP_NUM_THREADS": "1"}, "L0", "test"
    monkeypatch.setattr(tuning, "apply", slow_apply)
    monkeypatch.setattr(hw, "_omp_runtime_mapped", lambda: False)
    monkeypatch.setattr(hw, "_OMP_FIRST", [])
    barrier = threading.Barrier(2)
    results = []

    def worker(name):
        barrier.wait()
        results.append(hw.apply_omp(name, model=name))
    threads = [threading.Thread(target=worker, args=(n,)) for n in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1 and len(hw._OMP_FIRST) == 1
    assert sorted(r is None for r in results) == [False, True]
