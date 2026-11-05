"""N5 E37: tests/conftest.py hides the GPU from a pytest run outside tools/measuring_lock.py, and only then. CPU only:
the probe below reads the environment and opens no CUDA context."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = "CARTHAGE_E37_PROBE"


def test_probe():
    """Run only as the child of the test below: records what the conftest left in the environment."""
    if PROBE not in os.environ:
        pytest.skip("probe: run by test_an_unlocked_pytest_sees_no_gpu")
    Path(os.environ[PROBE]).write_text(os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"))


def _child(tmp_path, held):
    out = tmp_path / f"probe_{held}"
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "CARTHAGE_GPU_LOCK_HELD")}
    env.update({PROBE: str(out), "CARTHAGE_LOCKDIR": str(tmp_path / "lock")})
    if held:  # this test process stands in for the holder: a live ancestor with its entry in LOCKDIR
        (tmp_path / "lock").mkdir()
        (tmp_path / "lock" / str(os.getpid())).write_text("test holder")
        env["CARTHAGE_GPU_LOCK_HELD"] = str(os.getpid())
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                        f"{Path(__file__).relative_to(ROOT)}::test_probe"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    return out.read_text(), r.stdout


def test_an_unlocked_pytest_sees_no_gpu(tmp_path):
    seen, stdout = _child(tmp_path, held=False)
    assert seen == "" and "GPU hidden" in stdout


def test_a_pytest_under_the_lock_keeps_the_gpu(tmp_path):
    seen, stdout = _child(tmp_path, held=True)
    assert seen == "<unset>" and "GPU hidden" not in stdout


def test_a_stale_holder_pid_does_not_count(tmp_path):
    """A bare CARTHAGE_GPU_LOCK_HELD naming no live ancestor (a detached child, a value set by hand) is not the lock."""
    out = tmp_path / "probe_stale"
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env.update({PROBE: str(out), "CARTHAGE_LOCKDIR": str(tmp_path / "lock"), "CARTHAGE_GPU_LOCK_HELD": "1"})
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                        f"{Path(__file__).relative_to(ROOT)}::test_probe"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert out.read_text() == ""
