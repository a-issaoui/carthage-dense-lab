"""N5 G401: `measuring_lock.py run` refuses a GPU that a process outside the lock is on (2026-11-15: another project's
weekly job held 768 MiB when queue n32z started). A private CARTHAGE_LOCKDIR, a fake nvidia-smi on PATH and a pynvml
that fails to import (so the probe takes its nvidia-smi path): no GPU."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = str(ROOT / "tools/measuring_lock.py")


def _env(tmp_path, pids):
    fake = tmp_path / "fake"
    fake.mkdir(exist_ok=True)
    (fake / "pynvml.py").write_text("raise ImportError('no NVML in this test')\n")
    smi = fake / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\nprintf '%s\\n' {pids}\n" if pids else "#!/bin/sh\nexit 0\n")
    smi.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("CARTHAGE_GPU_LOCK_HELD", "CARTHAGE_GPU_SHARED")}
    env.update({"CARTHAGE_LOCKDIR": str(tmp_path / "lock"), "PATH": f"{fake}:{env['PATH']}", "PYTHONPATH": str(fake)})
    return env


def _run(env, *cmd):
    return subprocess.run([sys.executable, LOCK, "run", "--", *cmd], env=env, capture_output=True, text=True, timeout=60)


def test_an_occupied_gpu_refuses_the_run_and_releases_the_lock(tmp_path):
    env, mark = _env(tmp_path, "1"), tmp_path / "ran"  # pid 1 is never the holder's descendant
    r = _run(env, "touch", str(mark))
    assert r.returncode == 75 and "GPU OCCUPIED" in r.stderr and "pid 1" in r.stderr, r.stderr
    assert not mark.exists(), "the command started on an occupied GPU"
    assert subprocess.run([sys.executable, LOCK, "check"], env=env, capture_output=True).returncode == 0
    r = _run(dict(env, CARTHAGE_GPU_SHARED="1"), "touch", str(mark))  # the stated way to run beside it, untimed
    assert r.returncode == 0 and mark.exists(), r.stderr


def test_a_free_gpu_and_a_nested_run_are_not_refused(tmp_path):
    mark = tmp_path / "ran"
    r = _run(_env(tmp_path, ""), "touch", str(mark))
    assert r.returncode == 0 and mark.exists() and "GPU OCCUPIED" not in r.stderr, r.stderr
    # nested under a live holder: its siblings are not foreign, so only the top-level run checks
    env, inner = _env(tmp_path, "1"), tmp_path / "inner"
    r = _run(dict(env, CARTHAGE_GPU_SHARED="1"), "env", "-u", "CARTHAGE_GPU_SHARED", sys.executable, LOCK, "run", "--",
             "touch", str(inner))
    assert r.returncode == 0 and inner.exists(), r.stderr
