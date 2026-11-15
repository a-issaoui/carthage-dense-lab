"""N5 G40: a nested holder that outlives its parent no longer runs without the flock. The top-level holder releases
only after every holder registered under it ("nested-of <pid>") has exited. Uses a private CARTHAGE_LOCKDIR, so the
machine-wide lock is never touched; no GPU (the foreign-process watch only reads nvidia-smi)."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = str(ROOT / "tools/measuring_lock.py")
# the nested job detaches (a new session) and outlives the outer command; it holds its registration for 3 s
# (the parent waits 0.5 s so the job registers as nested while its ancestor chain still reaches the holder)
NESTED = ("import subprocess, sys, time; subprocess.Popen([sys.executable, %r, 'run', '--', 'sleep', '3'], "
          "start_new_session=True); time.sleep(0.5)") % LOCK


def test_the_holder_waits_for_a_nested_holder_that_outlives_it(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "CARTHAGE_GPU_LOCK_HELD"}
    env["CARTHAGE_LOCKDIR"] = str(tmp_path / "lock")
    env["CARTHAGE_GPU_SHARED"] = "1"  # N5 G401: these runs use no GPU; another job on it must not refuse them
    t0 = time.monotonic()
    outer = subprocess.Popen([sys.executable, LOCK, "run", "--", sys.executable, "-c", NESTED], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(1.5)  # the outer command has returned; the nested job is still sleeping
    probe = subprocess.run([sys.executable, LOCK, "check"], env=env, capture_output=True, text=True)
    assert probe.returncode == 1, "the lock was released while a nested holder still ran: " + probe.stdout
    _, err = outer.communicate(timeout=30)
    assert outer.returncode == 0, err
    assert time.monotonic() - t0 >= 2.5, "the holder did not wait for its nested job"
    assert "waiting for nested holders" in err
