"""N5 G153: a signal to the lock holder does not release the GPU lock before the holder's child, and every process in
the child's group, has exited (queue 19: the next step started while a killed sanitizer still held the GPU). Uses a
private CARTHAGE_LOCKDIR, so the machine-wide lock is never touched; no GPU."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = str(ROOT / "tools/measuring_lock.py")
# a slow teardown: on SIGTERM the command takes 2 s, then writes its marker and exits
SLOW = ("import signal, sys, time\n"
        "def stop(*_):\n    time.sleep(2); open(sys.argv[1], 'w').write('done'); sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop); open(sys.argv[2], 'w').write('up'); time.sleep(60)")
# the sanitizer's shape: the command exits at once on SIGTERM, its grandchild (the target) tears down for 2 s
TREE = ("import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', %r, sys.argv[1], sys.argv[2]]); time.sleep(60)") % SLOW


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "CARTHAGE_GPU_LOCK_HELD"}
    env["CARTHAGE_LOCKDIR"] = str(tmp_path / "lock")
    env["CARTHAGE_GPU_SHARED"] = "1"  # N5 G401: these runs use no GPU; another job on it must not refuse them
    return env


def _held(env):
    return subprocess.run([sys.executable, LOCK, "check"], env=env, capture_output=True, text=True).returncode == 1


def _signalled_holder(tmp_path, code):
    env, done, up = _env(tmp_path), tmp_path / "done", tmp_path / "up"
    holder = subprocess.Popen([sys.executable, LOCK, "run", "--", sys.executable, "-c", code, str(done), str(up)],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for _ in range(100):
        if up.exists():
            break
        time.sleep(0.1)
    assert up.exists(), "the command did not start"
    holder.send_signal(signal.SIGTERM)
    time.sleep(0.5)
    assert _held(env), "the lock was released while the signalled command was still tearing down"
    holder.communicate(timeout=60)
    assert done.exists(), "the holder exited before its command's teardown finished"
    assert not _held(env)


def test_a_signalled_holder_waits_for_its_command(tmp_path):
    _signalled_holder(tmp_path, SLOW)


def test_a_signalled_holder_waits_for_its_commands_grandchild(tmp_path):
    _signalled_holder(tmp_path, TREE)


def test_an_unsignalled_run_keeps_its_exit_status(tmp_path):
    r = subprocess.run([sys.executable, LOCK, "run", "--", sys.executable, "-c", "raise SystemExit(3)"],
                       env=_env(tmp_path), capture_output=True, text=True)
    assert r.returncode == 3, r.stderr


def test_a_command_that_ignores_sigterm_is_killed_after_the_grace(tmp_path):
    """Codex G153 r1 #1: a command ignoring SIGTERM must not hold the lock forever (grace 1 s here, 30 s in run)."""
    up = tmp_path / "up"
    deaf = ("import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "open(sys.argv[1], 'w').write('up'); time.sleep(120)")
    drv = ("import importlib.util, sys; s = importlib.util.spec_from_file_location('ml', %r); m = "
           "importlib.util.module_from_spec(s); s.loader.exec_module(m); "
           "sys.exit(m._run([sys.executable, '-c', %r, sys.argv[1]], grace=1.0))") % (LOCK, deaf)
    p = subprocess.Popen([sys.executable, "-c", drv, str(up)], env=_env(tmp_path), stderr=subprocess.PIPE, text=True)
    for _ in range(100):
        if up.exists():
            break
        time.sleep(0.1)
    assert up.exists(), "the command did not start"
    t0 = time.monotonic()
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=30)
    assert p.returncode != 0 and 0.9 <= time.monotonic() - t0 < 10
