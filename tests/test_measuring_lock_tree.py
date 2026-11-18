"""N35 G611 (b): a build in one git tree is not refused by a measurement running from another tree (each agent's
worktree builds while another worktree's tests hold the GPU lock); a build in the holder's own tree still is. Uses a
private CARTHAGE_LOCKDIR, so the machine-wide lock is never touched; no GPU."""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = str(ROOT / "tools/measuring_lock.py")


def tree(path: Path) -> Path:
    path.mkdir(parents=True)
    (path / ".git").write_text("gitdir: elsewhere\n")  # a worktree's .git is a file
    return path


def test_a_measurement_in_another_tree_does_not_refuse_this_trees_build(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "CARTHAGE_GPU_LOCK_HELD"}
    env["CARTHAGE_LOCKDIR"] = str(tmp_path / "lock")
    env["CARTHAGE_GPU_SHARED"] = "1"  # N5 G401: no GPU is used here
    other, mine = tree(tmp_path / "other"), tree(tmp_path / "mine")
    holder = subprocess.Popen([sys.executable, LOCK, "run", "--", "sleep", "4"], env=env, cwd=other,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(1.0)  # registered
        here = subprocess.run([sys.executable, LOCK, "check"], env=env, cwd=mine, capture_output=True, text=True)
        assert here.returncode == 0, "another tree's measurement refused this tree's build: " + here.stderr
        sub = mine / "sub"
        sub.mkdir()
        assert subprocess.run([sys.executable, LOCK, "check"], env=env, cwd=sub).returncode == 0  # a subdirectory too
        there = subprocess.run([sys.executable, LOCK, "check"], env=env, cwd=other, capture_output=True, text=True)
        assert there.returncode == 1 and "REFUSING TO REBUILD" in there.stderr, "the holder's own tree was not refused"
    finally:
        holder.communicate(timeout=30)
