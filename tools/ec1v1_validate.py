#!/usr/bin/env python3
"""EC1 v1 build / GPU lock (PREREG_EC1V1 Amendment 1 #9): run the exactness suite (tests/test_ec1v1_reuse.py, which
also covers X5 H03 warming) on THIS build of build/libcarthage_dense.so and THIS GPU, then the served H03 test on
build/carthage-server; only if both pass, record the library's loaded-code hash, the server executable's sha256 and the
device compute capability in results/step5/ec1v1/validated_identity.json - the only identity for which serving uses
64-row prompt reuse (anything else falls back to 512, exact by construction).
Run after ANY rebuild of the library (an engine source change rebuilds it). One GPU job: the measuring lock is taken."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


SERVER = ROOT / "build/carthage-server"
SUITES = ["tests/test_ec1v1_reuse.py", "tests/test_serve_gpu.py::test_native_server_reuse_and_warm_keep_greedy_answers"]


def identity() -> dict:
    from runtime import native_dense as nd
    return dict(nd.current_identity(), server_sha256=hashlib.sha256(SERVER.read_bytes()).hexdigest())


def stamps() -> list:
    """(device, inode, ctime ns) of the library and the server. The suites run in a pytest child that loads whatever
    the paths name THEN: equal hashes before and after do not exclude a swap and a restore during the run (Codex, H03
    r1). Any write or rename of a file updates its ctime, which no process can set back, and a replacement has
    another inode - so equal stamps mean the files the child loaded are the ones hashed (ctime ticks at the kernel's
    coarse clock, milliseconds: a swap AND a restore within one tick of the first stamp would pass; a run lasts minutes)."""
    from runtime import native_dense as nd
    return [(st.st_dev, st.st_ino, st.st_ctime_ns) for st in (os.stat(nd.LIB), os.stat(SERVER))]


def main() -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    import src_stamp
    ok, msg = src_stamp.check(SERVER)  # N5 E8: a stale server would be validated under its own (stale) hash
    if not ok:
        sys.exit(f"EC1 v1 VALIDATION REFUSED: {SERVER.name}: {msg} - rebuild it with make; identity NOT recorded")
    before, files = identity(), stamps()
    r = subprocess.run([sys.executable, str(ROOT / "tools/measuring_lock.py"), "run", "--", sys.executable, "-m", "pytest",
                        "-q", "-p", "no:cacheprovider", *SUITES], cwd=ROOT)
    after = identity()
    if r.returncode != 0:
        sys.exit("EC1 v1 VALIDATION FAIL: exactness suite failed - identity NOT recorded (serving stays at 512)")
    if before != after or files != stamps():
        sys.exit("EC1 v1 VALIDATION REFUSED: the library or server changed during the run - identity NOT recorded")
    rec = dict(after, validated_at=time.strftime("%Y-%m-%d %H:%M:%S"), suites=SUITES)
    out = ROOT / "results/step5/ec1v1/validated_identity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"EC1 v1 VALIDATED: {str(after['lib_loaded_hash'])[:16]} / sm_{after['device_cc']} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
