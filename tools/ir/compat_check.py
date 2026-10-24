"""`.cbin` compatibility with the new "ir" header key (STEP4_PLAN §7 C8).

For a certified file: write a copy whose header gains "ir" (blob bytes copied unchanged, 256-byte alignment kept),
then require byte-identical detcheck output from
  frozen baseline binary on the original file   (reference)
  frozen baseline binary on the new file          (old reader, new file)
  HEAD binary on the new file                     (new reader, new file)
Usage: compat_check.py CBIN [N_GPU_EXPERT_LAYERS]   (scratch copies go to $TMPDIR)
"""
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from runtime.engine import ir_lowering  # noqa: E402

ALIGN = 256
BASE, HEAD = ROOT / "build/carthage-native.p4base", ROOT / "build/carthage-native"


def read(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"CBIN0001"
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        f.seek(16 + n + (-(16 + n) % ALIGN))
        return header, f.tell()


def blob_sha(path, start):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def with_ir(src, dst):
    header, start = read(src)
    model = header["source"]
    model = model if os.path.isabs(model) else str(ROOT / model)
    header["ir"] = ir_lowering(model)[2]
    hb = json.dumps(header).encode()
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(b"CBIN0001")
        fo.write(struct.pack("<Q", len(hb)))
        fo.write(hb)
        fo.write(b"\0" * (-(fo.tell()) % ALIGN))
        fi.seek(start)
        for b in iter(lambda: fi.read(1 << 24), b""):
            fo.write(b)
    return start


def detcheck(exe, cbin, out, env):
    r = subprocess.run([str(exe), "detcheck", cbin, out, "4"], env=env, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"{exe.name} {Path(cbin).name}: rc={r.returncode} {r.stderr[-300:]}")
    return Path(out).read_bytes()


def main():
    import planner_s1 as ps
    src = sys.argv[1]
    n_gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    env = dict(os.environ, OMP_PLACES="cores", OMP_PROC_BIND="close", CARTHAGE_MAX_LEN="512",
               CARTHAGE_EXPERT_GPU_MB=str(ps.budget(src, n_gpu) if n_gpu else 0.0))
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as d:
        new = os.path.join(d, Path(src).name)
        start_old = with_ir(src, new)
        _, start_new = read(new)
        same_blobs = blob_sha(src, start_old) == blob_sha(new, start_new)
        ref = detcheck(BASE, src, os.path.join(d, "a.out"), env)
        old_reader = detcheck(BASE, new, os.path.join(d, "b.out"), env)
        new_reader = detcheck(HEAD, new, os.path.join(d, "c.out"), env)
        new_reader_old_file = detcheck(HEAD, src, os.path.join(d, "d.out"), env)
        res = {"cbin": Path(src).name, "blobs_identical": same_blobs, "aligned": start_new % ALIGN == 0,
               "old_reader_new_file_identical": old_reader == ref, "new_reader_new_file_identical": new_reader == ref,
               "new_reader_old_file_identical": new_reader_old_file == ref,
               "detcheck_bytes": len(ref)}
    print(json.dumps(res))
    sys.exit(0 if all(v for k, v in res.items() if k not in ("cbin", "detcheck_bytes")) else 1)


if __name__ == "__main__":
    main()
