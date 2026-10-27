#!/usr/bin/env python3
"""The .cbin payload checksum (docs/FORMAT.md): `blob_sha256`, the SHA-256 of every byte after the header padding.

Writers call `seal(path)` on their temporary file before renaming it into place; `carthage-native verify` (no Python)
and `verify()` here recompute it. A header copied from another file carries that file's checksum, so `seal` always
recomputes it from the bytes on disk.

    python3 tools/cbin_checksum.py verify FILE...    # rc 0 all match, 1 a mismatch, 2 a file without a checksum
    python3 tools/cbin_checksum.py seal FILE         # add / refresh the field (rewrites FILE atomically)
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile

ALIGN = 256


def _layout(f, size):
    if f.read(8) != b"CBIN0001":
        raise ValueError("not a .cbin v1 file")
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("truncated .cbin header")
    (n,) = struct.unpack("<Q", raw)
    if n > size - 16:
        raise ValueError("truncated .cbin header")
    header = json.loads(f.read(n))
    start = 16 + n + (-(16 + n) % ALIGN)
    if start > size:
        raise ValueError("truncated .cbin file")
    return header, n, start


def blob_sha256(path):
    """(header, hex digest of the blob region as stored)."""
    with open(path, "rb") as f:
        header, _, start = _layout(f, os.fstat(f.fileno()).st_size)
        f.seek(start)
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return header, h.hexdigest()


def verify(path):
    """True match, False mismatch, None no checksum in the header."""
    header, digest = blob_sha256(path)
    if "blob_sha256" not in header:
        return None
    return header["blob_sha256"] == digest


def seal(path, edit=None):
    """Set the header's blob_sha256 to the blob's digest, after `edit(header)` if given (a header-only change). Always
    by an atomic rewrite: a reader of the old file never sees a half-written header."""
    header, digest = blob_sha256(path)
    if edit is not None:
        edit(header)
    header["blob_sha256"] = digest
    raw = json.dumps(header).encode()
    with open(path, "rb") as f:
        _, _, start = _layout(f, os.fstat(f.fileno()).st_size)
    # a fresh, exclusive temporary next to the file (never a fixed name another process or a symlink could own), with
    # the original's permission bits
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".seal.tmp", dir=os.path.dirname(path) or ".")
    try:
        shutil.copymode(path, tmp)
        with open(path, "rb") as fi, os.fdopen(fd, "wb") as fo:
            fo.write(b"CBIN0001" + struct.pack("<Q", len(raw)) + raw)
            fo.write(b"\0" * (-fo.tell() % ALIGN))
            fi.seek(start)
            for b in iter(lambda: fi.read(1 << 24), b""):
                fo.write(b)
            fo.flush()
            os.fsync(fo.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return digest


def main(argv):
    if len(argv) < 2 or argv[0] not in ("verify", "seal"):
        print(__doc__, file=sys.stderr)
        return 64
    if argv[0] == "seal":
        for p in argv[1:]:
            print(f"{p}: blob_sha256 {seal(p)}")
        return 0
    results = []
    for p in argv[1:]:
        try:
            results.append(verify(p))
        except (OSError, ValueError) as e:  # unreadable or not a .cbin: a failure, never "unverified"
            print(f"{p}: error: {e}", file=sys.stderr)
            results.append(False)
            continue
        print(f"{p}: {'ok' if results[-1] else 'MISMATCH' if results[-1] is False else 'no blob_sha256 (unverified)'}")
    return 1 if False in results else 2 if None in results else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
