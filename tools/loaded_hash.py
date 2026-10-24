#!/usr/bin/env python3
"""MK1 (2026-10-14): identity of an engine binary by what it LOADS. nvcc writes its temp-file name (tmpxft_<pid>) into
the non-loaded symbol string table, so two builds of the same source never share a file sha256 (2026-10-14: c24 native
9bc191ae81f5 vs the rebuild ef674f085e39 differed in 50 .strtab bytes only). This hashes every SHF_ALLOC section with
contents (code, rodata, data, GPU fatbin, ...) in section-header order, name + bytes; non-loaded sections (.symtab,
.strtab, .comment, debug) are excluded. Two binaries with equal loaded hashes execute the same code and data.

  loaded_hash.py BIN [BIN ...]     print "<sha256> <BIN>" per binary
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path


def alloc_sections(path):
    out = subprocess.run(["readelf", "-SW", str(path)], capture_output=True, text=True, check=True).stdout
    secs = []
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("["):
            continue
        f = line.split("]", 1)[1].split()  # name type addr off size es [flags] lk inf al
        if len(f) < 9 or f[0] == "Name":
            continue
        name, typ, flags = f[0], f[1], ("" if f[6].isdigit() else f[6])
        if "A" in flags and typ != "NOBITS":
            secs.append(name)
    if not secs or ".text" not in secs:  # fail closed: never hash "nothing"
        raise ValueError(f"{path}: no loaded sections parsed (readelf format?)")
    return secs


def loaded_hash(path):
    h = hashlib.sha256()
    with tempfile.TemporaryDirectory() as d:
        for s in alloc_sections(path):
            o = Path(d) / "s"
            subprocess.run(["objcopy", "-O", "binary", f"--only-section={s}", str(path), str(o)], check=True,
                           capture_output=True)
            name, body = s.encode(), o.read_bytes()
            # fixed-width lengths frame every record (Codex MK1 r1 #3: no ambiguity between name / content boundaries)
            h.update(len(name).to_bytes(8, "little") + name + len(body).to_bytes(8, "little") + body)
    return h.hexdigest()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for b in sys.argv[1:]:
        print(loaded_hash(b), b)
