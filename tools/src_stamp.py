#!/usr/bin/env python3
"""Source stamp of an engine binary (VC1 red-team 2026-10-12). kernel_hashes.built_from_current_source compares GPU
kernel SASS only, so a HOST-code edit after a build (a loader check, a launch order) leaves a stale binary looking
current. The Makefile records, before compiling, the sha256 of every engine source file (native/ and kernels/ *.cu
*.cpp *.h *.cuh, plus the Makefile - a superset of what the binary includes, so an unrelated edit only forces a
rebuild) - since MOD1 per binary: its own prerequisites + every header + the Makefile; fast_check refuses a binary whose stamp does not match the current tree.

  src_stamp.py begin BIN SOURCES...  write BIN.srcstamp.tmp over SOURCES (the rule's $^) + every header + Makefile
                                     (run BEFORE nvcc: edits during the build make the stamp stale)
  src_stamp.py commit BIN  rename BIN.srcstamp.tmp -> BIN.srcstamp (run after a successful link)
  src_stamp.py check BIN   exit 0 iff BIN.srcstamp exists and equals the current tree
"""
import hashlib
import os
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OBJ_SRC = {"build/cpu_moe_pic.o": ["kernels/cpu_moe.cpp"], "build/cpu_residual_pic.o": ["native/cpu_residual.cpp"],
           "build/.engine_hdrs": []}  # MK1: the header-list marker; every header is stamped anyway (headers())


def headers():  # every header (an include can pull any of them in) + the Makefile
    hs = [p for d in ("native", "kernels") for p in sorted((ROOT / d).rglob("*")) if p.is_file() and p.suffix in (".h", ".cuh")]
    return [str(p.relative_to(ROOT)) for p in hs] + ["Makefile"]


def compilers():
    """The compilers THIS build used, as absolute paths (round-2 X2: a bare `nvcc` from PATH made every library look
    stale when the server started without /usr/local/cuda/bin on PATH, and hashed the wrong nvcc under CUDA_PATH=...).
    The Makefile passes $(NVCC) / $(CXX) as STAMP_NVCC / STAMP_CXX to `begin`."""
    import shutil
    out = {}
    for key, default in (("STAMP_NVCC", "nvcc"), ("STAMP_CXX", "g++")):
        c = os.environ.get(key, default)
        out[key] = os.path.realpath(shutil.which(c) or c)
    return out


def toolchain(comp):
    """sha256 of the version output of exactly these compiler binaries (B5)."""
    import subprocess
    v = []
    for path in (comp["STAMP_NVCC"], comp["STAMP_CXX"]):
        try:
            r = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=30)
            v.append(path + "\n" + r.stdout.strip())
        except OSError as e:
            v.append(f"{path}: unavailable: {e}")
    return hashlib.sha256("\n".join(v).encode()).hexdigest()


def tree(sources):
    """sha256 of the binary's own source prerequisites (from the Makefile rule, build/ objects excluded) + every header +
    the Makefile (MOD1 2026-10-12: a whole-tree stamp refused carthage-bpts for an engine_moe.cu edit it never compiles)
    + the toolchain (B5)."""
    files = sorted(set(sources) | set(headers()))
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}


def check(binary):
    s = Path(str(binary) + ".srcstamp")
    if not s.exists():
        return False, f"{s.name} missing (binary not built by the stamping Makefile rule)"
    old = json.loads(s.read_text())
    want = old.pop("__binary_sha256__", None)
    srcs = old.pop("__sources__", None)
    old.pop("__makeflags__", None)  # provenance only
    comp, tc = old.pop("__compilers__", None), old.pop("__toolchain__", None)
    if srcs is None:
        return False, "stamp has no source list (rebuild with the current Makefile)"
    missing = [f for f in srcs if not (ROOT / f).exists()]
    if missing:
        return False, "source removed since the build: " + ", ".join(missing[:8])
    now = tree(srcs)  # Codex r2 #1: the stamp belongs to THIS binary, not a swapped-in one
    if want != hashlib.sha256(Path(binary).read_bytes()).hexdigest():
        return False, "binary is not the one the stamp was committed for"
    if comp is None or tc is None:  # after the binary identity (the more fundamental refusal)
        return False, "stamp has no toolchain record (rebuild with the current Makefile)"
    if toolchain(comp) != tc:
        return False, f"compiler changed since the build ({comp})"
    diff = sorted(f for f in set(old) | set(now) if old.get(f) != now.get(f))
    return (not diff), ("matches the current source" if not diff else "source changed since the build: " + ", ".join(diff[:8]))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("begin", "commit", "check") or (sys.argv[1] != "begin" and len(sys.argv) != 3):
        sys.exit(__doc__)
    b = Path(sys.argv[2])
    if sys.argv[1] == "begin":  # drop the old stamp first: a failed rebuild leaves no valid-looking stamp (Codex r1 #1)
        Path(str(b) + ".srcstamp").unlink(missing_ok=True)
        srcs = []
        for f in sys.argv[3:]:  # a build/ object stands for its own source (CPU code changes no SASS)
            if f.startswith("build/"):
                if f not in OBJ_SRC:
                    sys.exit(f"src_stamp: unknown object prerequisite {f} (add it to OBJ_SRC)")
                srcs += OBJ_SRC[f]
            else:
                srcs.append(f)
        if not srcs:
            sys.exit("src_stamp begin BIN SOURCES...: no sources (the Makefile passes $^)")
        d: dict[str, Any] = tree(srcs)
        d["__sources__"] = sorted(srcs)
        d["__compilers__"] = compilers()
        d["__toolchain__"] = toolchain(d["__compilers__"])
        import os
        d["__makeflags__"] = os.environ.get("MAKEFLAGS", "")  # B5: command-line overrides (CUDA_ARCH=..., CXX=...), provenance
        Path(str(b) + ".srcstamp.tmp").write_text(json.dumps(d, indent=0, sort_keys=True) + "\n")
    elif sys.argv[1] == "commit":  # bind the stamp to the linked binary's bytes
        t = Path(str(b) + ".srcstamp.tmp")
        d = json.loads(t.read_text())
        d["__binary_sha256__"] = hashlib.sha256(b.read_bytes()).hexdigest()
        t.write_text(json.dumps(d, indent=0, sort_keys=True) + "\n")
        t.replace(Path(str(b) + ".srcstamp"))
    else:
        ok, msg = check(b)
        print(f"{b.name}: {msg}")
        sys.exit(0 if ok else 1)
