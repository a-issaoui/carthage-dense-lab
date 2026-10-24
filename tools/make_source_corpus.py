#!/usr/bin/env python3
"""Build a deterministic held-out code/text corpus from this standalone tree."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRS = ("bench", "kernels", "native", "runtime", "tests", "tools", "w3c")
SUFFIXES = {".cu", ".cuh", ".cpp", ".h", ".py"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/carthage-source-eval.raw")
    args = ap.parse_args()
    files = sorted(p for d in DEFAULT_DIRS for p in (ROOT / d).rglob("*")
                   if p.is_file() and p.suffix in SUFFIXES and "__pycache__" not in p.parts)
    parts = []
    manifest_files = []
    for path in files:
        raw = path.read_bytes()
        try:
            body = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(ROOT)
        parts.append(f"\n\n===== {rel} =====\n\n{body}")
        manifest_files.append({"path": str(rel), "bytes": len(raw),
                               "sha256": hashlib.sha256(raw).hexdigest()})
    content = "".join(parts).encode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(content)
    manifest = {"corpus": str(args.out.resolve()), "bytes": len(content), "files": manifest_files,
                "sha256": hashlib.sha256(content).hexdigest()}
    args.out.with_suffix(args.out.suffix + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"corpus": str(args.out), "bytes": len(content), "files": len(files),
                      "sha256": manifest["sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
