#!/usr/bin/env python3
"""Read-only audit for exact, lossless sharing of serialized CBIN linears.

Approximate cross-layer weight sharing changes the model and is outside the
inference-only scope.  This tool answers the narrower deployable question: do
two linear records have byte-identical format metadata and tensor payloads, so
that a future loader could alias one allocation without changing a bit?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path


ALIGN = 256
LINEAR_SUFFIXES = ("qweight", "qhigh", "scales", "offsets", "bias")


def _read_header(path: Path) -> tuple[dict, int]:
    size = path.stat().st_size
    with path.open("rb") as f:
        if f.read(8) != b"CBIN0001":
            raise ValueError("bad CBIN0001 magic")
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("truncated header length")
        hlen = struct.unpack("<Q", raw)[0]
        if hlen > size - 16:
            raise ValueError("header extends beyond file")
        header_raw = f.read(hlen)
        if len(header_raw) != hlen:
            raise ValueError("truncated header")
    blob0 = (16 + hlen + ALIGN - 1) // ALIGN * ALIGN
    if blob0 > size:
        raise ValueError("blob base extends beyond file")
    return json.loads(header_raw), blob0


def _tensor_digest(f, blob0: int, entry: dict, digest) -> int:
    offset, nbytes = int(entry["offset"]), int(entry["nbytes"])
    if offset < 0 or nbytes < 0:
        raise ValueError("negative tensor offset/size")
    f.seek(blob0 + offset)
    digest.update(struct.pack("<Q", nbytes))
    remaining = nbytes
    while remaining:
        chunk = f.read(min(8 << 20, remaining))
        if not chunk:
            raise ValueError("tensor extends beyond file")
        digest.update(chunk)
        remaining -= len(chunk)
    return nbytes


def audit(path: Path) -> dict:
    header, blob0 = _read_header(path)
    tensors = header.get("tensors", {})
    linears = header.get("linears", {})
    groups: dict[str, list[dict]] = defaultdict(list)
    errors: list[str] = []
    total_bytes = 0

    with path.open("rb") as f:
        for name in sorted(linears):
            meta = linears[name]
            bits = int(meta.get("bits", 0))
            descriptor = {
                key: meta.get(key)
                for key in ("bits", "group", "n", "k", "has_offsets", "has_bias")
            }
            digest = hashlib.sha256()
            digest.update(json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode())
            stored = 0
            components = []
            try:
                required = {"qweight", "scales"}
                if bits in (5, 6):
                    required.add("qhigh")
                if meta.get("has_offsets"):
                    required.add("offsets")
                if meta.get("has_bias"):
                    required.add("bias")
                missing = sorted(suffix for suffix in required if f"{name}.{suffix}" not in tensors)
                if missing:
                    raise ValueError(f"missing required components {missing}")
                for suffix in LINEAR_SUFFIXES:
                    tensor_name = f"{name}.{suffix}"
                    entry = tensors.get(tensor_name)
                    if entry is None:
                        continue
                    digest.update(suffix.encode() + b"\0")
                    stored += _tensor_digest(f, blob0, entry, digest)
                    components.append(tensor_name)
            except (KeyError, OSError, ValueError) as exc:
                errors.append(f"{name}: {exc}")
                continue
            total_bytes += stored
            groups[digest.hexdigest()].append(
                {"name": name, "serialized_component_bytes": stored, "components": components}
            )

    duplicates = []
    savings = 0
    for digest, entries in sorted(groups.items()):
        if len(entries) < 2:
            continue
        sizes = {entry["serialized_component_bytes"] for entry in entries}
        if len(sizes) != 1:  # should be impossible because lengths are hashed; retain a defensive diagnostic
            errors.append(f"digest {digest}: duplicate entries have inconsistent sizes")
            continue
        saved = (len(entries) - 1) * next(iter(sizes))
        savings += saved
        duplicates.append({"sha256": digest, "linears": entries, "potential_saved_bytes": saved})

    return {
        "schema": "carthage.linear_exact_dedup.v1",
        "path": str(path),
        "model_type": header.get("config", {}).get("model_type"),
        "layers": header.get("config", {}).get("layers"),
        "linear_count": len(linears),
        "serialized_linear_component_bytes": total_bytes,
        "exact_duplicate_groups": duplicates,
        "exact_duplicate_linear_count": sum(len(g["linears"]) - 1 for g in duplicates),
        "potential_saved_bytes": savings,
        "potential_saved_fraction": savings / total_bytes if total_bytes else 0.0,
        "errors": errors,
        "interpretation": (
            "Calculated lossless allocation ceiling only; runtime aliasing is not implemented. "
            "Zero duplicates closes exact cross-layer sharing for this artifact."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    reports = []
    failed = False
    for path in args.files:
        try:
            report = audit(path)
        except Exception as exc:  # command-line audit should preserve diagnostics for every requested file
            report = {"schema": "carthage.linear_exact_dedup.v1", "path": str(path),
                      "errors": [f"{type(exc).__name__}: {exc}"]}
        reports.append(report)
        failed |= bool(report["errors"])
        print(json.dumps(report, sort_keys=True))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
