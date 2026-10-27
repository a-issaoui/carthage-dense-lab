#!/usr/bin/env python3
"""Strict, read-only validator and storage audit for Carthage CBIN0001 files."""

import argparse
import hashlib
import json
import os
import struct
from collections import Counter, defaultdict
from pathlib import Path


ALIGN = 256


def inspect(path: Path) -> dict:
    with path.open("rb") as f:  # one open: the header, size and digest all describe the same file
        return _inspect(path, f)


def _inspect(path: Path, f) -> dict:
    size = os.fstat(f.fileno()).st_size
    if f.read(8) != b"CBIN0001":
        raise ValueError("bad magic")
    raw = f.read(8)
    if len(raw) != 8:
        raise ValueError("truncated header length")
    hlen = struct.unpack("<Q", raw)[0]
    if hlen > size - 16:
        raise ValueError("header extends beyond file")
    header = json.loads(f.read(hlen))
    blob0 = (16 + hlen + ALIGN - 1) // ALIGN * ALIGN
    if blob0 > size:
        raise ValueError("blob base extends beyond file")
    tensors = header.get("tensors", {})
    linears = header.get("linears", {})
    spans = []
    errors = []
    for name, t in tensors.items():
        off, nbytes = int(t["offset"]), int(t["nbytes"])
        if off < 0 or nbytes < 0 or blob0 + off + nbytes > size:
            errors.append(f"{name}: tensor outside file")
        if off % ALIGN:
            errors.append(f"{name}: offset {off} is not {ALIGN}-byte aligned")
        spans.append((off, off + nbytes, name))
    spans.sort()
    for (_, end, left), (start, _, right) in zip(spans, spans[1:], strict=False):
        if end > start:
            errors.append(f"overlap: {left} ends {end}, {right} starts {start}")

    bit_counts = Counter()
    payload = Counter()
    metadata = Counter()
    bpw_sum = defaultdict(float)
    weights_sum = Counter()
    for name, m in linears.items():
        bits, group = int(m["bits"]), int(m["group"])
        n, k = int(m["n"]), int(m["k"])
        if bits not in (4, 5, 6, 8):
            errors.append(f"{name}: unsupported bits {bits}")
            continue
        if n <= 0 or k <= 0 or group < 64 or group % 64 or k % group:
            errors.append(f"{name}: invalid dimensions/group n={n} k={k} g={group}")
            continue
        weights = n * k
        low_bytes = weights // 2 if bits in (5, 6) else weights * bits // 8
        expected = {f"{name}.qweight": low_bytes, f"{name}.scales": k // group * n * 2}
        if bits in (5, 6):
            expected[f"{name}.qhigh"] = weights * (bits - 4) // 8
        if m.get("has_offsets") or bits in (5, 6) or f"{name}.offsets" in tensors:  # W5 / W6: offsets are the format
            expected[f"{name}.offsets"] = k // group * n * 2
        if m.get("has_bias"):
            expected[f"{name}.bias"] = n * 2
        for tensor, want in expected.items():
            got = tensors.get(tensor, {}).get("nbytes")
            if got is None:
                errors.append(f"{name}: missing {tensor}")
            elif int(got) != want:
                errors.append(f"{tensor}: {got} bytes, expected {want}")
        high = expected.get(f"{name}.qhigh", 0)
        pay = low_bytes + high
        meta = expected[f"{name}.scales"] + expected.get(f"{name}.offsets", 0) + expected.get(f"{name}.bias", 0)
        bit_counts[bits] += 1
        payload[bits] += pay
        metadata[bits] += meta
        weights_sum[bits] += weights
        bpw_sum[bits] += 8.0 * (pay + meta)

    total_w = sum(weights_sum.values())
    total_stored = sum(payload.values()) + sum(metadata.values())
    per_bits = {}
    for bits in sorted(weights_sum):
        per_bits[str(bits)] = {
            "linears": bit_counts[bits],
            "weights": weights_sum[bits],
            "payload_bytes": payload[bits],
            "metadata_bytes": metadata[bits],
            "effective_bpw": bpw_sum[bits] / weights_sum[bits],
        }
    digest = hashlib.sha256()
    f.seek(0)
    while chunk := f.read(8 << 20):
        digest.update(chunk)
    return {
        "path": str(path),
        "sha256": digest.hexdigest(),
        "file_bytes": size,
        "header_bytes": hlen,
        "blob_offset": blob0,
        "model_type": header.get("config", {}).get("model_type"),
        "layers": header.get("config", {}).get("layers"),
        "tensor_count": len(tensors),
        "linear_count": len(linears),
        "linear_weights": total_w,
        "linear_storage_bytes": total_stored,
        "linear_effective_bpw": 8.0 * total_stored / total_w if total_w else 0.0,
        "formats": per_bits,
        "errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.out and any(args.out.resolve() == p.resolve() or (args.out.exists() and p.exists()
                                                               and os.path.samefile(args.out, p))
                        for p in args.files):  # never write the report over a model (a hard link to one included)
        ap.error(f"--out {args.out} is one of the inspected files")
    reports = []
    failed = False
    for path in args.files:
        try:
            report = inspect(path)
        except Exception as exc:  # malformed input must be a diagnostic, not an opaque traceback
            report = {"path": str(path), "errors": [f"{type(exc).__name__}: {exc}"]}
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
