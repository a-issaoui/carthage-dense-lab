#!/usr/bin/env python3
"""Replay deterministic token windows and capture the exact production A8 MLP inputs.

Each native ``qdump`` record contains the int8 codes, fp32 per-64 scales, and int32 code sums consumed by the
DP4A GEMV.  This avoids reconstructing the post-attention and SiLU-product activations with a Python approximation.
The source dump manifest supplies document-disjoint token windows; its hidden-state files are not read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import struct
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAGIC, VERSION = 0x51443841, 1
HEADER = struct.Struct("<10I")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def validate(path: Path, layers: int, expected_rows: int) -> dict:
    records = rows = 0
    by_stage_layer: dict[str, int] = {}
    with path.open("rb") as f:
        while raw := f.read(HEADER.size):
            if len(raw) != HEADER.size:
                raise RuntimeError(f"{path}: truncated record header")
            magic, version, seq, stage, layer, nrows, k, chunks, code_bytes, count = HEADER.unpack(raw)
            expected_k = 1024 if stage == 1 else 3072 if stage == 2 else 0
            if (magic, version, seq, expected_k, chunks, code_bytes, count) != (
                    MAGIC, VERSION, records, k, k // 64, nrows * k, nrows * chunks):
                raise RuntimeError(f"{path}: invalid record {records}")
            if layer >= layers or not 1 <= nrows <= 16:
                raise RuntimeError(f"{path}: bad layer/row count in record {records}")
            payload = code_bytes + count * 8
            if len(f.read(payload)) != payload:
                raise RuntimeError(f"{path}: truncated payload in record {records}")
            key = f"{stage}:{layer}"
            by_stage_layer[key] = by_stage_layer.get(key, 0) + nrows
            records += 1
            rows += nrows
    expected = {f"{stage}:{layer}": expected_rows for layer in range(layers) for stage in (1, 2)}
    if by_stage_layer != expected:
        raise RuntimeError(f"{path}: stage/layer row coverage mismatch")
    return {"records": records, "payload_rows": rows, "rows_per_stage_layer": expected_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("source_manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="capture only the first N windows (debug only)")
    args = ap.parse_args()
    if args.limit < 0:
        raise SystemExit("--limit must be >= 0")
    model = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    source = (ROOT / args.source_manifest).resolve() if not args.source_manifest.is_absolute() else args.source_manifest.resolve()
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    exe = ROOT / "build/carthage-native"

    def rel(p: Path) -> str:  # consumers read ROOT / path, which keeps an absolute (out-of-tree) path as is
        return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    src = json.loads(source.read_text())
    if src.get("commands") is None or src.get("dumps") is None:
        raise SystemExit("source manifest lacks commands/dumps")
    commands = src["commands"][:args.limit or None]
    dump_entries = src["dumps"][:args.limit or None]
    if len(commands) != len(dump_entries):
        raise SystemExit("source commands/dumps length mismatch")
    out.mkdir(parents=True, exist_ok=True)
    outputs = []
    total_rows = 0
    for index, (old_command, old_dump) in enumerate(zip(commands, dump_entries, strict=True)):
        tokens = old_command[-1]
        expected_rows = len(tokens.split(","))
        target = out / f"q{index}.a8dq"
        command = [str(exe), "qdump", str(model), str(target), tokens]
        print("+", shlex.join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        checked = validate(target, 28, expected_rows)
        entry = {
            "path": rel(target), "bytes": target.stat().st_size, "sha256": sha256(target),
            "source_dump": old_dump["path"], "rows": expected_rows, **checked,
        }
        outputs.append(entry)
        total_rows += expected_rows
        print("@json " + json.dumps({"stage": "window", "index": index, **entry}, sort_keys=True), flush=True)
    manifest = {
        "schema": "carthage.mlp_a8_dump.v1", "command": " ".join(shlex.quote(x) for x in __import__("sys").argv),
        "model": rel(model), "model_sha256": sha256(model),
        "source_manifest": rel(source), "source_manifest_sha256": sha256(source),
        "rows": total_rows, "layers": 28, "stages": {"1": "mlp_input", "2": "down_input"},
        "files": outputs,
    }
    (out / "meta.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("@json " + json.dumps({"stage": "complete", "out": str(out / "meta.json"), "rows": total_rows,
                                  "files": len(outputs)}, sort_keys=True))


if __name__ == "__main__":
    main()
