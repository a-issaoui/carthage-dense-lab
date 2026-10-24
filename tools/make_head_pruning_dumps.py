#!/usr/bin/env python3
"""Create deterministic 256-token hidden-state dumps for the LH1 prototype."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "models/cbin/qwen3-0.6b-gptq-had-v8-head4.cbin")
    ap.add_argument("--items", type=Path, default=ROOT / "data/wikitext2-test-32x128.llscore")
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--skip", type=int, default=0,
                    help="skip this many deterministic item rows before capturing (for document-disjoint splits)")
    ap.add_argument("--out", type=Path, default=ROOT / "research/head_pruning/dumps")
    args = ap.parse_args()
    if args.count < 1 or args.skip < 0:
        ap.error("--count must be positive and --skip nonnegative")
    # Normalize before creating files or writing provenance.  Path.relative_to(ROOT) on a relative --out used to
    # fail only after the first expensive dump had completed, leaving an unmanifested partial calibration set.
    args.model = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    args.items = (ROOT / args.items).resolve() if not args.items.is_absolute() else args.items.resolve()
    args.out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    try:
        args.out.relative_to(ROOT)
    except ValueError as exc:
        raise SystemExit(f"--out must remain inside the research repository: {args.out}") from exc

    rows = []
    for line in args.items.read_text().splitlines():
        left, right = line.split(" | ", 1)
        ids = [int(x) for x in (left + " " + right).split()]
        if len(ids) != 256:
            raise RuntimeError(f"LH1 expects exactly 256 IDs, got {len(ids)}")
        rows.append(ids)
    if len(rows) < args.skip + args.count:
        raise RuntimeError(f"only {len(rows)} item rows, requested skip={args.skip}, count={args.count}")

    args.out.mkdir(parents=True, exist_ok=True)
    exe = ROOT / "build/carthage-native"
    commands = []
    dumps = []
    selected = rows[args.skip:args.skip + args.count]
    for index, ids in enumerate(selected):
        target = args.out / f"w{index}.bin"
        command = [str(exe), "dump", str(args.model), str(target), ",".join(map(str, ids))]
        subprocess.run(command, cwd=ROOT, check=True)
        commands.append(command)
        dumps.append({"path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size,
                      "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})

    metadata = {
        "rows": 256,
        "count": args.count,
        "skip": args.skip,
        "model": str(args.model.resolve()),
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "items": str(args.items.resolve()),
        "items_sha256": hashlib.sha256(args.items.read_bytes()).hexdigest(),
        "commands": commands,
        "dumps": dumps,
    }
    (args.out / "meta.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
