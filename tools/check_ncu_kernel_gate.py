#!/usr/bin/env python3
"""Machine-check an NCU per-kernel DRAM-utilization promotion gate."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def check(path: Path, kernel_regex: str, min_dram_pct: float) -> dict:
    pattern = re.compile(kernel_regex)
    matches = []
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Metric Name"] == "DRAM Throughput" and pattern.search(row["Kernel Name"]):
                matches.append({
                    "kernel": row["Kernel Name"],
                    "invocations": int(row["Invocations"]),
                    "dram_throughput_pct": float(row["Average"]),
                })
    if len(matches) != 1:
        raise ValueError(f"expected exactly one matching per-kernel DRAM row, found {len(matches)}")
    measured = matches[0]["dram_throughput_pct"]
    return {
        "schema": "carthage.ncu_kernel_gate.v1",
        "claim_type": "measured-ncu",
        "ncu_csv": str(path),
        "kernel_regex": kernel_regex,
        "minimum_dram_throughput_pct": min_dram_pct,
        **matches[0],
        "pass": measured >= min_dram_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncu", type=Path, required=True)
    parser.add_argument("--kernel-regex", required=True)
    parser.add_argument("--min-dram", type=float, default=80.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.ncu, args.kernel_regex, args.min_dram)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
