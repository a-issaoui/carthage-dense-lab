#!/usr/bin/env python3
"""Attribute Nsight Compute PC-sampling counters to bounded CUDA source regions."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
import os
from pathlib import Path


NCU_ROOT = Path(os.environ.get("NCU_ROOT", "/opt/nvidia/nsight-compute"))  # system install; overridable
METRICS = {
    "samples": "smsp__pcsamp_sample_count",
    "long_scoreboard": "smsp__pcsamp_warps_issue_stalled_long_scoreboard",
    "lg_throttle": "smsp__pcsamp_warps_issue_stalled_lg_throttle",
    "barrier": "smsp__pcsamp_warps_issue_stalled_barrier",
}


@dataclass(frozen=True)
class Region:
    name: str
    first: int
    last: int


def parse_region(value: str) -> Region:
    try:
        name, span = value.split(":", 1)
        first_s, last_s = span.split("-", 1)
        region = Region(name=name, first=int(first_s), last=int(last_s))
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("region must be NAME:FIRST-LAST") from exc
    if not name or region.first < 1 or region.last < region.first:
        raise argparse.ArgumentTypeError("region must have a name and an ordered positive line range")
    return region


def classify(file_name: str, line: int, source_suffix: str, regions: list[Region], fallback: str) -> str:
    if file_name.endswith(source_suffix):
        for region in regions:
            if region.first <= line <= region.last:
                return region.name
    return fallback


def load_api():
    candidates = sorted(NCU_ROOT.glob("*/extras/python"), reverse=True)
    if not candidates:
        raise RuntimeError("Nsight Compute Python report API was not found")
    sys.path.insert(0, str(candidates[0]))
    import ncu_report  # type: ignore

    return ncu_report


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(report_path: Path, source_suffix: str, regions: list[Region], fallback: str) -> dict:
    ncu_report = load_api()
    report = ncu_report.load_report(str(report_path))
    if len(report) != 1 or len(report[0]) != 1:
        raise RuntimeError("expected a report containing exactly one range and one kernel action")
    action = report[0][0]
    buckets: dict[str, dict[str, float]] = {  # sample counts, then their percentages
        region.name: {label: 0 for label in METRICS} for region in regions
    }
    buckets[fallback] = {label: 0 for label in METRICS}
    top_pcs: dict[str, list[dict]] = {}
    totals: dict[str, int] = {}

    for label, metric_name in METRICS.items():
        metric = action.metric_by_name(metric_name)
        if metric is None or not metric.has_correlation_ids():
            raise RuntimeError(f"missing source-correlated metric {metric_name}")
        ids = metric.correlation_ids()
        totals[label] = metric.as_uint64()
        rows: list[dict] = []
        for index in range(metric.num_instances()):
            value = metric.as_uint64(index)
            if not value:
                continue
            pc = ids.as_uint64(index)
            source = action.source_info(pc)
            file_name = source.file_name() if source else ""
            line = source.line() if source else 0
            bucket = classify(file_name, line, source_suffix, regions, fallback)
            buckets[bucket][label] += value
            rows.append({
                "samples": value,
                "file": file_name,
                "line": line,
                "pc": hex(pc),
                "sass": action.sass_by_pc(pc).strip(),
                "bucket": bucket,
            })
        top_pcs[label] = sorted(rows, key=lambda row: row["samples"], reverse=True)[:16]

    for values in buckets.values():
        for label, total in totals.items():
            values[f"{label}_pct"] = 100.0 * values[label] / total if total else 0.0
    return {
        "schema": "carthage.ncu_pc_attribution.v1",
        "input": {"path": str(report_path), "sha256": sha256(report_path)},
        "kernel": action.name(),
        "source_suffix": source_suffix,
        "regions": [region.__dict__ for region in regions],
        "fallback": fallback,
        "totals": totals,
        "buckets": buckets,
        "top_pcs": top_pcs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--source-suffix", default="kernels/carthage_qlinear.cu")
    parser.add_argument("--region", action="append", type=parse_region, default=[])
    parser.add_argument("--fallback", default="other")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len({region.name for region in args.region}) != len(args.region):
        parser.error("region names must be unique")
    result = analyze(args.report, args.source_suffix, args.region, args.fallback)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
