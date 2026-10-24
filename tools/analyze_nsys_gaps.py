#!/usr/bin/env python3
"""Measure serialized CUDA kernel gaps in an Nsight Systems SQLite export.

The dense decode graph runs on one CUDA stream.  ``cuda_gpu_kern_sum`` reports
kernel durations but does not expose the idle interval between graph nodes or
the host-visible interval between autoregressive tokens.  This tool reads the
raw CUPTI kernel activity, splits complete tokens at the final argmax kernel,
and accounts for every nanosecond between the first kernel and the last token.

It deliberately reports timeline gaps, not the difference between model bytes
and a theoretical bandwidth floor.  Concurrent/multi-stream traces are rejected
unless ``--allow-overlap`` is supplied, because a negative adjacent interval is
not an idle gap.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    data = sorted(values)
    pos = (len(data) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    frac = pos - lo
    return data[lo] * (1.0 - frac) + data[hi] * frac


def stats_ns(values: list[int]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "sum_us": sum(values) / 1e3,
        "mean_us": (statistics.fmean(values) if values else 0.0) / 1e3,
        "median_us": (statistics.median(values) if values else 0.0) / 1e3,
        "p95_us": percentile(values, 0.95) / 1e3,
        "max_us": (max(values) if values else 0.0) / 1e3,
    }


def load_kernels(db: Path) -> list[dict]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            """
            SELECT k.start, k.end, k.streamId, k.graphId, k.graphNodeId,
                   COALESCE(short.value, demangled.value, '<unknown>') AS name
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            LEFT JOIN StringIds AS short ON short.id = k.shortName
            LEFT JOIN StringIds AS demangled ON demangled.id = k.demangledName
            ORDER BY k.start, k.end
            """
        ).fetchall()
    finally:
        con.close()
    return [dict(r) for r in rows]


def default_boundary(kernels: list[dict]) -> str:
    """The last kernel of a decode token: the fused W4 head+argmax (HEAD_ARGMAX=1), else the separate argmax."""
    if any("qgemv2_head_argmax" in k["name"] for k in kernels):
        return "qgemv2_head_argmax"
    return "argmax_final_kernel"


def split_tokens(kernels: list[dict], boundary: str) -> tuple[list[list[dict]], list[dict]]:
    complete: list[list[dict]] = []
    prefix: list[dict] = []
    current: list[dict] = []
    seen_boundary = False
    for kernel in kernels:
        current.append(kernel)
        if boundary in kernel["name"]:
            complete.append(current)
            current = []
            seen_boundary = True
    if current:
        if seen_boundary:
            prefix = current  # trailing incomplete token (kernels after the last boundary)
        else:
            prefix = kernels  # no usable boundary at all
            complete = []
    return complete, prefix


def analyze(kernels: list[dict], boundary: str, allow_overlap: bool = False) -> dict:
    if not kernels:
        raise ValueError("trace has no CUDA kernels")
    streams = sorted({int(k["streamId"]) for k in kernels})
    if len(streams) != 1 and not allow_overlap:
        raise ValueError(f"trace uses {len(streams)} CUDA streams {streams}; adjacent gaps are ambiguous")
    tokens, incomplete = split_tokens(kernels, boundary)
    if not tokens:
        raise ValueError(f"no complete token ending in {boundary!r}")
    # A trace that starts mid-token makes the first "token" a fragment (or a fragment plus unrelated kernels). Every
    # decode token runs the same graph, so a first segment whose kernel count differs from all later ones is dropped.
    leading_dropped = 0
    if len(tokens) > 1 and len({len(t) for t in tokens[1:]}) == 1 and len(tokens[0]) != len(tokens[1]):
        leading_dropped = len(tokens.pop(0))

    within_gaps: list[int] = []
    inter_token_gaps: list[int] = []
    kernel_durations: list[int] = []
    token_kernel_ns: list[int] = []
    token_within_gap_ns: list[int] = []
    token_span_ns: list[int] = []
    edge = defaultdict(lambda: {"count": 0, "sum_ns": 0, "max_ns": 0})

    previous_end = None
    for token in tokens:
        if previous_end is not None:
            gap = int(token[0]["start"]) - previous_end
            if gap < 0 and not allow_overlap:
                raise ValueError(f"overlap of {-gap} ns between complete tokens")
            inter_token_gaps.append(max(gap, 0))
        ksum = 0
        gsum = 0
        for i, kernel in enumerate(token):
            duration = int(kernel["end"]) - int(kernel["start"])
            if duration < 0:
                raise ValueError("kernel has end before start")
            kernel_durations.append(duration)
            ksum += duration
            if i:
                prev = token[i - 1]
                gap = int(kernel["start"]) - int(prev["end"])
                if gap < 0 and not allow_overlap:
                    raise ValueError(f"overlap of {-gap} ns inside token")
                gap = max(gap, 0)
                within_gaps.append(gap)
                gsum += gap
                key = f"{prev['name']} -> {kernel['name']}"
                edge[key]["count"] += 1
                edge[key]["sum_ns"] += gap
                edge[key]["max_ns"] = max(edge[key]["max_ns"], gap)
        span = int(token[-1]["end"]) - int(token[0]["start"])
        if span != ksum + gsum and not allow_overlap:
            raise ValueError(f"token accounting mismatch: span={span}, kernels={ksum}, gaps={gsum}")
        token_kernel_ns.append(ksum)
        token_within_gap_ns.append(gsum)
        token_span_ns.append(span)
        previous_end = int(token[-1]["end"])

    cycle_ns = []
    for i in range(len(tokens) - 1):
        cycle_ns.append(int(tokens[i + 1][0]["start"]) - int(tokens[i][0]["start"]))

    top_edges = []
    for name, value in sorted(edge.items(), key=lambda x: x[1]["sum_ns"], reverse=True)[:20]:
        top_edges.append({
            "edge": name,
            "count": value["count"],
            "sum_us": value["sum_ns"] / 1e3,
            "mean_us": value["sum_ns"] / value["count"] / 1e3,
            "max_us": value["max_ns"] / 1e3,
        })

    total_kernel = sum(token_kernel_ns)
    total_within = sum(token_within_gap_ns)
    total_inter = sum(inter_token_gaps)
    covered = total_kernel + total_within + total_inter
    return {
        "schema": "carthage.nsys_gap_analysis.v1",
        "boundary": boundary,
        "streams": streams,
        "complete_tokens": len(tokens),
        "leading_kernels_dropped": leading_dropped,
        "trailing_incomplete_kernels": len(incomplete),
        "kernels_per_token": [len(t) for t in tokens],
        "kernel_duration": stats_ns(kernel_durations),
        "within_token_gap": stats_ns(within_gaps),
        "inter_token_gap": stats_ns(inter_token_gaps),
        "token_kernel_sum": stats_ns(token_kernel_ns),
        "token_within_gap_sum": stats_ns(token_within_gap_ns),
        "token_span": stats_ns(token_span_ns),
        "token_cycle_start_to_start": stats_ns(cycle_ns),
        "covered_timeline": {
            "kernel_us": total_kernel / 1e3,
            "within_gap_us": total_within / 1e3,
            "inter_token_gap_us": total_inter / 1e3,
            "total_us": covered / 1e3,
            "kernel_fraction": total_kernel / covered if covered else 0.0,
            "within_gap_fraction": total_within / covered if covered else 0.0,
            "inter_token_gap_fraction": total_inter / covered if covered else 0.0,
        },
        "top_within_token_edges": top_edges,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite", type=Path, help="Nsight Systems SQLite export")
    ap.add_argument("--boundary", default=None,
                    help="kernel-name substring ending each token (default: the fused head-argmax kernel when present "
                         "- the accepted configuration - else argmax_final_kernel)")
    ap.add_argument("--allow-overlap", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    kernels = load_kernels(args.sqlite)
    report = analyze(kernels, args.boundary or default_boundary(kernels), args.allow_overlap)
    report["source"] = str(args.sqlite.resolve())
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
