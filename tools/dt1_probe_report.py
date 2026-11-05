#!/usr/bin/env python3
"""N5 D18d: summarize a DT1 probe timeline (build/carthage-native-probe decodeprof, CARTHAGE_DT1_PROBE_OUT=CSV).

  python3 tools/dt1_probe_report.py CSV --out JSON

The probe writes one row per block in completion order. Launches run one after another on the stream, so each run of
`grid` consecutive rows is one launch; a chunk whose block ids are not exactly 0 .. grid - 1 is refused (exit 1).
Per launch it measures, from the global timer (ns, comparable across SMs):
  span_ns          first block entry to last block exit
  skew_ns          first block entry to the last WORKING block's entry (a working block: part < nparts)
  late_working     working blocks that entered after another working block had exited (a second wave)
  max_per_sm       the most blocks resident on one SM at once
and, from clock64 (cycles, one SM each), per working block: total and the phases entry -> work (the part check),
work -> loaded (q to shared memory, the first tiles issued), loaded -> tiles (the tile loop), tiles -> reduced (the
warp reduction), reduced -> exit (output, merge, the fused quantiser); and the exiting blocks' total. The JSON holds
the median over launches of each per-launch value (per-launch values are themselves medians over blocks, except the
counts and maxima), with ns_per_cycle from the working blocks' timer / clock ratio."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

PHASES = (("setup", "c_entry", "c_work"), ("load", "c_work", "c_loaded"), ("tiles", "c_loaded", "c_tiles"),
          ("reduce", "c_tiles", "c_reduced"), ("tail", "c_reduced", "c_exit"))


def launches(rows: list[dict]) -> list[list[dict]]:
    if not rows:
        raise ValueError("no records")  # Codex D18d #4
    if [r["seq"] for r in rows] != list(range(len(rows))):  # Codex q26 r2 #2: the dump's completion order, intact
        raise ValueError("seq is not 0 .. n - 1 in order: records reordered or lost")
    out, i = [], 0
    while i < len(rows):
        g = rows[i]["grid"]
        if g <= 0:  # Codex D18d #2: a zero grid would never advance
            raise ValueError(f"record {i}: grid {g}")
        chunk = rows[i:i + g]
        if (len(chunk) < g or any(r["grid"] != g for r in chunk)  # Codex D18d #5
                or sorted(r["blk"] for r in chunk) != list(range(g))):
            raise ValueError(f"records {i}..{i + g - 1} are not one launch of grid {g}")
        for r in chunk:  # Codex D18d #6 / r2: a damaged record refuses, never drops out of the medians
            if not (0 < r["c_entry"] < r["c_exit"] and r["gt_entry"] <= r["gt_exit"]):
                raise ValueError(f"record {r['blk']} of launch at {i}: exit not after entry")
            if r["part"] < r["nparts"]:
                marks = [r[m] for m in ("c_entry", "c_work", "c_loaded", "c_tiles", "c_reduced", "c_exit")]
                if not all(marks) or marks != sorted(marks):
                    raise ValueError(f"record {r['blk']} of launch at {i}: phase clocks not ordered: {marks}")
        out.append(chunk)
        i += g
    return out


def per_launch(chunk: list[dict]) -> dict:
    work = [r for r in chunk if r["part"] < r["nparts"]]
    if not work:
        raise ValueError("a launch with no working block")
    first = min(r["gt_entry"] for r in chunk)
    first_exit = min(r["gt_exit"] for r in work)
    res = {"blocks": len(chunk), "working": len(work), "span_ns": max(r["gt_exit"] for r in chunk) - first,
           "skew_ns": max(r["gt_entry"] for r in work) - first,
           "late_working": sum(r["gt_entry"] > first_exit for r in work),
           "max_per_sm": max_resident(chunk),
           "work_cycles": statistics.median(r["c_exit"] - r["c_entry"] for r in work),
           "work_cycles_max": max(r["c_exit"] - r["c_entry"] for r in work)}
    for name, a, b in PHASES:
        res[f"{name}_cycles"] = statistics.median(r[b] - r[a] for r in work)
    exiting = [r for r in chunk if r["part"] >= r["nparts"]]
    res["exit_cycles"] = statistics.median(r["c_exit"] - r["c_entry"] for r in exiting) if exiting else 0
    ratios = [(r["gt_exit"] - r["gt_entry"]) / (r["c_exit"] - r["c_entry"]) for r in work]  # c_exit > c_entry checked
    res["ns_per_cycle"] = statistics.median(ratios)
    return res


def max_resident(chunk: list[dict]) -> int:
    best = 0
    for sm in {r["smid"] for r in chunk}:
        ev = sorted([(r["gt_entry"], 1) for r in chunk if r["smid"] == sm] +
                    [(r["gt_exit"], -1) for r in chunk if r["smid"] == sm], key=lambda e: (e[0], e[1]))
        n = 0
        for _, d in ev:
            n += d
            best = max(best, n)
    return best


def summarize(rows: list[dict]) -> dict:
    per = [per_launch(c) for c in launches(rows)]
    keys = per[0].keys()
    out = {k: statistics.median(p[k] for p in per) for k in keys}
    out["launches"] = len(per)
    out["skew_ns_max"] = max(p["skew_ns"] for p in per)
    out["late_working_max"] = max(p["late_working"] for p in per)
    out["max_per_sm_max"] = max(p["max_per_sm"] for p in per)
    gts = sorted({r[k] for r in rows for k in ("gt_entry", "gt_exit")})
    steps = [b - a for a, b in zip(gts, gts[1:], strict=False) if b > a]
    out["timer_step_ns"] = min(steps) if steps else None  # the global timer's resolution, as observed
    return out


def read(path: Path) -> list[dict]:
    return [{k: int(v) for k, v in r.items()} for r in csv.DictReader(path.open())]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="summarize a DT1 probe timeline")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.csv.resolve() == a.out.resolve():  # Codex D18d #1: never delete the trace being read
        print("dt1_probe_report: --out is the input CSV")
        return 1
    a.out.unlink(missing_ok=True)
    try:
        res = summarize(read(a.csv))
    except (ValueError, KeyError, TypeError, OSError, statistics.StatisticsError) as exc:  # TypeError: a short / long row
        print(f"dt1_probe_report: {exc}")
        return 1
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
