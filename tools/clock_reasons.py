#!/usr/bin/env python3
"""N5 E89 (2): why decode runs below the SM boost clock. Reads nvidia-smi CSV samples taken during one decode per model
(queue 51: --query-gpu=timestamp,clocks.sm,power.draw,REASONS... --format=csv,nounits -lms 50) and writes, per model and
over all, the busy samples (power above a third of the model's peak), those below the highest SM clock seen, and the
named event reasons among them.

  python3 tools/clock_reasons.py OUT.json NAME=FILE.csv ...
"""
import csv
import json
import sys
from pathlib import Path

REASONS = ("gpu_idle", "applications_clocks_setting", "sw_power_cap", "hw_slowdown", "sw_thermal_slowdown",
           "hw_thermal_slowdown", "hw_power_brake_slowdown", "sync_boost")


def _number(v: str) -> bool:
    try:
        float(v)
    except ValueError:
        return False
    return True


def summary(path: str) -> dict:
    rows = list(csv.reader(Path(path).read_text().splitlines()))
    head = [h.strip() for h in rows[0]]
    recs = [dict(zip(head, (v.strip() for v in r), strict=True)) for r in rows[1:] if len(r) == len(head)]
    num = [r for r in recs if r["clocks.current.sm [MHz]"].isdigit() and _number(r["power.draw [W]"])]  # [N/A]: skipped
    if not num:
        raise SystemExit(f"clock_reasons: {path}: no numeric samples")
    peak = max(float(r["power.draw [W]"]) for r in num)
    busy = [r for r in num if float(r["power.draw [W]"]) > peak / 3]
    if not busy:  # every sample at 0 W (Codex q51 r1 #3)
        return {"busy": 0, "top_mhz": None, "sub_boost": 0, "sub_boost_named": 0, "reasons": {k: 0 for k in REASONS},
                "clocks_mhz": []}
    top = max(int(r["clocks.current.sm [MHz]"]) for r in busy)
    sub = [r for r in busy if int(r["clocks.current.sm [MHz]"]) < top]
    named = {k: sum(r.get(f"clocks_event_reasons.{k}") == "Active" for r in sub) for k in REASONS}
    any_named = sum(any(r.get(f"clocks_event_reasons.{k}") == "Active" for k in REASONS) for r in sub)
    return {"busy": len(busy), "top_mhz": top, "sub_boost": len(sub), "sub_boost_named": any_named, "reasons": named,
            "clocks_mhz": sorted({int(r["clocks.current.sm [MHz]"]) for r in busy})}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    rep = {name: summary(f) for name, f in (a.split("=", 1) for a in argv[1:])}
    sub = sum(v["sub_boost"] for v in rep.values())
    rep["all"] = {"sub_boost": sub, "sub_boost_named_share": sum(v["sub_boost_named"] for v in rep.values()) / sub
                  if sub else None}
    Path(argv[0]).write_text(json.dumps(rep, indent=1) + "\n")
    for k, v in rep.items():
        print(k, json.dumps(v))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
