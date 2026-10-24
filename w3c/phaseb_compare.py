#!/usr/bin/env python3
"""Record an exact before/after delta between two Phase-B quality JSON files."""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("out")
    a = ap.parse_args()
    old, new = json.load(open(a.old)), json.load(open(a.new))
    by_old = {r["name"]: r for r in old["results"]}
    metrics = ("max_abs", "cos_mean", "rel_p50", "rel_p99", "energy")
    rows = []
    for row in new["results"]:
        before = by_old[row["name"]]
        rows.append({"name": row["name"], "delta": {m: row[m] - before[m] for m in metrics}})
    out = {"old": os.path.abspath(a.old), "new": os.path.abspath(a.new), "rows": rows,
           "max_abs_energy_delta": max(abs(r["delta"]["energy"]) for r in rows)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
