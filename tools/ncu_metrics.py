#!/usr/bin/env python3
"""Per-kernel ncu metrics from a `--page details --csv` export, as JSON (N5 E41 / E45: one summarizer in tools/, in place
of each queue's inline or results-dir copy).

  python3 tools/ncu_metrics.py CSV --kernel NAME=SUBSTRING [--kernel ...] --metrics M1,M2,... [--ratio R=A/B ...] --out JSON
  python3 tools/ncu_metrics.py CSV --all --metrics ... --out JSON     every kernel instantiation of the report, keyed
                                                                      by its short name and template arguments (N5 A19);
                                                                      with --total also "_total": each counter metric
                                                                      (.sum) summed as average x invocations

For each NAME, the rows whose kernel name contains SUBSTRING give each requested metric's "Average" over the profiled
invocations, plus "calls" (invocations) and "grid". Only the requested metrics are read (E41: --set basic adds sections
whose units, e.g. 'Ghz', mean nothing here). A duration becomes microseconds and a byte count bytes, through
tools/launch_histogram.SCALE (E39); counts, cycles and ratios are kept as printed. A requested metric missing for a
kernel, a kernel matching no row, or a unit not understood exits 1 without writing JSON. --ratio R=A/B adds R = A / B per
kernel (A and B requested metrics; a zero B gives null, which pred_check reads as unmeasured)."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from launch_histogram import SCALE, _num  # noqa: E402

PLAIN = {"", "cycle", "inst", "warp", "block", "thread", "register/thread", "SM", "sector", "request", "byte/block"}
TIME = {"nsecond", "usecond", "msecond", "second", "ns", "us", "ms", "s"}


def convert(value: str, unit: str, metric: str) -> float:
    u = unit.strip()
    if metric.endswith((".ratio", ".pct")) or u in PLAIN or u == "%":
        return _num(value)
    if u in SCALE:
        return _num(value) * SCALE[u] * (1e6 if u in TIME else 1)
    raise ValueError(f"{metric}: unit not understood: {unit!r}")


def summarize(rows: list[dict], kernels: dict[str, str], metrics: list[str]) -> dict:
    out: dict = {}
    for name, sub in kernels.items():
        got: dict = {}
        for r in rows:
            if sub not in r["Kernel Name"] or r["Metric Name"] not in metrics:
                continue
            if r["Metric Name"] in got:  # Codex q25 #4: two kernels match one selector; never keep the last silently
                raise ValueError(f"{name} ({sub!r}): {r['Metric Name']} matches more than one kernel row")
            got[r["Metric Name"]] = round(convert(r["Average"], r["Metric Unit"], r["Metric Name"]), 6)
            got["calls"] = int(r["Invocations"])
            got["grid"] = r["Grid Size"]
        missing = [m for m in metrics if m not in got]
        if missing:
            raise ValueError(f"{name} ({sub!r}): missing {missing}" if got else f"{name}: no row matches {sub!r}")
        out[name] = got
    return out


def summarize_all(rows: list[dict], metrics: list[str]) -> dict:
    """N5 A19: every kernel launch configuration of the report, keyed 'name<targs>@grid' (one instantiation can run
    with several grids in one pass, e.g. the pair GEMV for gate / up and for q / k), each metric read exactly once per
    configuration; a duplicate or a missing metric refuses."""
    out: dict = {}
    ident: dict[tuple, str] = {}
    blocks: dict[str, str] = {}
    for r in rows:  # every launch configuration is registered, requested metrics or not (Codex q32 #1)
        idn = (r["Kernel Name"], r["Grid Size"])
        if idn not in ident:
            base = r["Kernel Name"].replace("(anonymous namespace)::", "").replace("<unnamed>::", "")
            key = f"{base.replace('void ', '', 1).split('(', 1)[0].strip()}@{r['Grid Size'].replace(' ', '')}"
            if key in out:  # two overloads with one short name and grid
                key = f"{key}#{sum(k == key or k.startswith(key + '#') for k in out)}"
            ident[idn] = key  # every key holds '@': it can never be '_total' (Codex q32 #2)
            out[key] = {"calls": int(r["Invocations"]), "grid": r["Grid Size"]}
            blocks[key] = r.get("Block Size", "")
        elif blocks[ident[idn]] != r.get("Block Size", ""):  # Codex q32 #4: one name and grid, two block sizes
            raise ValueError(f"{ident[idn]}: two block sizes for one kernel and grid")
        if r["Metric Name"] not in metrics:
            continue
        got = out[ident[idn]]
        if r["Metric Name"] in got:
            raise ValueError(f"{ident[idn]}: {r['Metric Name']} appears twice for one launch configuration")
        got[r["Metric Name"]] = round(convert(r["Average"], r["Metric Unit"], r["Metric Name"]), 6)
    for key, got in out.items():
        missing = [m for m in metrics if m not in got]
        if missing:
            raise ValueError(f"{key}: missing {missing}")
    return out


def add_ratios(res: dict, ratios: list[str]) -> None:
    for spec in ratios:
        name, expr = spec.split("=", 1)
        a, b = expr.split("/", 1)
        for got in res.values():
            got[name] = round(got[a] / got[b], 6) if got[b] else None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Per-kernel ncu metrics from a details CSV, as JSON")
    ap.add_argument("csv", type=Path)
    ap.add_argument("--kernel", action="append", default=[], help="NAME=SUBSTRING of the demangled kernel name")
    ap.add_argument("--all", action="store_true", help="every kernel instantiation in the report (A19)")
    ap.add_argument("--total", action="store_true", help="add _total: each .sum metric as sum(average x calls)")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--ratio", action="append", default=[], help="R=A/B: a derived ratio of two requested metrics")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.unlink(missing_ok=True)  # Codex q25 #1: a failed run leaves no earlier run's JSON behind
    if bool(a.kernel) == a.all:
        ap.error("give either --kernel NAME=SUBSTRING (one or more) or --all")
    try:
        rows = list(csv.DictReader(a.csv.open()))
        if a.all:
            res = summarize_all(rows, a.metrics.split(","))
        else:
            res = summarize(rows, dict(k.split("=", 1) for k in a.kernel), a.metrics.split(","))
        if not res:  # Codex q31 #1: no kernel rows is no measurement, never totals of zero
            raise ValueError("no kernel rows in the report")
        add_ratios(res, a.ratio)  # Codex q31 r2 #2: per kernel, before _total (which holds only the .sum metrics)
        if a.total:
            res["_total"] = {m: round(sum(v[m] * v["calls"] for v in res.values()), 6)
                             for m in a.metrics.split(",") if m.endswith(".sum")}
    except (ValueError, KeyError, OSError) as exc:
        print(f"ncu_metrics: {exc}")
        return 1
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
