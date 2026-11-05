"""Queue 24's D18c stall summary, rerun offline on the saved reports (N5 E41): the queue's inline stalls() read every
row of the details CSV, and `--set basic` adds the Speed Of Light section, whose 'DRAM Frequency' is in 'Ghz': the
step exited before writing d18c_<m>.json. This one reads only the requested metrics (the queue's MET), converts
units through tools/launch_histogram.SCALE and keeps the queue's JSON keys and missing-metric / zero-denominator rules.

  python3 research/n5/results/q24/stall_sum.py 1.5b 3b"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
from launch_histogram import SCALE, _num  # noqa: E402

S = "smsp__average_warps_issue_stalled_"
MET = ["gpu__time_duration.sum", "smsp__inst_executed.sum", "smsp__average_warp_latency_per_inst_issued.ratio"] + [
    f"{S}{r}_per_issue_active.ratio" for r in ("no_instruction", "long_scoreboard", "short_scoreboard", "barrier", "wait",
                                               "math_pipe_throttle", "mio_throttle", "lg_throttle", "branch_resolving",
                                               "imc_miss", "not_selected")]


def short(name: str) -> str:
    return name.replace(S, "stall_").replace("_per_issue_active.ratio", "")


def summarize(m: str) -> dict:
    out: dict = {}
    for v, k in (("def", "decode_tiled_quant_kernel"), ("dt1f0", "kv1_quant")):
        row: dict = {}
        for r in csv.DictReader(open(ROOT / f"profiles/q24/ncu_stall_{m}_{v}.details.csv")):
            name = r["Metric Name"]
            if k not in r["Kernel Name"] or name not in MET:
                continue
            u = r["Metric Unit"].strip()
            if name.endswith(".ratio") or name == "smsp__inst_executed.sum":  # per issue / per instruction, or a count
                x = _num(r["Average"])
            elif u in SCALE:  # the duration: to microseconds
                x = _num(r["Average"]) * SCALE[u] * 1e6
            else:
                sys.exit(f"{m} {v}: ncu unit not understood for {name}: {u!r}")
            row[short(name)] = round(x, 4)
            row["calls"] = int(r["Invocations"])
        missing = {short(n) for n in MET} - set(row)
        if missing:
            sys.exit(f"{m} {v}: {k} lacks {sorted(missing)}")
        out["dt1" if v == "def" else "kv1"] = row
    out["ratio_dt1_over_kv1"] = {k: (round(out["dt1"][k] / out["kv1"][k], 3) if out["kv1"][k] else None)
                                 for k in sorted(out["dt1"]) if k != "calls"}
    return out


for m in sys.argv[1:]:
    out = summarize(m)
    json.dump(out, open(ROOT / f"research/n5/results/q24/d18c_{m}.json", "w"), indent=1)
    top = sorted(((k, v) for k, v in out["dt1"].items() if k.startswith("stall_")), key=lambda kv: -kv[1])[:4]
    rt = out["ratio_dt1_over_kv1"]
    print(f"D18c {m}: DT1 {out['dt1']['gpu__time_duration.sum']} us vs kv1 {out['kv1']['gpu__time_duration.sum']} us; "
          f"DT1's top stalls (per issue) {top}; DT1 / kv1: no_instruction {rt['stall_no_instruction']}, "
          f"long_scoreboard {rt['stall_long_scoreboard']}, inst {rt['smsp__inst_executed.sum']}")
