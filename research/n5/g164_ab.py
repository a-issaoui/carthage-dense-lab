#!/usr/bin/env python3
"""N5 G164 / G165: paired one-row decode A/B on one model (build/carthage-native vprof MODEL 1 ITERS same CONTEXT), the
configurations interleaved run by run so a slow drift (clocks, temperature) falls on all of them alike. One discarded
warm-up run first (E61: a short run can start before the boost clock). GPU: under tools/measuring_lock.py.

  python3 research/n5/g164_ab.py MODEL.cbin OUT.json [--reps 5] [--iters 50] [--context 128]

Configurations (environment over the default): base = CARTHAGE_GEMV_PF=0 CARTHAGE_TRI1_NC1=0 (master's launches), g165 =
CARTHAGE_GEMV_PF=0, pf = CARTHAGE_TRI1_NC1=0, both = the default. Writes {config: {"ms": [runs], "median": ms}} plus
each config's median over base's."""
import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = {"base": {"CARTHAGE_GEMV_PF": "0", "CARTHAGE_TRI1_NC1": "0"}, "g165": {"CARTHAGE_GEMV_PF": "0"},
           "pf": {"CARTHAGE_TRI1_NC1": "0"}, "both": {}}


def vprof(model: Path, iters: int, context: int, extra: dict) -> float:
    env = {k: v for k, v in os.environ.items() if k not in ("CARTHAGE_GEMV_PF", "CARTHAGE_TRI1_NC1")} | extra
    r = subprocess.run([str(ROOT / "build/carthage-native"), "vprof", str(model), "1", str(iters), "same", str(context)],
                       env=env, capture_output=True, text=True, timeout=600)
    m = re.search(r'"ms": ([0-9.]+)', r.stdout)
    if r.returncode or not m:
        raise SystemExit(f"vprof failed (rc {r.returncode}): {r.stderr[-500:]}")
    return float(m.group(1))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--context", type=int, default=128)
    a = ap.parse_args(argv)
    vprof(a.model, a.iters, a.context, {})  # warm-up, discarded
    runs = {c: [] for c in CONFIGS}
    for _ in range(a.reps):
        for c, extra in CONFIGS.items():
            runs[c].append(vprof(a.model, a.iters, a.context, extra))
    res = {c: {"ms": v, "median": st.median(v)} for c, v in runs.items()}
    for c in CONFIGS:
        res[c]["over_base"] = round(res[c]["median"] / res["base"]["median"], 4)
    a.out.write_text(json.dumps({"model": str(a.model), "reps": a.reps, **res}, indent=1) + "\n")
    print(json.dumps({c: (round(r["median"], 4), r["over_base"]) for c, r in res.items() if c in CONFIGS}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
