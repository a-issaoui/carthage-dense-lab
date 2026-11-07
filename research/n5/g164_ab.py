#!/usr/bin/env python3
"""N5 G164 / G165: paired one-row decode A/B on one model (build/carthage-native vprof MODEL 1 ITERS same CONTEXT), the
configurations interleaved run by run so a slow drift (clocks, temperature) falls on all of them alike. One discarded
warm-up run first (E61: a short run can start before the boost clock). GPU: under tools/measuring_lock.py.

  python3 research/n5/g164_ab.py MODEL.cbin OUT.json --arm NAME:K=V,K=V [--arm ...] [--reps 5] [--iters 50] [--context 128]

Each --arm is a configuration (environment over the default), the first being the base; NAME: alone = the default
environment. Every variable any arm sets is removed from the inherited environment first. Queue 41 ran fixed arms
(base / g165 / pf / both) on PF v1, which PF v2 replaced (default off), so the arms are now always explicit (Codex
r1 #2). Writes {arm: {"ms": [runs], "median": ms, "env": ..., "over_base": ..., "selection": [lines]}} with the model,
reps and base. "selection" holds the engine's dispatch lines (the PF depth taken / declined, a launcher's refusal: N5 E72,
the 1.5B's refusal was inferred from its ratio in queue 42a); they depend only on stable inputs, so a run whose lines
differ from its arm's first run fails."""
import argparse
import json
import os
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESERVED = {"model", "reps", "base"}  # the output's metadata keys (Codex r1 #4)


def arm(text: str) -> tuple[str, dict]:
    name, sep, kv = text.partition(":")
    pairs = [p.split("=", 1) for p in kv.split(",") if p]
    if not name or not sep or name in RESERVED or any(len(p) != 2 or not p[0] for p in pairs):  # Codex r1 #3 / #4
        raise argparse.ArgumentTypeError(f"--arm NAME:K=V,K=V, got {text!r}")
    return name, dict(pairs)


SELECTION = re.compile(r"^carthage: (GEMV PF |.* is enabled but its launcher refused)")


def vprof(model: Path, iters: int, context: int, extra: dict, owned: set) -> tuple[float, list[str]]:
    env = {k: v for k, v in os.environ.items() if k not in owned} | extra
    r = subprocess.run([str(ROOT / "build/carthage-native"), "vprof", str(model), "1", str(iters), "same", str(context)],
                       env=env, capture_output=True, text=True, timeout=600)
    m = re.search(r'"ms": ([0-9.]+)', r.stdout)
    if r.returncode or not m:
        raise SystemExit(f"vprof failed (rc {r.returncode}): {r.stderr[-500:]}")
    return float(m.group(1)), sorted(s for s in r.stderr.splitlines() if SELECTION.match(s))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--arm", type=arm, action="append", required=True)
    a = ap.parse_args(argv)
    configs = dict(a.arm)
    if len(configs) != len(a.arm) or len(configs) < 2:
        ap.error("at least two arms, with distinct names")
    owned = {k for e in configs.values() for k in e}
    base = next(iter(configs))
    vprof(a.model, a.iters, a.context, {}, owned)  # warm-up, discarded
    runs, sel = {c: [] for c in configs}, {}
    for _ in range(a.reps):
        for c, extra in configs.items():
            ms, lines = vprof(a.model, a.iters, a.context, extra, owned)
            if sel.setdefault(c, lines) != lines:
                raise SystemExit(f"arm {c}: the dispatch lines changed between runs: {sel[c]} -> {lines}")
            runs[c].append(ms)
    res = {c: {"ms": v, "median": st.median(v), "env": configs[c], "selection": sel[c]} for c, v in runs.items()}
    for c in configs:
        res[c]["over_base"] = round(res[c]["median"] / res[base]["median"], 4)
    a.out.write_text(json.dumps({"model": str(a.model), "reps": a.reps, "base": base, **res}, indent=1) + "\n")
    print(json.dumps({c: (round(r["median"], 4), r["over_base"]) for c, r in res.items() if c in configs}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
