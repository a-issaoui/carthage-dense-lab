#!/usr/bin/env python3
"""Paired, thermally interleaved prompt-processing (prefill / TTFT) A/B for one model.

Each round runs every variant once, in a shuffled order, as a separate `carthage-native prefillprof` process over all
prompt lengths. The first variant is the baseline; every other variant gets a per-length, per-round paired time ratio
(candidate / baseline, lower is better) with a bootstrap CI. One discarded warm-up process precedes the rounds; the run
re-executes itself under tools/measuring_lock.py; the accepted launch flags of a known artifact are applied unless the
caller sets them; per-process GPU telemetry, hashes and raw rows are retained.

    python3 tools/bench_prefill.py models/cbin/MODEL.cbin --variant pa1:CARTHAGE_PA2=0 --variant pa2:CARTHAGE_PA2=1 \\
        --lengths 128,512,1024,2048,4096 --runs 5 --out reports/performance/pa2_prefill_ab.json

A variant value BINARY=PATH runs that carthage-native build instead of build/carthage-native (A/B of a code change
with no runtime flag, e.g. a build of the previous commit); its SHA-256 is recorded.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.bench_stats import carthage_env, ensure_locked, gpu_telemetry, launch_env, paired_summary  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    """Atomic replace: an interrupted checkpoint leaves the previous one, never a truncated file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def parse_variant(spec: str) -> tuple[str, dict[str, str]]:
    name, sep, assignments = spec.partition(":")
    if not sep or not name:
        raise ValueError(f"bad --variant {spec!r}; expected NAME:KEY=VALUE,... (or NAME: for no change)")
    values = {}
    for item in filter(None, assignments.split(",")):
        key, eq, value = item.partition("=")
        if not eq or not (key.startswith("CARTHAGE_") or key == "BINARY"):
            raise ValueError(f"bad variant assignment {item!r}; only CARTHAGE_*=... or BINARY=... is allowed")
        values[key] = value
    return name, values


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path)
    ap.add_argument("--variant", action="append", required=True, metavar="NAME:KEY=VALUE,...")
    ap.add_argument("--lengths", default="128,512,1024,2048,4096")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--inner-reps", type=int, default=3, help="prefillprof repetitions per process (median reported)")
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20261025)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    try:
        variants = [parse_variant(v) for v in args.variant]
    except ValueError as exc:
        ap.error(str(exc))
    if len(variants) < 2 or len({n for n, _ in variants}) != len(variants):
        ap.error("need at least two uniquely named variants")
    if args.runs < 1 or args.inner_reps < 1 or args.chunk < 1:
        ap.error("--runs, --inner-reps and --chunk must be positive")
    unlocked = ensure_locked("bench_prefill")

    exe = ROOT / "build/carthage-native"
    model = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model
    lengths = [int(x) for x in args.lengths.split(",")]
    command = [str(exe), "prefillprof", str(model), args.lengths, str(args.inner_reps), str(args.chunk)]

    def run(values: dict[str, str]) -> tuple[list[dict], dict, dict]:
        values = dict(values)
        binary = values.pop("BINARY", None)
        env = launch_env(model, os.environ, values)
        before = gpu_telemetry()
        cmd = [str(Path(binary).resolve()), *command[1:]] if binary else command
        out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout
        rows = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
        if [r["S"] for r in rows] != lengths:
            raise RuntimeError(f"unexpected prefillprof output:\n{out}")
        return rows, before, gpu_telemetry()

    args.out.parent.mkdir(parents=True, exist_ok=True)  # before any measurement: an unwritable path fails first
    report = {"metadata": {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "command": command,
        "model_sha256": sha256(model), "native_sha256": sha256(exe), "runs": args.runs, "seed": args.seed,
        "measuring_lock_held": not unlocked,
        "variants": [{"name": n, "environment": carthage_env(launch_env(model, os.environ, v)),
                      "binary_sha256": sha256(Path(v["BINARY"]).resolve()) if "BINARY" in v else None}
                     for n, v in variants],
        "method": "rounds of shuffled variants, one prefillprof process each (median of inner reps after one warm-up "
                  "rep); prefill_ms includes the final logits D2H; ttft adds the host greedy argmax"},
        "warmup": run(variants[0][1])[0], "records": [], "summary": {}, "complete": False}
    rng = random.Random(args.seed)
    for rnd in range(args.runs):
        order = list(variants)
        rng.shuffle(order)
        for name, values in order:
            rows, before, after = run(values)
            report["records"].append({"round": rnd, "variant": name, "rows": rows, "gpu_before": before,
                                      "gpu_after": after})
            write_json(args.out, report)  # checkpoint ("complete": false)
            print(json.dumps({"round": rnd, "variant": name,
                              "prefill_ms": {r["S"]: r["prefill_ms_median"] for r in rows}}), flush=True)
    base = variants[0][0]
    for S in lengths:
        t = {(r["round"], r["variant"]): next(x["prefill_ms_median"] for x in r["rows"] if x["S"] == S)
             for r in report["records"]}
        tok = {(r["round"], r["variant"]): next(x["first_token"] for x in r["rows"] if x["S"] == S)
               for r in report["records"]}
        entry = {"median_ms": {n: statistics.median(t[(i, n)] for i in range(args.runs)) for n, _ in variants},
                 "first_tokens": {n: sorted({tok[(i, n)] for i in range(args.runs)}) for n, _ in variants}}
        for name, _ in variants[1:]:
            entry[f"{name}_vs_{base}"] = paired_summary([t[(i, base)] for i in range(args.runs)],
                                                        [t[(i, name)] for i in range(args.runs)],
                                                        higher_is_better=False, seed=args.seed)
        report["summary"][str(S)] = entry
    report["complete"] = True
    write_json(args.out, report)
    for S in lengths:
        e = report["summary"][str(S)]
        line = "  ".join(f"{n} {e['median_ms'][n]:9.1f} ms" for n, _ in variants)
        for name, _ in variants[1:]:
            p = e[f"{name}_vs_{base}"]
            line += f"  | {name}/{base} time x{p['ratio_median']:.4f} CI [{p['ratio_ci95'][0]:.4f}, {p['ratio_ci95'][1]:.4f}]"
        print(f"S={S:5d}  {line}")


if __name__ == "__main__":
    main()
