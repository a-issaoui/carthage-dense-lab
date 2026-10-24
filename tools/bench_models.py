#!/usr/bin/env python3
"""Interleaved, reproducible native decode benchmarks for local CBIN models.

Every invocation is retained verbatim in the JSON report.  Interleaving avoids
giving one format all of the cold or hot GPU runs.  The native benchmark itself
does three repetitions and reports its best measurement; this driver reports
the distribution across independent processes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import random
import statistics
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def capture(command: list[str], *, env: dict[str, str] | None = None) -> str:
    return subprocess.run(command, cwd=ROOT, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env).stdout.strip()


def optional_capture(command: list[str]) -> dict:
    """Capture diagnostic metadata without invalidating completed measurements."""
    proc = subprocess.run(command, cwd=ROOT, check=False, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {"command": command, "returncode": proc.returncode, "output": proc.stdout.strip()}


def write_checkpoint(path: Path, metadata: dict, records: list[dict], summaries: list[dict] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    report = {"metadata": metadata, "summaries": summaries or [], "records": records,
              "complete": summaries is not None}
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def interleaved_order(models, variants, runs: int, seed: int):
    """Return randomized complete rounds, never an accidentally thermally grouped global shuffle."""
    rng = random.Random(seed)
    cells = [(model, variant) for model in models for variant in variants]
    order = []
    for _ in range(runs):
        round_order = cells.copy()
        rng.shuffle(round_order)
        order.extend(round_order)
    return order


def report_model_path(model: Path) -> str:
    """Use stable repository-relative names while permitting read-only external artifacts."""
    try:
        return str(model.relative_to(ROOT))
    except ValueError:
        return str(model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--mode", choices=("bench", "decodebench"), default="bench")
    ap.add_argument("--inner-reps", type=int, default=5, help="native repetitions for decodebench")
    ap.add_argument("--variant", action="append", default=[], metavar="NAME:KEY=VALUE,...",
                    help="benchmark an environment variant; repeat for paired A/B configurations")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("--runs must be positive")

    exe = ROOT / "build/carthage-native"
    models = [(ROOT / p).resolve() if not p.is_absolute() else p.resolve() for p in args.models]
    for path in [exe, *models]:
        if not path.is_file():
            ap.error(f"missing file: {path}")

    variants: list[tuple[str, dict[str, str]]] = []
    if not args.variant:
        variants.append(("base", {}))
    for spec in args.variant:
        name, sep, assignments = spec.partition(":")
        if not sep or not name or not assignments:
            ap.error(f"bad --variant {spec!r}; expected NAME:KEY=VALUE,...")
        values = {}
        for item in assignments.split(","):
            key, eq, value = item.partition("=")
            if not eq or not key.startswith("CARTHAGE_"):
                ap.error(f"bad variant assignment {item!r}; only CARTHAGE_*=... is allowed")
            values[key] = value
        variants.append((name, values))
    if len({name for name, _ in variants}) != len(variants):
        ap.error("variant names must be unique")

    metadata = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cwd": str(ROOT),
        "host": platform.node(),
        "platform": platform.platform(),
        "seed": args.seed,
        "prompt_tokens": args.prompt,
        "mode": args.mode,
        "decode_tokens": args.tokens,
        "runs_per_model": args.runs,
        "inner_reps": args.inner_reps if args.mode == "decodebench" else None,
        "environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("CARTHAGE_")},
        "variants": [{"name": name, "environment": env} for name, env in variants],
        "gpu": optional_capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.mem",
                                 "--format=csv,noheader,nounits"]),
        "native_sha256": capture(["sha256sum", str(exe)]).split()[0],
    }
    # Randomize *within* each complete round.  A single global shuffle can legally (and did, with seed 20261019 for
    # two variants) put every A run before every B run, defeating the thermal-drift control promised by this tool.
    order = interleaved_order(models, variants, args.runs, args.seed)
    records: list[dict] = []
    for sequence, (model, (variant_name, variant_values)) in enumerate(order):
        command = [str(exe), args.mode, str(model), str(args.prompt), str(args.tokens)]
        if args.mode == "decodebench":
            command.append(str(args.inner_reps))
        child_env = dict(os.environ)
        child_env.update(variant_values)
        raw = capture(command, env=child_env)
        result = json.loads(raw.splitlines()[-1])
        record = {
            "sequence": sequence,
            "model": report_model_path(model),
            "variant": variant_name,
            "environment": variant_values,
            "command": command,
            "result": result,
        }
        records.append(record)
        print(json.dumps(record, sort_keys=True), flush=True)
        write_checkpoint(args.out, metadata, records)

    summaries = []
    for model in models:
        for variant_name, variant_values in variants:
            name = report_model_path(model)
            rows = [r["result"] for r in records if r["model"] == name and r["variant"] == variant_name]
            key = f"tg{args.tokens}_tok_s"
            vals = [float(r[key]) for r in rows]
            summaries.append({
                "model": name,
                "variant": variant_name,
                "environment": variant_values,
                "runs": len(vals),
                "decode_tok_s_median": statistics.median(vals),
                "decode_tok_s_min": min(vals),
                "decode_tok_s_max": max(vals),
                "decode_tok_s_mean": statistics.fmean(vals),
                "raw_decode_tok_s": vals,
                "weights_mb": rows[0]["weights_mb"],
                "vram_used_mb": max(float(r["vram_used_mb"]) for r in rows),
            })

    write_checkpoint(args.out, metadata, records, summaries)
    print("SUMMARY")
    for row in sorted(summaries, key=lambda x: -x["decode_tok_s_median"]):
        print(f"{row['decode_tok_s_median']:8.2f} tok/s  {row['model']} [{row['variant']}]")


if __name__ == "__main__":
    main()
