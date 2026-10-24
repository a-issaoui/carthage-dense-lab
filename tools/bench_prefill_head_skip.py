#!/usr/bin/env python3
"""Thermally interleaved A/B benchmark for skipping dead intermediate prefill heads.

The accepted launch configuration of a known artifact is applied before every engine
process starts (caller-set CARTHAGE_* values win).  This tool measures prompt
prefill/TTFT only; it intentionally reports no decode throughput claim.  One
discarded warm-up process precedes the timed rounds; every round runs both arms in
a shuffled order and the summary reports the per-round paired ratio with a
bootstrap CI.  The run re-executes itself under tools/measuring_lock.py.  Every
native JSON row, environment and per-process GPU telemetry is retained.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.bench_stats import carthage_env, ensure_locked, gpu_telemetry, launch_env, paired_summary  # noqa: E402

DEFAULT_MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin"


def capture(command: list[str], *, env: dict[str, str] | None = None, check: bool = True) -> str:
    proc = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    if check and proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command, proc.stdout)
    return proc.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--lengths", default="128,512,1024,2048,4096")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--inner-reps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261024)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.runs < 1 or args.inner_reps < 1 or args.chunk < 1:
        parser.error("--runs, --inner-reps, and --chunk must be positive")
    unlocked = ensure_locked("bench_prefill_head_skip")

    exe = ROOT / "build/carthage-native"
    model = args.model if args.model.is_absolute() else ROOT / args.model
    model = model.resolve()
    for path in (exe, model):
        if not path.is_file():
            parser.error(f"missing file: {path}")

    metadata = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": platform.node(),
        "platform": platform.platform(),
        "git_sha": capture(["git", "rev-parse", "HEAD"]),
        "native_sha256": sha256(exe),
        "model": str(model),
        "model_sha256": sha256(model),
        "lengths": args.lengths,
        "chunk": args.chunk,
        "runs": args.runs,
        "inner_reps": args.inner_reps,
        "seed": args.seed,
        "measuring_lock_held": not unlocked,
        "launch_environment": carthage_env(launch_env(model, os.environ, {})),
        "gpu": capture(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,clocks.current.memory,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=False,
        ),
    }
    report: dict = {"metadata": metadata, "records": [], "summaries": [], "complete": False}
    checkpoint(args.out, report)

    variants = [("historical", "0"), ("skip_intermediate_head", "1")]
    rng = random.Random(args.seed)
    command = [str(exe), "prefillprof", str(model), args.lengths, str(args.inner_reps), str(args.chunk)]
    report["warmup_output"] = capture(command, env=launch_env(model, os.environ, {}))  # discarded: clocks / caches
    for round_index in range(args.runs):
        order = variants.copy()
        rng.shuffle(order)
        for sequence_in_round, (name, enabled) in enumerate(order):
            env = launch_env(model, os.environ, {"CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD": enabled})
            telemetry_before = gpu_telemetry()
            command = [
                str(exe),
                "prefillprof",
                str(model),
                args.lengths,
                str(args.inner_reps),
                str(args.chunk),
            ]
            raw = capture(command, env=env)
            rows = [json.loads(line) for line in raw.splitlines() if line.startswith("{")]
            if len(rows) != len(args.lengths.split(",")):
                raise RuntimeError(f"expected one JSON row per prompt length, got {len(rows)}:\n{raw}")
            record = {
                "round": round_index,
                "sequence_in_round": sequence_in_round,
                "variant": name,
                "environment": carthage_env(env),
                "command": command,
                "gpu_before": telemetry_before,
                "gpu_after": gpu_telemetry(),
                "results": rows,
                "raw_output": raw,
            }
            report["records"].append(record)
            checkpoint(args.out, report)
            print(json.dumps(record, sort_keys=True), flush=True)

    lengths = [int(value) for value in args.lengths.split(",")]
    for length in lengths:
        by_variant: dict[str, dict] = {}
        for name, _ in variants:
            rows = [
                result
                for record in report["records"]
                if record["variant"] == name
                for result in record["results"]
                if int(result["S"]) == length
            ]
            prefill = [float(row["prefill_ms_median"]) for row in rows]
            ttft = [float(row["ttft_ms_median"]) for row in rows]
            by_variant[name] = {
                "runs": len(rows),
                "prefill_ms_median": statistics.median(prefill),
                "prefill_ms_min": min(prefill),
                "prefill_ms_max": max(prefill),
                "prefill_tok_s_median": 1000.0 * length / statistics.median(prefill),
                "ttft_ms_median": statistics.median(ttft),
                "raw_prefill_ms": prefill,
                "raw_ttft_ms": ttft,
            }
        old = by_variant["historical"]["prefill_ms_median"]
        new = by_variant["skip_intermediate_head"]["prefill_ms_median"]
        per_round = {(r["round"], r["variant"]): float(x["prefill_ms_median"])
                     for r in report["records"] for x in r["results"] if int(x["S"]) == length}
        paired = paired_summary([per_round[(i, "historical")] for i in range(args.runs)],
                                [per_round[(i, "skip_intermediate_head")] for i in range(args.runs)],
                                higher_is_better=False, seed=args.seed)
        report["summaries"].append(
            {
                "S": length,
                "chunk": args.chunk,
                "variants": by_variant,
                "prefill_speedup": old / new,
                "prefill_time_reduction_percent": 100.0 * (old - new) / old,
                "paired_prefill_ms_ratio": paired,
            }
        )

    report["complete"] = True
    checkpoint(args.out, report)
    print("SUMMARY")
    for row in report["summaries"]:
        old = row["variants"]["historical"]["prefill_ms_median"]
        new = row["variants"]["skip_intermediate_head"]["prefill_ms_median"]
        print(
            f"S={row['S']:4d}  {old:9.3f} -> {new:9.3f} ms  "
            f"{row['prefill_speedup']:.4f}x ({row['prefill_time_reduction_percent']:+.2f}%)  paired time ratio "
            f"{row['paired_prefill_ms_ratio']['ratio_median']:.4f} CI95 {row['paired_prefill_ms_ratio']['ratio_ci95']}"
        )


if __name__ == "__main__":
    main()
