#!/usr/bin/env python3
"""Interleaved, reproducible native decode benchmarks for local CBIN models.

Every invocation is retained verbatim in the JSON report.  Interleaving avoids
giving one format all of the cold or hot GPU runs.  The default ``decodebench``
mode decodes from a real prefilled context of ``--prompt`` tokens and reports
the median of its inner repetitions plus per-token median/p95.  The legacy
``bench`` mode reports the best of three repetitions and decodes from a 1-token
prompt (its ``--prompt`` only labels the prefill measurement).

Each child process receives the accepted launch flags of a known artifact
(runtime/production_config.py) unless the caller sets them explicitly; the
effective CARTHAGE_* environment of every run is recorded.  ``--warmup``
discarded processes run first.  With two or more variants the first variant is
the baseline and every other one gets a paired per-round ratio with a bootstrap
CI.  A variant may name its own executable (``EXE=path``, N5 D18b): a paired
A/B of two builds, e.g. a change against its parent commit's binary.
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
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.bench_stats import (carthage_env, device_state, ensure_locked, file_sha256,  # noqa: E402
                               foreign_compute_pids, gpu_telemetry, launch_env, paired_summary)


def capture(command: list[str], *, env: dict[str, str] | None = None) -> str:
    return subprocess.run(command, cwd=ROOT, check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env).stdout.strip()


def optional_capture(command: list[str]) -> dict:
    """Capture diagnostic metadata without invalidating completed measurements."""
    try:
        proc = subprocess.run(command, cwd=ROOT, check=False, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as exc:  # e.g. no nvidia-smi: diagnostic metadata, not a reason to measure nothing
        return {"command": command, "returncode": None, "output": f"{type(exc).__name__}: {exc}"}
    return {"command": command, "returncode": proc.returncode, "output": proc.stdout.strip()}


def write_checkpoint(path: Path, metadata: dict, records: list[dict], summaries: list[dict] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    report = {"metadata": metadata, "summaries": summaries or [], "records": records,
              "complete": summaries is not None}
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_variant(spec: str) -> tuple[str, dict[str, str], Path | None]:
    """NAME:KEY=VALUE,... -> (name, CARTHAGE_* environment, executable or None); EXE=path names another build."""
    name, sep, assignments = spec.partition(":")
    if not sep or not name or not assignments:
        raise ValueError(f"bad --variant {spec!r}; expected NAME:KEY=VALUE,...")
    values: dict[str, str] = {}
    exe: Path | None = None
    for item in assignments.split(","):
        key, eq, value = item.partition("=")
        if eq and key == "EXE" and value and exe is None:
            exe = Path(value).resolve()
        elif eq and key.startswith("CARTHAGE_"):
            values[key] = value
        else:
            raise ValueError(f"bad variant assignment {item!r}; only CARTHAGE_*=... and one EXE=path are allowed")
    return name, values, exe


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


def changed_models(models: list[Path], recorded: list[dict]) -> list[str]:
    """Paths of the models whose sha256 differs from the one recorded before the runs (Codex E40 r2 #1)."""
    return [row["path"] for m, row in zip(models, recorded, strict=True) if file_sha256(m) != row["sha256"]]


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
    ap.add_argument("--mode", choices=("bench", "decodebench"), default="decodebench")
    ap.add_argument("--warmup", type=int, default=1, help="discarded warm-up processes before the timed rounds")
    ap.add_argument("--inner-reps", type=int, default=5, help="native repetitions for decodebench")
    ap.add_argument("--variant", action="append", default=[], metavar="NAME:KEY=VALUE,...",
                    help="benchmark an environment variant (CARTHAGE_*=..., or EXE=path for another build); "
                         "repeat for paired A/B configurations")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    unlocked = ensure_locked("bench_models")
    if args.runs < 1 or args.warmup < 0:
        ap.error("--runs must be positive and --warmup non-negative")

    exe = ROOT / "build/carthage-native"
    models = [(ROOT / p).resolve() if not p.is_absolute() else p.resolve() for p in args.models]
    for path in [exe, *models]:
        if not path.is_file():
            ap.error(f"missing file: {path}")

    variants: list[tuple[str, dict[str, str]]] = []
    exes: dict[str, Path] = {}  # variant name -> its executable (default: build/carthage-native)
    if not args.variant:
        variants.append(("base", {}))
    for spec in args.variant:
        try:
            name, values, vexe = parse_variant(spec)
        except ValueError as e:
            ap.error(str(e))
        if vexe is not None:
            if not vexe.is_file():
                ap.error(f"missing file: {vexe}")
            exes[name] = vexe
        variants.append((name, values))
    if len({name for name, _ in variants}) != len(variants):
        ap.error("variant names must be unique")

    metadata = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cwd": str(ROOT),
        "host": platform.node(),
        "platform": platform.platform(),
        "seed": args.seed,
        "measuring_lock_held": not unlocked,
        "prompt_tokens": args.prompt,
        "decode_start_context": args.prompt if args.mode == "decodebench" else 1,
        "mode": args.mode,
        "warmup_processes": args.warmup,
        "decode_tokens": args.tokens,
        "runs_per_model": args.runs,
        "inner_reps": args.inner_reps if args.mode == "decodebench" else None,
        "environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("CARTHAGE_")},
        "variants": [{"name": name, "environment": env, "exe": str(exes.get(name, exe)),
                      "exe_sha256": file_sha256(exes.get(name, exe))}
                     for name, env in variants],
        "gpu": optional_capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.mem",
                                 "--format=csv,noheader,nounits"]),
        "native_sha256": file_sha256(exe),
        "models": [{"path": report_model_path(m), "sha256": file_sha256(m)} for m in models],  # E40
        "device_state_before": device_state(),  # E40 / G154 (a): foreign memory and graphics processes
    }
    # Randomize *within* each complete round.  A single global shuffle can legally (and did, with seed 20261019 for
    # two variants) put every A run before every B run, defeating the thermal-drift control promised by this tool.
    order = interleaved_order(models, variants, args.runs, args.seed)
    def command_for(model: Path, variant: str) -> list[str]:
        command = [str(exes.get(variant, exe)), args.mode, str(model), str(args.prompt), str(args.tokens)]
        if args.mode == "decodebench":
            command.append(str(args.inner_reps))
        return command

    warmups = []
    for _ in range(args.warmup):  # thermal / clock warm-up of every model; never part of any statistic
        for model in models:
            warmups.append(json.loads(capture(command_for(model, variants[0][0]),
                                              env=launch_env(model, os.environ, variants[0][1]))
                                      .splitlines()[-1]))
    metadata["warmup_results"] = warmups
    records: list[dict] = []
    width = len(models) * len(variants)
    for sequence, (model, (variant_name, variant_values)) in enumerate(order):
        command = command_for(model, variant_name)
        child_env = launch_env(model, os.environ, variant_values)
        if foreign := foreign_compute_pids():  # E44: a row timed beside another GPU process is refused, not recorded
            metadata["refused"] = {"sequence": sequence, "foreign_compute_pids": foreign}
            write_checkpoint(args.out, metadata, records)
            sys.exit(f"refused before row {sequence}: foreign compute process(es) on the GPU: {foreign}")
        telemetry_before = gpu_telemetry()
        raw = capture(command, env=child_env)
        result = json.loads(raw.splitlines()[-1])
        record = {
            "sequence": sequence,
            "round": sequence // width,
            "model": report_model_path(model),
            "variant": variant_name,
            "environment": variant_values,
            "effective_environment": carthage_env(child_env),
            "command": command,
            "gpu_before": telemetry_before,
            "gpu_after": gpu_telemetry(),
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
            if args.mode == "decodebench":
                summaries[-1]["token_ms_median_of_runs"] = statistics.median(float(r["token_ms_median"]) for r in rows)
                summaries[-1]["token_ms_p95_max_of_runs"] = max(float(r["token_ms_p95"]) for r in rows)
    paired = []
    if len(variants) > 1:
        key = f"tg{args.tokens}_tok_s"
        base_name = variants[0][0]
        for model in models:
            name = report_model_path(model)
            by = {(r["round"], r["variant"]): float(r["result"][key]) for r in records if r["model"] == name}
            for cand_name, _ in variants[1:]:
                rounds = range(args.runs)
                paired.append({"model": name, "baseline": base_name, "candidate": cand_name,
                               **paired_summary([by[(i, base_name)] for i in rounds],
                                                [by[(i, cand_name)] for i in rounds],
                                                higher_is_better=True, seed=args.seed)})
    metadata["paired"] = paired
    # Codex E40 r2 #1: a model replaced during the runs would be measured under the first hash: check it again
    changed = changed_models(models, metadata["models"])
    metadata["models_changed_during_run"] = changed

    write_checkpoint(args.out, metadata, records, summaries)
    if changed:
        sys.exit(f"model file(s) changed during the run, results not attributable: {changed}")
    print("SUMMARY")
    for row in sorted(summaries, key=lambda x: -x["decode_tok_s_median"]):
        print(f"{row['decode_tok_s_median']:8.2f} tok/s  {row['model']} [{row['variant']}]")
    for row in paired:
        lo, hi = row["ratio_ci95"]
        print(f"paired {row['model']} {row['candidate']}/{row['baseline']}: x{row['ratio_median']:.4f} "
              f"CI95 [{lo:.4f}, {hi:.4f}] over {row['rounds']} rounds")


if __name__ == "__main__":
    main()
