#!/usr/bin/env python3
"""Reproducible Nsight Systems/Compute wrapper for one-token decode profiles."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.bench_stats import carthage_env, device_state, ensure_locked, file_sha256, launch_env  # noqa: E402

_REGEX_CHARS = set(".*+?[]()|^$\\")


def kernel_filter_error(kernel: str | None) -> str | None:
    """NCU matches --kernel-name exactly unless it starts with regex:; a bare pattern silently matches nothing."""
    if kernel and not kernel.startswith("regex:") and _REGEX_CHARS & set(kernel):
        return f"--kernel {kernel!r} contains regex characters but lacks the 'regex:' prefix (NCU would match exactly)"
    return None


def report_model_path(model: Path) -> str:
    """Use stable repo-relative paths, but retain absolute paths for external read-only artifacts."""
    try:
        return str(model.relative_to(ROOT))
    except ValueError:
        return str(model)


def run(command: list[str], *, stdout: Path | None = None, allowed_returncodes: tuple[int, ...] = (0,),
        env: dict[str, str] | None = None) -> int:
    print("+", shlex.join(command), flush=True)
    child_env = dict(os.environ if env is None else env, PYTHONNOUSERSITE="1")
    if stdout is None:
        proc = subprocess.run(command, cwd=ROOT, check=False, env=child_env)
    else:
        with stdout.open("w") as f:
            proc = subprocess.run(command, cwd=ROOT, check=False, text=True, stdout=f,
                                  stderr=subprocess.STDOUT, env=child_env)
    if proc.returncode not in allowed_returncodes:
        raise subprocess.CalledProcessError(proc.returncode, command)
    return proc.returncode


def version(exe: str) -> str:
    p = subprocess.run([exe, "--version"], cwd=ROOT, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    return p.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--tool", choices=("nsys", "ncu"), required=True)
    ap.add_argument("--name", required=True, help="output basename below profiles/")
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--mode", choices=("vprof", "decodeprof"), default="vprof")
    ap.add_argument("--rows", type=int, default=1, help="verification rows for vprof (1..16)")
    ap.add_argument("--context", type=int, required=True,
                    help="actual starting context for either profiling mode (no hidden default)")
    ap.add_argument("--kernel", help="NCU regex, e.g. regex:qgemv2_kernel.*")
    ap.add_argument("--launch-skip", type=int, default=0,
                    help="NCU only: skip this many matching kernel launches before collecting")
    ap.add_argument("--launch-count", type=int,
                    help="NCU only: profile at most this many matching launches (recommended for graph-heavy decode)")
    ap.add_argument("--set", dest="section_set", default="basic", choices=("basic", "detailed", "full"))
    ap.add_argument("--section", action="append", default=[],
                    help="NCU section identifier to add; repeat for multiple sections")
    ap.add_argument("--metrics", help="NCU comma-separated explicit metrics to add to the selected set")
    ap.add_argument("--exe", type=Path, default=Path("build/carthage-native"),
                    help="the binary profiled, relative to the repository (N5 D18d: build/carthage-native-probe)")
    args = ap.parse_args()
    unlocked = ensure_locked("profile_decode")
    if not 1 <= args.rows <= 16:
        ap.error("--rows must be in 1..16")
    if args.context < 1:
        ap.error("--context must be positive")
    if (msg := kernel_filter_error(args.kernel)):
        ap.error(msg)
    if args.launch_skip < 0 or (args.launch_count is not None and args.launch_count < 1):
        ap.error("--launch-skip must be nonnegative and --launch-count must be positive")
    if args.tool != "ncu" and (args.launch_skip or args.launch_count is not None or args.metrics or args.section):
        ap.error("--launch-skip/--launch-count/--metrics/--section apply only to --tool ncu")

    model = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    exe = args.exe if args.exe.is_absolute() else ROOT / args.exe
    if not exe.is_file():
        ap.error(f"--exe {exe} does not exist")
    out = ROOT / "profiles" / args.name
    out.parent.mkdir(parents=True, exist_ok=True)
    # profile exactly the launch configuration that is benchmarked (accepted flags of a known artifact)
    target_env = launch_env(model, os.environ, {})
    state_before = device_state()  # E40 / G154 (a): before the profiled process starts
    telemetry_during = None
    if args.mode == "vprof":
        target = [str(exe), "vprof", str(model), str(args.rows), str(args.iterations), "same", str(args.context)]
    else:
        target = [str(exe), "decodeprof", str(model), str(args.context), str(args.iterations)]
    if args.tool == "nsys":
        command = ["nsys", "profile", "--force-overwrite=true", "--capture-range=cudaProfilerApi",
                   "--capture-range-end=stop",
                   "--trace=cuda,nvtx,osrt", "--cuda-graph-trace=node", "--sample=none",
                   "--output", str(out), *target]
        # Keep the target's post-capture JSON.  With capture-range-end=stop the
        # application continues after cudaProfilerStop(), so vprof/decodeprof
        # can publish the wall time from the exact profiled session.
        log = Path(str(out) + ".log")
        from tools import gpu_probe
        with gpu_probe.Sampler() as sampler:  # E61: the clocks the capture ran at
            returncode = run(command, stdout=log, allowed_returncodes=(0, 143), env=target_env)
        telemetry_during = {**sampler.summary(), "timeline": sampler.samples}
        report = Path(str(out) + ".nsys-rep")
        if not report.is_file() or report.stat().st_size == 0:
            raise RuntimeError(f"nsys returned {returncode} without a valid report: {report}")
        run(["nsys", "stats", "--force-export=true", "--report", "cuda_gpu_kern_sum", "--format", "csv",
             str(out) + ".nsys-rep"],
            stdout=Path(str(out) + ".kernels.csv"))
        kernel_csv = Path(str(out) + ".kernels.csv").read_text()
        if "qgemv" not in kernel_csv:
            raise RuntimeError("Nsight report omitted CUDA graph nodes (no qgemv kernel in summary)")
    else:
        command = ["ncu", "--force-overwrite", "--profile-from-start", "off", "--graph-profiling", "node",
                   "--replay-mode", "kernel", "--set", args.section_set, "--import-source", "yes",
                   "--export", str(out)]
        for section in args.section:
            command += ["--section", section]
        if args.kernel:
            command += ["--kernel-name-base", "demangled", "--kernel-name", args.kernel]
        if args.launch_skip:
            command += ["--launch-skip", str(args.launch_skip)]
        if args.launch_count is not None:
            command += ["--launch-count", str(args.launch_count)]
        if args.metrics:
            command += ["--metrics", args.metrics]
        command += target
        log = Path(str(out) + ".log")
        returncode = run(command, stdout=log, env=target_env)
        report = Path(str(out) + ".ncu-rep")
        log_text = log.read_text()
        if "No kernels were profiled" in log_text or not report.is_file() or report.stat().st_size == 0:
            raise RuntimeError(f"NCU did not produce a valid kernel report; inspect {log}")
        run(["ncu", "--import", str(report), "--page", "details", "--print-summary", "per-kernel", "--csv"],
            stdout=Path(str(out) + ".details.csv"))

    metadata = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "cwd": str(ROOT),
        "host": platform.node(),
        "platform": platform.platform(),
        "model": report_model_path(model),
        "model_sha256": file_sha256(model),
        "executable": report_model_path(exe),
        "executable_sha256": file_sha256(exe),
        "device_state_before": state_before,
        "telemetry_during": telemetry_during,  # E61 (nsys); ncu fixes its own clocks
        "tool": args.tool,
        "measuring_lock_held": not unlocked,
        "mode": args.mode,
        "rows": args.rows if args.mode == "vprof" else 1,
        "context": args.context,
        "iterations": args.iterations,
        "section_set": args.section_set if args.tool == "ncu" else None,
        "sections": args.section if args.tool == "ncu" else None,
        "kernel_filter": args.kernel if args.tool == "ncu" else None,
        "launch_skip": args.launch_skip if args.tool == "ncu" else None,
        "launch_count": args.launch_count if args.tool == "ncu" else None,
        "metrics": args.metrics if args.tool == "ncu" else None,
        "tool_version": version(args.tool),
        "command": command,
        "returncode": returncode,
        "environment": carthage_env(target_env),
    }
    Path(str(out) + ".metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
