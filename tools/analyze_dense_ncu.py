#!/usr/bin/env python3
"""Combine a production Nsys timeline with matching NCU qGEMV metrics.

NCU kernel replay perturbs duration, so it supplies utilization while Nsys
supplies time weights.  The resulting model is diagnostic: projected target
throughputs are estimates, never measured performance claims.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def read_profile_wall_ms(path: Path) -> float:
    """Read the target's exact-session vprof/decodeprof wall time from an Nsys log."""
    candidates = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "ms" in record and "K" in record:
            candidates.append(float(record["ms"]))
        elif "ms_per_token" in record and "tokens" in record:
            candidates.append(float(record["ms_per_token"]))
    if len(candidates) != 1:
        raise ValueError(f"expected exactly one target wall-time record in {path}, found {len(candidates)}")
    if not candidates[0] > 0:
        raise ValueError("profile wall time must be positive")
    return candidates[0]


def canonical(name: str) -> str:
    return name.replace("(int)", "").replace("(bool)", "").replace(" ", "")


def role(name: str) -> str | None:
    """Dense qGEMV role of a kernel name, or None for non-qGEMV kernels.

    Every qgemv* kernel must map to a role: read_nsys rejects an unmapped one instead of silently dropping its time
    (raw-default traces use the unfused pair/plain kernels; research variants have their own roles)."""
    name = canonical(name)
    if "qgemv2_head_argmax_largegroup_kernel" in name:
        return "head_ha2"
    if "qgemv2_head_argmax_kernel" in name:
        return "head"
    if "qgemv2_pair_silu_quant_prefetch_kernel" in name:
        return "gate_up_prefetch"
    if "qgemv2_pair_silu_quant_kernel" in name:
        return "gate_up"
    if "qgemv2_resnorm_splitk" in name:
        return "residual_splitk"
    if "qgemv2_resnorm_ilp3_kernel" in name:
        return "residual_ilp3"
    if "qgemv2_resnorm_quant_kernel<1," in name:
        return "residual_rotated"
    if "qgemv2_resnorm_quant_kernel<0," in name:
        return "residual_plain"
    if "qgemv2_tri_kernel<4>" in name:
        return "qkv_w4_v"
    if "qgemv2_tri_kernel<8>" in name:
        return "qkv_w8_v"
    if "qgemv2_pair_kernel" in name:
        return "pair_unfused"
    if "qgemv" in name:
        return "qgemv_other"
    return None


def read_ncu(path: Path) -> dict[str, dict]:
    grouped: dict[str, dict[str, dict]] = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            found = role(row["Kernel Name"])
            if found is not None:
                grouped[found][row["Metric Name"]] = row
    required = ("Duration", "DRAM Throughput", "Compute (SM) Throughput", "Achieved Occupancy")
    out = {}
    for found, metrics in grouped.items():
        missing = [name for name in required if name not in metrics]
        if missing:
            raise ValueError(f"NCU role {found} lacks metrics {missing}")
        invocations = int(metrics["Duration"]["Invocations"])
        if any(int(metrics[name]["Invocations"]) != invocations for name in required):
            raise ValueError(f"NCU role {found} has inconsistent invocation counts")
        out[found] = {
            "invocations": invocations,
            "ncu_duration_us": float(metrics["Duration"]["Average"]),
            "dram_throughput_pct": float(metrics["DRAM Throughput"]["Average"]),
            "compute_throughput_pct": float(metrics["Compute (SM) Throughput"]["Average"]),
            "achieved_occupancy_pct": float(metrics["Achieved Occupancy"]["Average"]),
        }
    return out


def _nsys_rows(path: Path):
    lines = path.read_text().splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.startswith("Time (%),"))
    except StopIteration as exc:
        raise ValueError("Nsys CSV lacks cuda_gpu_kern_sum header") from exc
    yield from csv.DictReader(lines[start:])


def read_nsys(path: Path, iterations: int) -> tuple[dict[str, dict], float]:
    if iterations < 1:
        raise ValueError("iterations must be positive")
    out = {}
    total_ns = 0
    for row in _nsys_rows(path):
        ns = int(row["Total Time (ns)"])
        total_ns += ns
        found = role(row["Name"])
        if found is None:
            continue
        item = out.setdefault(found, {"instances": 0, "nsys_total_ns": 0, "nsys_us_per_token": 0.0})
        item["instances"] += int(row["Instances"])
        item["nsys_total_ns"] += ns
        item["nsys_us_per_token"] += ns / iterations / 1000.0
    return out, total_ns / iterations / 1000.0


def modeled_time(categories: list[dict], target_pct: float, include_head: bool = True,
                 frozen_roles: set[str] | None = None) -> float:
    if target_pct <= 0 or target_pct > 100:
        raise ValueError("target utilization must be in (0, 100]")
    total = 0.0
    frozen_roles = frozen_roles or set()
    for item in categories:
        if not include_head and item["role"] == "head":
            continue
        if item["role"] in frozen_roles:
            total += item["nsys_us_per_token"]
            continue
        # A target never makes an already-faster category slower.
        total += item["nsys_us_per_token"] * min(1.0, item["dram_throughput_pct"] / target_pct)
    return total


def analyze(ncu_path: Path, nsys_path: Path, iterations: int, baseline_ms: float | None,
            targets: list[float], throughput_goal: float, wall_log: Path | None = None,
            reference_ms: float | None = None, frozen_roles: set[str] | None = None) -> dict:
    if wall_log is not None:
        exact_ms = read_profile_wall_ms(wall_log)
        if baseline_ms is not None and abs(baseline_ms - exact_ms) > 1e-9:
            raise ValueError(f"explicit baseline {baseline_ms} disagrees with same-session log {exact_ms}")
        baseline_ms = exact_ms
    if baseline_ms is None or baseline_ms <= 0:
        raise ValueError("a positive baseline or --wall-log is required")
    if reference_ms is not None and reference_ms <= 0:
        raise ValueError("reference wall time must be positive")
    frozen_roles = frozen_roles or set()
    ncu = read_ncu(ncu_path)
    nsys, kernel_us = read_nsys(nsys_path, iterations)
    if set(ncu) != set(nsys):
        raise ValueError(f"role mismatch: NCU-only={sorted(set(ncu)-set(nsys))}, "
                         f"Nsys-only={sorted(set(nsys)-set(ncu))}")
    categories = []
    for found in sorted(ncu):
        item = {"role": found, **ncu[found], **nsys[found]}
        expected = item["invocations"] * iterations
        if item["instances"] != expected:
            raise ValueError(f"{found}: Nsys instances {item['instances']} != NCU {item['invocations']} "
                             f"x {iterations}")
        categories.append(item)

    dense_us = sum(item["nsys_us_per_token"] for item in categories)
    body = [item for item in categories if item["role"] != "head"]
    body_us = sum(item["nsys_us_per_token"] for item in body)
    weighted = sum(item["nsys_us_per_token"] * item["dram_throughput_pct"]
                   for item in categories) / dense_us
    body_weighted = sum(item["nsys_us_per_token"] * item["dram_throughput_pct"]
                        for item in body) / body_us

    projections = []
    for target in targets:
        new_dense = modeled_time(categories, target, frozen_roles=frozen_roles)
        saving_us = dense_us - new_dense
        new_ms = baseline_ms - saving_us / 1000.0
        projection = {
            "target_dram_pct": target,
            "modeled_dense_us": new_dense,
            "modeled_saved_us": saving_us,
            "modeled_saved_fraction_of_profile_wall": saving_us / (baseline_ms * 1000.0),
            "estimated_wall_ms": new_ms,
            "estimated_tok_s": 1000.0 / new_ms,
            "claim_type": "estimated",
        }
        if reference_ms is not None:
            normalized_ms = reference_ms * (1.0 - projection["modeled_saved_fraction_of_profile_wall"])
            projection["production_normalized_reference_ms"] = reference_ms
            projection["production_normalized_estimated_wall_ms"] = normalized_ms
            projection["production_normalized_estimated_tok_s"] = 1000.0 / normalized_ms
        projections.append(projection)

    goal_ms = 1000.0 / throughput_goal
    needed_us = (baseline_ms - goal_ms) * 1000.0
    lo, hi = 0.01, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2
        saving = dense_us - modeled_time(categories, mid, frozen_roles=frozen_roles)
        if saving < needed_us:
            lo = mid
        else:
            hi = mid
    required = hi if dense_us - modeled_time(categories, 100.0, frozen_roles=frozen_roles) >= needed_us else None

    normalized_required = None
    if reference_ms is not None:
        normalized_needed_fraction = 1.0 - (1000.0 / throughput_goal) / reference_ms
        lo, hi = 0.01, 100.0
        for _ in range(80):
            mid = (lo + hi) / 2
            saving_fraction = (dense_us - modeled_time(categories, mid, frozen_roles=frozen_roles)) / (baseline_ms * 1000.0)
            if saving_fraction < normalized_needed_fraction:
                lo = mid
            else:
                hi = mid
        max_fraction = (dense_us - modeled_time(categories, 100.0, frozen_roles=frozen_roles)) / (baseline_ms * 1000.0)
        normalized_required = hi if max_fraction >= normalized_needed_fraction else None

    return {
        "schema": "carthage.dense_ncu_weighted.v1",
        "inputs": {
            "ncu_csv": str(ncu_path), "ncu_sha256": sha256(ncu_path),
            "nsys_csv": str(nsys_path), "nsys_sha256": sha256(nsys_path),
            "nsys_iterations": iterations,
            "wall_log": str(wall_log) if wall_log is not None else None,
            "wall_log_sha256": sha256(wall_log) if wall_log is not None else None,
        },
        "baseline": {"measured_wall_ms": baseline_ms, "measured_tok_s": 1000.0 / baseline_ms},
        "production_reference": ({"measured_wall_ms": reference_ms, "measured_tok_s": 1000.0 / reference_ms}
                                 if reference_ms is not None else None),
        "frozen_roles": sorted(frozen_roles),
        "categories": categories,
        "measured_nsys_gpu_kernel_us_per_token": kernel_us,
        "measured_nsys_dense_us_per_token": dense_us,
        "measured_nsys_body_dense_us_per_token": body_us,
        "ncu_nsys_time_weighted_dense_dram_pct": weighted,
        "ncu_nsys_time_weighted_body_dram_pct": body_weighted,
        "target_projections": projections,
        "throughput_goal": {
            "tok_s": throughput_goal,
            "required_common_dram_target_pct": required,
            "production_normalized_required_common_dram_target_pct": normalized_required,
            "required_saving_us": needed_us,
            "claim_type": "estimated",
        },
        "interpretation": (
            "NCU supplies per-role utilization and Nsys supplies production time weights. "
            "Target projections assume fixed bytes/work and inverse scaling up to the target; they are optimistic "
            "estimates, not measured throughput."
        ),
    }


def resolve_iterations(nsys_csv: Path, explicit: int | None) -> int:
    """The Nsys run's token count from its tools/profile_decode.py sidecar (<name>.metadata.json next to
    <name>.kernels.csv); an explicit value must agree with it. Hand-typed counts were the only source before."""
    sidecar = Path(str(nsys_csv).removesuffix(".kernels.csv") + ".metadata.json")
    recorded = None
    if sidecar.is_file():
        meta = json.loads(sidecar.read_text())
        if meta.get("tool") != "nsys":
            raise ValueError(f"{sidecar} describes a {meta.get('tool')} run, not the Nsys timeline")
        recorded = int(meta["iterations"])
    if explicit is not None and recorded is not None and explicit != recorded:
        raise ValueError(f"--iterations {explicit} disagrees with {sidecar} ({recorded})")
    if explicit is None and recorded is None:
        raise ValueError("--iterations is required when no profile_decode metadata sidecar exists")
    return explicit if explicit is not None else recorded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ncu", required=True, type=Path)
    parser.add_argument("--nsys", required=True, type=Path)
    parser.add_argument("--iterations", type=int,
                        help="profiled tokens of the Nsys run; default: read from the profile_decode metadata sidecar")
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument("--baseline-ms", type=float)
    baseline.add_argument("--wall-log", type=Path)
    parser.add_argument("--targets", default="83,85,90,95")
    parser.add_argument("--goal", default=400.0, type=float)
    parser.add_argument("--reference-ms", type=float,
                        help="optional unprofiled production wall time; applies the profile's relative saving only")
    parser.add_argument("--freeze-role", action="append", default=[],
                        help="dense role held at measured time while other roles scale; repeat as needed")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        iterations = resolve_iterations(args.nsys, args.iterations)
    except ValueError as exc:
        parser.error(str(exc))
    result = analyze(args.ncu, args.nsys, iterations, args.baseline_ms,
                     [float(value) for value in args.targets.split(",")], args.goal, args.wall_log,
                     args.reference_ms, set(args.freeze_role))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
