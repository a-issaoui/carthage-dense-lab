#!/usr/bin/env python3
"""Falsify ADMM-Q W3 on sampled rows of real Qwen3-0.6B L14 down_proj.

This screen deliberately precedes CUDA work.  It uses the exact production A8
activation path, document-disjoint held-out activation files, the real BF16
checkpoint tensor, and the shipped serialized W4 projection as its baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/w3/w3c"))
from research.admmq.admmq import hessian_objective, quantize  # noqa: E402
import asym_format as asym  # noqa: E402
import paths  # noqa: E402
import quant as carthage_quant  # noqa: E402


ACTS = ROOT / "research/w3/artifacts/acts/L14_down"
GPTQ_ARTIFACT = (ROOT / "research/w3/artifacts/phaseB/full_gptq_L14_down/"
                 "full_gptq_w3_plus_hadamard_plus_act-order_plus_mse_range.w3a")


def emit(stage: str, **values) -> None:
    print("@json " + json.dumps({"stage": stage, **values}, sort_keys=True), flush=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    error = (candidate - reference).double()
    ref = reference.double()
    relative = error.norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6)
    cosine = torch.nn.functional.cosine_similarity(candidate.double(), ref, dim=1)
    return {
        "max_absolute_error": float(error.abs().max()),
        "relative_l2_p50": float(torch.quantile(relative.float(), 0.5)),
        "relative_l2_p99": float(torch.quantile(relative.float(), 0.99)),
        "cosine_mean": float(cosine.mean()),
        "squared_error": float(error.square().sum() / ref.square().sum()),
    }


def sampled_rows(total: int, count: int) -> torch.Tensor:
    if count < 1 or count > total:
        raise ValueError("row count outside projection")
    # Integer midpoint sampling covers the entire output range without random
    # cherry-picking and is invariant across Torch releases.
    return torch.div((2 * torch.arange(count) + 1) * total, 2 * count,
                     rounding_mode="floor").long()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--rho0", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.1)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--refresh-iteration", type=int, default=100)
    parser.add_argument("--mse-steps", type=int, default=100)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    for name in ("artifact", "report"):
        path = getattr(args, name)
        path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        try:
            path.relative_to(ROOT)
        except ValueError as error:
            parser.error(f"{name} must stay inside the standalone repository: {error}")
        setattr(args, name, path)
    if args.iterations < 1 or args.refresh_iteration < 0 or args.refresh_iteration >= args.iterations:
        parser.error("invalid iteration or refresh iteration")
    torch.manual_seed(20261023)
    started = time.time()
    weight = torch.load(ACTS / "W_bf16.pt", map_location="cpu", weights_only=True).float().cuda()
    statistics = torch.load(ACTS / "calib_stats.pt", map_location="cpu", weights_only=True)
    hessian = statistics["H"].float().cuda()
    if tuple(weight.shape) != (1024, 3072) or tuple(hessian.shape) != (3072, 3072):
        raise RuntimeError("unexpected layer-14 down projection artifact")
    rotated_weight = carthage_quant.rotate(weight)
    rotated_hessian = carthage_quant.rotate(carthage_quant.rotate(hessian).t()).t().contiguous()
    rows = sampled_rows(weight.shape[0], args.rows).cuda()
    selected = rotated_weight.index_select(0, rows).contiguous()
    emit("inputs", weight_shape=list(weight.shape), selected_rows=rows.cpu().tolist(),
         hessian_symmetry_maxabs=float((rotated_hessian - rotated_hessian.t()).abs().max()),
         calibration_tokens=int(statistics["n_tokens"]), finite=bool(
             torch.isfinite(selected).all() and torch.isfinite(rotated_hessian).all()))

    def trace(record: dict) -> None:
        emit("iteration", **record)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    quantize_start = time.time()
    grid, history = quantize(
        selected, rotated_hessian, bits=3, group=64, iterations=args.iterations,
        rho0=args.rho0, gamma=args.gamma, damp=args.damp, mse_steps=args.mse_steps,
        min_shrink=0.8, refresh_iteration=args.refresh_iteration, trace_every=25,
        trace=trace)
    torch.cuda.synchronize()
    quantize_seconds = time.time() - quantize_start
    peak_bytes = torch.cuda.max_memory_allocated()
    artifact = asym.AsymW3(grid.codes.cpu().contiguous(), grid.scales.cpu().contiguous(),
                           grid.offsets.cpu().contiguous(), flags=1)
    artifact_meta = asym.write(str(args.artifact), artifact)
    replay = asym.read(str(args.artifact))
    if not (torch.equal(artifact.codes, replay.codes) and torch.equal(artifact.scales, replay.scales)
            and torch.equal(artifact.offsets, replay.offsets)):
        raise RuntimeError("serialized ADMM-Q W3 round trip mismatch")
    candidate = replay.dequantize("cuda")
    serialization_maxabs = float((candidate - artifact.dequantize("cuda")).abs().max())
    if serialization_maxabs != 0:
        raise RuntimeError(f"serialized reconstruction mismatch: {serialization_maxabs}")
    emit("serialization", **artifact_meta, maxabs=serialization_maxabs)

    shipped, shipped_bpw, shipped_hadamard = carthage_quant.load_cbin_linear(
        paths.SHIPPED_CBIN, "layers.14.down")
    if not shipped_hadamard:
        raise RuntimeError("shipped W4 projection is not in Hadamard basis")
    shipped = shipped.cuda().index_select(0, rows)
    prior_gptq_artifact = asym.read(str(GPTQ_ARTIFACT))
    prior_gptq = prior_gptq_artifact.dequantize("cuda").index_select(0, rows)
    objectives = {
        "admmq_w3": hessian_objective(selected, candidate, rotated_hessian),
        "prior_full_hessian_gptq_w3": hessian_objective(selected, prior_gptq, rotated_hessian),
        "shipped_w4": hessian_objective(selected, shipped, rotated_hessian),
    }
    objectives["admmq_vs_w4"] = objectives["admmq_w3"] / objectives["shipped_w4"]
    objectives["admmq_vs_prior_gptq_w3"] = objectives["admmq_w3"] / objectives[
        "prior_full_hessian_gptq_w3"]
    emit("calibration_objective", **objectives)

    domains = {}
    for domain in ("code", "wt2test"):
        activation = torch.load(ACTS / f"eval_{domain}.pt", map_location="cpu", weights_only=True).cuda()
        reference = activation @ weight.index_select(0, rows).t()
        quantized_activation = carthage_quant.act_int8_engine(activation, rotate=True)
        domain_results = {
            "admmq_w3": metrics(reference, quantized_activation @ candidate.t()),
            "prior_full_hessian_gptq_w3": metrics(reference, quantized_activation @ prior_gptq.t()),
            "shipped_w4": metrics(reference, quantized_activation @ shipped.t()),
        }
        for name in ("admmq_w3", "prior_full_hessian_gptq_w3"):
            domain_results[name]["squared_error_vs_shipped_w4"] = (
                domain_results[name]["squared_error"] /
                domain_results["shipped_w4"]["squared_error"])
        domains[domain] = domain_results
        emit("heldout", domain=domain, **domain_results)
        del activation, reference, quantized_activation

    worst_ratio = max(result["admmq_w3"]["squared_error_vs_shipped_w4"]
                      for result in domains.values())
    gate = {
        "serialized_bpw_le_3_75": artifact_meta["serialized_bpw"] <= 3.75,
        "calibration_error_le_1_5x_w4": objectives["admmq_vs_w4"] <= 1.5,
        "worst_heldout_error_le_1_5x_w4": worst_ratio <= 1.5,
    }
    gate["eligible_for_full_projection"] = all(gate.values())
    report = {
        "schema": "carthage.admmq_sampled_projection_screen.v1",
        "classification": "measured sampled-row projection distortion; not complete-model quality or CUDA speed",
        "command": " ".join(shlex.quote(value) for value in sys.argv),
        "paper": "https://arxiv.org/abs/2605.11222",
        "implementation_note": (
            "paper equations and published hyperparameters; Carthage group-64 FP16 affine grid; "
            "one grid refresh; pair-swap omitted; not the authors' unreleased implementation"),
        "seed": 20261023,
        "selected_rows": rows.cpu().tolist(),
        "quantizer": {
            "bits": 3, "group": 64, "iterations": args.iterations, "rho0": args.rho0,
            "gamma": args.gamma, "damp": args.damp, "mse_steps": args.mse_steps,
            "min_shrink": 0.8, "refresh_iteration": args.refresh_iteration,
            "diagonal_preconditioning": True, "pair_swap": False,
        },
        "inputs": {
            "weight": str((ACTS / "W_bf16.pt").relative_to(ROOT)),
            "weight_sha256": sha256(ACTS / "W_bf16.pt"),
            "statistics": str((ACTS / "calib_stats.pt").relative_to(ROOT)),
            "statistics_sha256": sha256(ACTS / "calib_stats.pt"),
            "shipped_cbin": str(Path(paths.SHIPPED_CBIN).resolve().relative_to(ROOT)),
            "shipped_cbin_sha256": sha256(Path(paths.SHIPPED_CBIN)),
            "prior_gptq_artifact": str(GPTQ_ARTIFACT.relative_to(ROOT)),
            "prior_gptq_sha256": sha256(GPTQ_ARTIFACT),
        },
        "artifact": artifact_meta,
        "serialization_maxabs": serialization_maxabs,
        "objectives": objectives,
        "domains": domains,
        "worst_heldout_error_ratio": worst_ratio,
        "gate": gate,
        "history": history,
        "quantize_seconds": quantize_seconds,
        "elapsed_seconds": time.time() - started,
        "peak_quantizer_memory_bytes": peak_bytes,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "shipped_w4_bpw": shipped_bpw,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.report)
    emit("complete", report=str(args.report), gate=gate, worst_heldout_error_ratio=worst_ratio,
         quantize_seconds=quantize_seconds, peak_quantizer_memory_bytes=peak_bytes)


if __name__ == "__main__":
    main()

