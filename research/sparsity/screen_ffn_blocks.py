#!/usr/bin/env python3
"""Oracle group-sparsity screen on real L14 down_proj activations.

The experiment gives structured sparsity every advantage: it observes the
actual post-SwiGLU activation, chooses the lowest-energy 64-channel groups per
token for free, and charges no routing, mask, or irregular-memory overhead.
Failure here rules out a practical dynamic sparse kernel for this projection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/w3/w3c"))
import paths  # noqa: E402
import quant as carthage_quant  # noqa: E402


ACTS = ROOT / "research/w3/artifacts/acts/L14_down"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def oracle_keep_mask(activation: torch.Tensor, skip_fraction: float, group: int = 64) -> torch.Tensor:
    """Return bool [rows,K/group] mask retaining highest-energy groups."""
    if activation.ndim != 2 or activation.shape[1] % group or not 0 <= skip_fraction < 1:
        raise ValueError("invalid activation/group/skip fraction")
    energy = activation.float().reshape(activation.shape[0], -1, group).square().sum(-1)
    groups = energy.shape[1]
    skip = int(round(groups * skip_fraction))
    keep = torch.ones_like(energy, dtype=torch.bool)
    if skip:
        indices = torch.topk(energy, skip, dim=1, largest=False, sorted=False).indices
        keep.scatter_(1, indices, False)
    return keep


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


def sampled_abs_quantiles(activation: torch.Tensor, maximum: int = 1 << 20) -> tuple[dict, int]:
    """Descriptive quantiles from a deterministic stride sample.

    Torch's CUDA quantile kernel rejects tensors above 2^24 elements.  This
    helper never affects masks or quality metrics; it only summarizes the
    activation distribution recorded in the report.
    """
    flat = activation.abs().float().reshape(-1)
    stride = max(1, (flat.numel() + maximum - 1) // maximum)
    sample = flat[::stride]
    return ({str(q): float(torch.quantile(sample, q)) for q in (0.25, 0.5, 0.75, 0.9, 0.99)},
            int(sample.numel()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fractions", default="0,0.1,0.2,0.3,0.4,0.5")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    fractions = [float(value) for value in args.fractions.split(",")]
    if not fractions or fractions[0] != 0 or any(not 0 <= value < 1 for value in fractions):
        parser.error("fractions must begin with zero and stay in [0,1)")
    report_path = (ROOT / args.report).resolve() if not args.report.is_absolute() else args.report.resolve()
    try:
        report_path.relative_to(ROOT)
    except ValueError as error:
        parser.error(f"report must stay inside repository: {error}")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    weight = torch.load(ACTS / "W_bf16.pt", map_location="cpu", weights_only=True).float().cuda()
    shipped, shipped_bpw, hadamard = carthage_quant.load_cbin_linear(paths.SHIPPED_CBIN, "layers.14.down")
    if not hadamard:
        raise RuntimeError("shipped down projection is not in Hadamard basis")
    shipped = shipped.cuda()
    domains = {}
    for domain in ("code", "wt2test"):
        activation = torch.load(ACTS / f"eval_{domain}.pt", map_location="cpu", weights_only=True).cuda()
        reference = activation @ weight.t()
        quantized = carthage_quant.act_int8_engine(activation, rotate=True)
        group_energy = activation.reshape(activation.shape[0], -1, 64).float().square().sum(-1)
        total_energy = group_energy.sum(-1).clamp_min(1e-30)
        sorted_energy = group_energy.sort(dim=1, descending=True).values
        abs_quantiles, quantile_sample_count = sampled_abs_quantiles(activation)
        statistics = {
            "rows": int(activation.shape[0]),
            "element_exact_zero_fraction": float((activation == 0).float().mean()),
            "element_abs_quantiles_stride_sample": abs_quantiles,
            "element_abs_quantile_sample_count": quantile_sample_count,
            "energy_in_top_half_groups_mean": float(
                (sorted_energy[:, :sorted_energy.shape[1] // 2].sum(-1) / total_energy).mean()),
            "energy_in_top_quarter_groups_mean": float(
                (sorted_energy[:, :sorted_energy.shape[1] // 4].sum(-1) / total_energy).mean()),
        }
        results = {}
        for fraction in fractions:
            keep = oracle_keep_mask(activation, fraction)
            sparse_quantized = (quantized.reshape(quantized.shape[0], -1, 64) *
                                keep.unsqueeze(-1)).reshape_as(quantized)
            result = metrics(reference, sparse_quantized @ shipped.t())
            result.update({
                "requested_skip_fraction": fraction,
                "actual_groups_skipped": int((~keep[0]).sum()),
                "actual_weight_byte_fraction_skipped": float((~keep).float().mean()),
                "mean_activation_energy_skipped": float(
                    ((group_energy * (~keep)).sum(-1) / total_energy).mean()),
                "optimism": "oracle, zero routing/mask/irregular-access cost",
            })
            results[str(fraction)] = result
            print("@json " + json.dumps({"stage": "heldout", "domain": domain, **result},
                                         sort_keys=True), flush=True)
        baseline = results["0.0"]["squared_error"]
        for result in results.values():
            result["squared_error_vs_dense_shipped_w4"] = result["squared_error"] / baseline
        domains[domain] = {"activation_statistics": statistics, "results": results}
        del activation, reference, quantized

    # A practical direction must skip at least 25% of down-projection groups and
    # remain close to W4 on both held-out domains before paying any overhead.
    eligible = []
    for fraction in fractions:
        if fraction < 0.25:
            continue
        key = str(fraction)
        worst = max(domains[name]["results"][key]["squared_error_vs_dense_shipped_w4"]
                    for name in domains)
        if worst <= 1.5:
            eligible.append({"fraction": fraction, "worst_error_ratio": worst})
    report = {
        "schema": "carthage.oracle_ffn_group_sparsity_screen.v1",
        "classification": "measured optimistic projection screen; not complete-model quality or CUDA speed",
        "command": " ".join(shlex.quote(value) for value in sys.argv),
        "tensor": "model.layers.14.mlp.down_proj",
        "shape": list(weight.shape),
        "group": 64,
        "basis_note": "whole 64-channel group energy is invariant under the engine's Hadamard64",
        "weight": str((ACTS / "W_bf16.pt").relative_to(ROOT)),
        "weight_sha256": sha256(ACTS / "W_bf16.pt"),
        "shipped_cbin": str(Path(paths.SHIPPED_CBIN).resolve().relative_to(ROOT)),
        "shipped_cbin_sha256": sha256(Path(paths.SHIPPED_CBIN)),
        "shipped_w4_bpw": shipped_bpw,
        "domains": domains,
        "gate": {
            "minimum_skip_fraction": 0.25,
            "maximum_worst_domain_error_ratio": 1.5,
            "eligible_points": eligible,
            "eligible_for_sparse_cuda": bool(eligible),
        },
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(report_path)
    print("@json " + json.dumps({"stage": "complete", "report": str(report_path),
                                  "gate": report["gate"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
