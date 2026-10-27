#!/usr/bin/env python3
"""Falsification screen for fixed-codebook W3-LUT on real Qwen3 MLP tensors.

Fitting uses BF16 weights plus production-engine calibration activations only.
Held-out production A8 dumps are used strictly for evaluation.  Every candidate
is serialized, read back, and evaluated from the exact FP16 metadata and packed
3-bit codes that a CUDA kernel would consume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/w3/w3c"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from lut_format import (  # noqa: E402
    fit_empirical_codebook,
    gaussian_codebook,
    quantize_affine_lut,
    read as read_lut,
    write as write_lut,
)
from calibrate_gptq_w4_mlp import checked_manifest, exact_activations  # noqa: E402
from calibrate_gptq_w4_vproj import open_cbin, quality, rotate_weight, sha256, tensor_from_cbin  # noqa: E402
from runtime.qlinear import dequantize_weight  # noqa: E402


STAGES = {"gate": 1, "up": 1, "down": 2}
HF_NAMES = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def emit(stage: str, **values) -> None:
    print("@json " + json.dumps({"stage": stage, **values}, sort_keys=True), flush=True)


def uniform_codebook() -> np.ndarray:
    return np.rint(np.linspace(-127, 127, 8)).astype(np.int8)


def normalized_samples(weight: torch.Tensor, limit: int) -> np.ndarray:
    g = weight.float().reshape(-1, 64)
    mean = g.mean(-1, keepdim=True)
    rms = (g - mean).square().mean(-1, keepdim=True).sqrt().clamp(min=1e-12)
    z = ((g - mean) / rms).reshape(-1)
    take = min(limit, z.numel())
    # Evenly-spaced deterministic sampling covers every output region without
    # depending on CUDA RNG implementation details.
    index = torch.linspace(0, z.numel() - 1, take, device=z.device).long()
    return z[index].cpu().numpy().astype(np.float32, copy=False)


def aggregate(rows: list[dict], names: list[str], domains: list[str]) -> dict:
    out = {}
    for name in names:
        domain_rows = {}
        worst_ratio = 0.0
        for domain in domains:
            cand_err = sum(r["evaluations"][domain][name]["squared_error"] for r in rows)
            ref_err = sum(r["evaluations"][domain]["shipped_w4"]["squared_error"] for r in rows)
            ref_energy = sum(r["evaluations"][domain][name]["reference_energy"] for r in rows)
            ratio = cand_err / max(ref_err, 1e-30)
            worst_ratio = max(worst_ratio, ratio)
            domain_rows[domain] = {
                "squared_error": cand_err,
                "reference_energy": ref_energy,
                "relative_squared_error": cand_err / max(ref_energy, 1e-30),
                "squared_error_vs_shipped_w4": ratio,
            }
        per_tensor = [r["max_error_ratio"][name] for r in rows]
        out[name] = {
            "domains": domain_rows,
            "worst_domain_error_ratio": worst_ratio,
            "worst_tensor_domain_error_ratio": max(per_tensor),
            "median_tensor_domain_error_ratio": float(np.median(per_tensor)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("calibration_manifest", type=Path)
    ap.add_argument("artifact_dir", type=Path)
    ap.add_argument("--eval", action="append", default=[], metavar="NAME=META")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/hf/Qwen3-0.6B/model.safetensors")
    ap.add_argument("--layers", default="0,7,14,21,27")
    ap.add_argument("--projections", default="gate,up,down")
    ap.add_argument("--codebook-layers", default="1,8,15,22,26")
    ap.add_argument("--samples", type=int, default=1500000)
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    for attr in ("base", "calibration_manifest", "artifact_dir", "checkpoint", "report"):
        p = getattr(args, attr)
        setattr(args, attr, (ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    layers = [int(v) for v in args.layers.split(",") if v]
    training_layers = [int(v) for v in args.codebook_layers.split(",") if v]
    projections = [v for v in args.projections.split(",") if v]
    if (not layers or not training_layers or any(v < 0 or v >= 28 for v in layers + training_layers)
            or any(v not in STAGES for v in projections) or set(layers) & set(training_layers)):
        raise SystemExit("invalid or overlapping evaluation/codebook layers")
    if args.samples < 1024 or args.iterations < 1:
        raise SystemExit("--samples must be >=1024 and --iterations positive")
    if not args.eval:
        raise SystemExit("at least one held-out --eval NAME=META is required")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    base_sha256 = sha256(args.base)  # calibration and held-out dumps must come from the base model
    calibration = checked_manifest(args.calibration_manifest, base_sha256)
    evaluations = {}
    for item in args.eval:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise SystemExit(f"bad --eval {item!r}")
        path = Path(value)
        path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
        evaluations[name] = (path, checked_manifest(path, base_sha256))

    cbin_file, mm, header, blob = open_cbin(args.base)
    rotate = bool(header["config"].get("hadamard"))
    start = time.time()
    per_tensor_samples = max(1024, args.samples // (len(training_layers) * len(projections)))
    sample_parts = []
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        for layer in training_layers:
            for projection in projections:
                key = f"model.layers.{layer}.mlp.{HF_NAMES[projection]}.weight"
                W = sf.get_slice(key)[:].cuda().float()
                Wr = rotate_weight(W, rotate)
                part = normalized_samples(Wr, per_tensor_samples)
                sample_parts.append(part)
                emit("codebook_sample", layer=layer, projection=projection, samples=int(part.size),
                     mean=float(part.mean()), rms=float(np.sqrt(np.mean(part.astype(np.float64) ** 2))))
                del W, Wr
                torch.cuda.empty_cache()
    samples = np.concatenate(sample_parts)
    if samples.size > args.samples:
        index = np.linspace(0, samples.size - 1, args.samples).astype(np.int64)
        samples = samples[index]
    codebooks = {
        "uniform": uniform_codebook(),
        "gaussian": gaussian_codebook(),
        "empirical": fit_empirical_codebook(samples),
    }
    emit("codebooks", samples=int(samples.size), **{k: v.astype(int).tolist() for k, v in codebooks.items()})

    rows = []
    serialized_totals = {name: 0 for name in codebooks}
    total_weights = 0
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        for layer in layers:
            activation_cache = {}
            evaluation_cache = {}
            for projection in projections:
                stage = STAGES[projection]
                if stage not in activation_cache:
                    activation_cache[stage] = exact_activations(calibration, layer, stage).cuda()
                xc = activation_cache[stage]
                hdiag = xc.double().square().mean(0).float()
                key = f"model.layers.{layer}.mlp.{HF_NAMES[projection]}.weight"
                W = sf.get_slice(key)[:].cuda().float()
                Wr = rotate_weight(W, rotate)
                linear_name = f"layers.{layer}.{projection}"
                lm = header["linears"][linear_name]
                pw = tensor_from_cbin(mm, header, blob, linear_name + ".qweight").cuda()
                ps = tensor_from_cbin(mm, header, blob, linear_name + ".scales").cuda()
                po = tensor_from_cbin(mm, header, blob, linear_name + ".offsets").cuda() if lm.get("has_offsets") else None
                Wprod = dequantize_weight(pw, ps, po, int(lm["bits"]), int(lm["group"])).t().contiguous()
                candidate_weights = {}
                artifacts = {}
                for name, codebook in codebooks.items():
                    fitted = quantize_affine_lut(Wr, codebook, hdiag, iterations=args.iterations)
                    path = args.artifact_dir / f"l{layer}_{projection}_{name}.w3lut"
                    metadata = write_lut(path, fitted)
                    loaded = read_lut(path)
                    if not (torch.equal(fitted.codes, loaded.codes)
                            and torch.equal(fitted.scales, loaded.scales)
                            and torch.equal(fitted.offsets, loaded.offsets)
                            and np.array_equal(fitted.codebook, loaded.codebook)):
                        raise RuntimeError(f"serialized W3-LUT mismatch: {path}")
                    candidate_weights[name] = loaded.dequantize("cuda")
                    artifacts[name] = metadata
                    serialized_totals[name] += int(metadata["serialized_bytes"])
                total_weights += int(Wr.numel())
                row = {"layer": layer, "projection": projection, "N": int(Wr.shape[0]), "K": int(Wr.shape[1]),
                       "artifacts": artifacts, "evaluations": {}, "max_error_ratio": {name: 0.0 for name in codebooks}}
                for domain, (_, manifest) in evaluations.items():
                    cache_key = (domain, stage)
                    if cache_key not in evaluation_cache:
                        evaluation_cache[cache_key] = exact_activations(manifest, layer, stage).cuda()
                    xe = evaluation_cache[cache_key]
                    shipped = quality(xe, Wr, Wprod)
                    result = {"shipped_w4": shipped}
                    for name, candidate in candidate_weights.items():
                        metrics = quality(xe, Wr, candidate)
                        ratio = metrics["squared_error"] / max(shipped["squared_error"], 1e-30)
                        metrics["squared_error_vs_shipped_w4"] = ratio
                        result[name] = metrics
                        row["max_error_ratio"][name] = max(row["max_error_ratio"][name], ratio)
                    row["evaluations"][domain] = result
                rows.append(row)
                emit("projection", layer=layer, projection=projection, max_error_ratio=row["max_error_ratio"],
                     bpw={k: v["serialized_bpw"] for k, v in artifacts.items()})
                del W, Wr, pw, ps, po, Wprod, candidate_weights
                torch.cuda.empty_cache()

    names = list(codebooks)
    aggregates = aggregate(rows, names, list(evaluations))
    storage = {name: {"serialized_bytes": serialized_totals[name],
                      "weights": total_weights,
                      "effective_bpw": 8.0 * serialized_totals[name] / total_weights}
               for name in names}
    # A projection candidate is credible only if it is close to shipped W4 on
    # aggregate error in every held-out domain and has no catastrophic tensor.
    # This is a screen, not a complete-model quality claim.
    gates = {}
    for name in names:
        gates[name] = {
            "storage_le_3_75": storage[name]["effective_bpw"] <= 3.75,
            "worst_domain_error_le_1_5x_w4": aggregates[name]["worst_domain_error_ratio"] <= 1.5,
            "worst_tensor_error_le_2x_w4": aggregates[name]["worst_tensor_domain_error_ratio"] <= 2.0,
        }
        gates[name]["credible_for_cuda"] = all(gates[name].values())
    report = {
        "schema": "carthage.w3_lut_mlp_screen.v1",
        "command": " ".join(shlex.quote(v) for v in sys.argv),
        "classification": "measured offline projection screen; not complete-model quality or CUDA performance",
        "seed": args.seed,
        "base": str(args.base), "base_sha256": sha256(args.base),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "calibration_manifest": str(args.calibration_manifest),
        "calibration_manifest_sha256": file_hash(args.calibration_manifest),
        "evaluation_manifests": {k: {"path": str(v[0]), "sha256": file_hash(v[0])} for k, v in evaluations.items()},
        "evaluation_layers": layers, "codebook_training_layers": training_layers, "projections": projections,
        "activation_path": "native exact A8 codes * FP32 per-64 scales",
        "basis": "Hadamard-rotated" if rotate else "unrotated",
        "codebook_training_samples": int(samples.size),
        "codebooks": {k: v.astype(int).tolist() for k, v in codebooks.items()},
        "storage": storage, "aggregates": aggregates, "gates": gates, "results": rows,
        "elapsed_seconds": time.time() - start,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.report)
    mm.close()
    cbin_file.close()
    emit("complete", report=str(args.report), storage=storage, aggregates=aggregates, gates=gates,
         elapsed_seconds=report["elapsed_seconds"])


if __name__ == "__main__":
    main()
