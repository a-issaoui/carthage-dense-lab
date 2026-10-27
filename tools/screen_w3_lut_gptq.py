#!/usr/bin/env python3
"""Full-Hessian W3-LUT GPTQ falsification on one real MLP projection."""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
from lut_format import gptq_affine_lut, read as read_lut, write as write_lut  # noqa: E402
from calibrate_gptq_w4_mlp import HF_NAMES, STAGES, checked_manifest, exact_activations  # noqa: E402
from calibrate_gptq_w4_vproj import open_cbin, quality, rotate_weight, sha256, tensor_from_cbin  # noqa: E402
from runtime.qlinear import dequantize_weight  # noqa: E402


def emit(stage: str, **values) -> None:
    print("@json " + json.dumps({"stage": stage, **values}, sort_keys=True), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("calibration_manifest", type=Path)
    ap.add_argument("artifact", type=Path)
    ap.add_argument("--eval", action="append", default=[], metavar="NAME=META")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/hf/Qwen3-0.6B/model.safetensors")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--projection", choices=tuple(STAGES), default="down")
    ap.add_argument("--codebook", default="-127,-80,-45,-15,15,45,80,127")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--iterations", type=int, default=6)
    ap.add_argument("--no-act-order", action="store_true")
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    for attr in ("base", "calibration_manifest", "artifact", "checkpoint", "report"):
        p = getattr(args, attr)
        setattr(args, attr, (ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    if not 0 <= args.layer < 28 or args.iterations < 1 or args.damp <= 0 or not args.eval:
        raise SystemExit("invalid layer/iterations/damp or missing held-out --eval")
    codebook = np.asarray([int(v) for v in args.codebook.split(",")], dtype=np.int16)
    if codebook.shape != (8,) or codebook.min() < -128 or codebook.max() > 127 or not np.all(codebook[1:] > codebook[:-1]):
        raise SystemExit("--codebook must contain eight increasing int8 values")
    codebook = codebook.astype(np.int8)
    torch.manual_seed(args.seed)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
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
    stage = STAGES[args.projection]
    start = time.time()
    xc = exact_activations(calibration, args.layer, stage).cuda()
    emit("calibration", rows=int(xc.shape[0]), k=int(xc.shape[1]), finite=bool(torch.isfinite(xc).all()))
    H = xc.t() @ xc / xc.shape[0]
    if not bool(torch.isfinite(H).all()):
        raise RuntimeError("non-finite calibration Hessian")
    emit("hessian", shape=list(H.shape), trace=float(torch.trace(H)), symmetry_maxabs=float((H - H.t()).abs().max()))
    del xc
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        key = f"model.layers.{args.layer}.mlp.{HF_NAMES[args.projection]}.weight"
        W = sf.get_slice(key)[:].cuda().float()
    Wr = rotate_weight(W, rotate)
    torch.cuda.synchronize()
    fit_start = time.time()
    fitted = gptq_affine_lut(Wr, H, codebook, act_order=not args.no_act_order,
                             damp=args.damp, iterations=args.iterations,
                             name=f"L{args.layer} {args.projection} W3-LUT")
    torch.cuda.synchronize()
    fit_seconds = time.time() - fit_start
    metadata = write_lut(args.artifact, fitted)
    loaded = read_lut(args.artifact)
    if not (torch.equal(fitted.codes, loaded.codes) and torch.equal(fitted.scales, loaded.scales)
            and torch.equal(fitted.offsets, loaded.offsets) and np.array_equal(fitted.codebook, loaded.codebook)):
        raise RuntimeError("serialized W3-LUT roundtrip mismatch")
    Wlut = loaded.dequantize("cuda")
    if not bool(torch.isfinite(Wlut).all()):
        raise RuntimeError("non-finite serialized W3-LUT dequantization")
    emit("fit", seconds=fit_seconds, artifact=metadata)

    linear_name = f"layers.{args.layer}.{args.projection}"
    lm = header["linears"][linear_name]
    pw = tensor_from_cbin(mm, header, blob, linear_name + ".qweight").cuda()
    ps = tensor_from_cbin(mm, header, blob, linear_name + ".scales").cuda()
    po = tensor_from_cbin(mm, header, blob, linear_name + ".offsets").cuda() if lm.get("has_offsets") else None
    Wprod = dequantize_weight(pw, ps, po, int(lm["bits"]), int(lm["group"])).t().contiguous()
    results = {}
    for domain, (_, manifest) in evaluations.items():
        xe = exact_activations(manifest, args.layer, stage).cuda()
        candidate = quality(xe, Wr, Wlut)
        shipped = quality(xe, Wr, Wprod)
        candidate["squared_error_vs_shipped_w4"] = candidate["squared_error"] / max(shipped["squared_error"], 1e-30)
        results[domain] = {"w3_lut_gptq": candidate, "shipped_w4": shipped}
        emit("evaluation", domain=domain, w3_lut_gptq=candidate, shipped_w4=shipped)
        del xe
    worst_ratio = max(v["w3_lut_gptq"]["squared_error_vs_shipped_w4"] for v in results.values())
    gate = {"storage_le_3_75": metadata["serialized_bpw"] <= 3.75,
            "worst_domain_error_le_1_5x_w4": worst_ratio <= 1.5}
    gate["credible_for_cuda"] = all(gate.values())
    report = {
        "schema": "carthage.w3_lut_gptq_screen.v1",
        "command": " ".join(shlex.quote(v) for v in sys.argv),
        "classification": "measured full-Hessian projection screen; not complete-model quality or CUDA performance",
        "seed": args.seed, "base": str(args.base), "base_sha256": sha256(args.base),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256(args.checkpoint),
        "calibration_manifest": str(args.calibration_manifest),
        "evaluation_manifests": {k: str(v[0]) for k, v in evaluations.items()},
        "layer": args.layer, "projection": args.projection, "basis": "Hadamard" if rotate else "plain",
        "codebook": codebook.astype(int).tolist(), "act_order": not args.no_act_order,
        "damp": args.damp, "iterations": args.iterations, "artifact": metadata,
        "fit_seconds": fit_seconds, "results": results, "worst_domain_error_ratio": worst_ratio,
        "gate": gate, "elapsed_seconds": time.time() - start,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
    }
    temporary = args.report.with_suffix(args.report.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.report)
    mm.close()
    cbin_file.close()
    emit("complete", report=str(args.report), worst_domain_error_ratio=worst_ratio, gate=gate,
         elapsed_seconds=report["elapsed_seconds"])


if __name__ == "__main__":
    main()
