#!/usr/bin/env python3
"""Compare the former torch activation simulation with the exact production CUDA RMSNorm/A8 path."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import carthage_qlinear  # noqa: E402
import calibrate_gptq_w4_vproj as vcal  # noqa: E402


def legacy_rms(x: torch.Tensor, norm: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    y = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).half()
    return (y * norm.half()).half()


def legacy_quant(y: torch.Tensor, rotate: bool) -> tuple[torch.Tensor, torch.Tensor]:
    z = vcal.hadamard64_cuda(y.float()) if rotate else y.float()
    chunks = z.reshape(z.shape[0], z.shape[1] // 64, 64)
    amax = chunks.abs().amax(-1, keepdim=True).clamp_min(1e-8)
    q = torch.round(chunks * (127.0 / amax)).clamp(-127, 127).to(torch.int8)
    return q.reshape_as(y), (amax / 127.0).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("dumps", type=Path)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    for name in ("model", "dumps", "out"):
        p = getattr(args, name)
        setattr(args, name, (ROOT / p).resolve() if not p.is_absolute() else p.resolve())

    f, mm, header, blob = vcal.open_cbin(args.model)
    cfg = header["config"]
    nl, hidden, vocab = int(cfg["layers"]), int(cfg["hidden"]), int(cfg["vocab"])
    layers = list(range(nl)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    manifest = vcal.checked_manifest(args.dumps, vcal.sha256(args.model))  # the dumps must come from this model
    results = []
    for layer in layers:
        x = vcal.layer_states(args.dumps, manifest, layer, hidden, vocab).cuda().contiguous()
        norm = vcal.tensor_from_cbin(mm, header, blob, f"layers.{layer}.in_norm").cuda().contiguous()
        approx_y = legacy_rms(x, norm, float(cfg["eps"]))
        exact_y = carthage_qlinear.rms_norm(x, norm, float(cfg["eps"]))
        approx_q, approx_s = legacy_quant(approx_y, bool(cfg.get("hadamard")))
        exact_a, exact_s, exact_sum = carthage_qlinear.quantize_per_token(exact_y, bool(cfg.get("hadamard")))
        exact_q = exact_a.view(torch.int8).reshape_as(exact_y)
        approx_sum = approx_q.reshape(-1, hidden // 64, 64).int().sum(-1)
        approx_dq = approx_q.float() * approx_s.repeat_interleave(64, 1)
        exact_dq = exact_q.float() * exact_s.repeat_interleave(64, 1)
        diff = approx_dq.double() - exact_dq.double()
        result = {
            "layer": layer,
            "elements": exact_y.numel(),
            "chunks": exact_s.numel(),
            "rms_fp16_mismatches": int((approx_y != exact_y).sum()),
            "rms_max_abs": float((approx_y.float() - exact_y.float()).abs().max()),
            "a8_code_mismatches": int((approx_q != exact_q).sum()),
            "a8_sum_mismatches": int((approx_sum != exact_sum).sum()),
            "a8_scale_bit_mismatches": int((approx_s != exact_s).sum()),
            "a8_scale_max_abs": float((approx_s - exact_s).abs().max()),
            "dequant_max_abs": float(diff.abs().max()),
            "dequant_relative_l2": float(torch.linalg.vector_norm(diff) /
                                         torch.linalg.vector_norm(exact_dq.double())),
        }
        results.append(result)
        print("@json " + json.dumps(result, sort_keys=True), flush=True)

    report = {
        "schema": "carthage.activation_semantics_debug.v1",
        "model": str(args.model),
        "model_sha256": vcal.sha256(args.model),
        "dumps": str(args.dumps),
        "manifest_sha256": vcal.sha256(args.dumps / "meta.json"),
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python": platform.python_version(),
        "layers": results,
        "aggregate": {
            "rms_fp16_mismatches": sum(x["rms_fp16_mismatches"] for x in results),
            "a8_code_mismatches": sum(x["a8_code_mismatches"] for x in results),
            "a8_sum_mismatches": sum(x["a8_sum_mismatches"] for x in results),
            "max_dequant_relative_l2": max(x["dequant_relative_l2"] for x in results),
            "max_dequant_absolute": max(x["dequant_max_abs"] for x in results),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("@json " + json.dumps({"stage": "complete", "out": str(args.out), **report["aggregate"]}, sort_keys=True))
    mm.close()
    f.close()


if __name__ == "__main__":
    main()
