#!/usr/bin/env python3
"""Fit selected Qwen3 v_proj tensors to W4 from production-engine layer inputs.

The native ``dump`` format records the fp16 residual stream before every layer.  This tool applies that layer's
serialized input RMSNorm, the model's 64-wide Hadamard transform, and the production per-64 INT8 activation
quantizer before constructing the GPTQ Hessian.  Calibration and evaluation dump manifests are separate; evaluation
rows are never used for fitting.  Quality is reported against both the BF16 checkpoint weight and the exact
serialized W8 v_proj currently used by the production artifact.

The safetensors output uses the same keys as ``scripts/gptq_dense.py`` and can be consumed by
``tools/make_hb_cbin.py``.  A subset of layers is useful as a cheap falsification screen before fitting all 28.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import shlex
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import carthage_qlinear  # noqa: E402
import gptq_v2  # noqa: E402
from runtime.qlinear import dequantize_weight, pack_w4  # noqa: E402

ALIGN = 256


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def emit(stage: str, **values) -> None:
    print("@json " + json.dumps({"stage": stage, **values}, sort_keys=True), flush=True)


def open_cbin(path: Path):
    f = path.open("rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"CBIN0001":
        raise RuntimeError("bad CBIN magic")
    n = struct.unpack("<Q", mm[8:16])[0]
    header = json.loads(mm[16:16 + n])
    blob = (16 + n + ALIGN - 1) // ALIGN * ALIGN
    return f, mm, header, blob


def tensor_from_cbin(mm: mmap.mmap, header: dict, blob: int, name: str) -> torch.Tensor:
    t = header["tensors"][name]
    dtype = {"f16": np.float16, "i32": np.int32}[t["dtype"]]
    a = np.frombuffer(mm, dtype=dtype, count=int(t["nbytes"]) // np.dtype(dtype).itemsize,
                      offset=blob + int(t["offset"])).copy().reshape(t["shape"])
    return torch.from_numpy(a)


def checked_manifest(path: Path, base_sha256: str) -> dict:
    m = json.loads((path / "meta.json").read_text())
    if m.get("model_sha256") != base_sha256:  # layer inputs of another (same-shaped) model fit the wrong activations
        raise RuntimeError(f"{path}: dumps were produced by a different model than the base")
    if int(m["rows"]) % 16:
        raise RuntimeError(f"{path}: rows must be divisible by native dump chunk 16")
    for e in m["dumps"]:
        p = ROOT / e["path"]
        if p.stat().st_size != int(e["bytes"]) or sha256(p) != e["sha256"]:
            raise RuntimeError(f"dump checksum/size mismatch: {p}")
    return m


def layer_states(directory: Path, manifest: dict, layer: int, hidden: int, vocab: int) -> torch.Tensor:
    """Extract one layer's [rows, hidden] pre-layer residual stream without retaining unrelated dump blocks."""
    rows = int(manifest["rows"])
    result = []
    for e in manifest["dumps"]:
        p = ROOT / e["path"]
        raw = p.read_bytes()
        body = np.frombuffer(raw[:len(raw) - 4 * vocab], np.float16)
        if body.size % (rows * hidden):
            raise RuntimeError(f"unexpected dump layout: {p}")
        blocks = body.size // (rows * hidden)
        if layer >= blocks - 1:
            raise RuntimeError(f"dump has {blocks - 1} layer inputs, requested layer {layer}")
        x = body.reshape(rows // 16, blocks, 16, hidden)[:, layer].reshape(rows, hidden).copy()
        result.append(torch.from_numpy(x))
    return torch.cat(result)


def hadamard64_cuda(x: torch.Tensor) -> torch.Tensor:
    """CUDA quantizer's staged 64-wide FWHT order, operating on fp32 values loaded from fp16 RMSNorm output."""
    # ``float()`` aliases an already-fp32 input; clone so calibration never mutates the RMSNorm values in place.
    y = x.reshape(-1, 64).float().clone()
    for h in (1, 2, 4, 8, 16, 32):
        z = y.reshape(-1, 64 // (2 * h), 2, h)
        p, q = z[:, :, 0].clone(), z[:, :, 1].clone()
        z[:, :, 0] = p + q
        z[:, :, 1] = p - q
    return (y * 0.125).reshape_as(x)


def production_attn_input(x: torch.Tensor, norm: torch.Tensor, eps: float, rotate: bool) -> torch.Tensor:
    """Run the production CUDA RMSNorm and A8 kernels, then reconstruct their exact serialized A8 values.

    Reusing the exported kernels matters here: an algebraically equivalent torch reduction does not have the same
    256-thread FP32 reduction tree as ``rms_norm_kernel``.  Even when the resulting fp16 RMSNorm values agree almost
    everywhere, values on an INT8 rounding boundary can select a different code.  The returned matrix is q * scale,
    using the exact int8 bytes and fp32 per-64 scales consumed by the DP4A projection kernel.
    """
    xh = x.cuda().half().contiguous()
    nh = norm.cuda().half().contiguous()
    y = carthage_qlinear.rms_norm(xh, nh, eps)
    a, scales, _ = carthage_qlinear.quantize_per_token(y, rotate)
    q = a.view(torch.int8).reshape(y.shape[0], y.shape[1]).float()
    return q * scales.repeat_interleave(64, dim=1)


def rotate_weight(W: torch.Tensor, rotate: bool) -> torch.Tensor:
    if not rotate:
        return W.float()
    # This is the converter's weight-side operation (W R); unlike activation capture it was produced by torch matmul.
    h = torch.ones(1, 1, device=W.device)
    while h.shape[0] < 64:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (W.float().reshape(W.shape[0], -1, 64) @ (h / 8.0)).reshape_as(W)


@torch.no_grad()
def quality(x: torch.Tensor, reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    yr = x @ reference.t()
    yh = x @ candidate.t()
    d = yh - yr
    row_ref = yr.double().square().sum(-1)
    row_err = d.double().square().sum(-1)
    rel = torch.sqrt(row_err / row_ref.clamp_min(1e-30))
    cos = torch.nn.functional.cosine_similarity(yr.float(), yh.float(), dim=-1)
    return {
        "squared_error": float(row_err.sum()),
        "reference_energy": float(row_ref.sum()),
        "relative_squared_error": float(row_err.sum() / row_ref.sum()),
        "relative_l2_p50": float(torch.quantile(rel, 0.50)),
        "relative_l2_p99": float(torch.quantile(rel, 0.99)),
        "cosine_mean": float(cos.double().mean()),
        "max_absolute_error": float(d.abs().max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path, help="production CBIN whose layer inputs were dumped")
    ap.add_argument("calibration_dumps", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--eval", action="append", default=[], metavar="NAME=DIR",
                    help="held-out dump directory; repeat for multiple domains")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/hf/Qwen3-0.6B/model.safetensors")
    ap.add_argument("--layers", default="0,7,14,21,27", help="comma list or 'all'")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--mse", action="store_true")
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    for attr in ("base", "calibration_dumps", "checkpoint", "out"):
        p = getattr(args, attr)
        setattr(args, attr, (ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.report or args.out.with_suffix(args.out.suffix + ".json")
    report_path = (ROOT / report_path).resolve() if not report_path.is_absolute() else report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    t0 = time.time()

    f, mm, header, blob = open_cbin(args.base)
    cfg = header["config"]
    if cfg["model_type"] != "qwen3" or int(cfg["hidden"]) != 1024:
        raise SystemExit("this controlled experiment currently supports Qwen3 hidden=1024")
    if args.group != 64:
        raise SystemExit("v_proj screen is fixed to the production group-64 comparison")
    nl, hidden, vocab = int(cfg["layers"]), int(cfg["hidden"]), int(cfg["vocab"])
    layers = list(range(nl)) if args.layers == "all" else [int(x) for x in args.layers.split(",") if x]
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= nl:
        raise SystemExit(f"bad --layers {args.layers!r}")
    base_sha256 = sha256(args.base)
    cal_manifest = checked_manifest(args.calibration_dumps, base_sha256)
    eval_dirs = {}
    for spec in args.eval:
        name, sep, directory = spec.partition("=")
        if not sep or not name:
            raise SystemExit(f"bad --eval {spec!r}; expected NAME=DIR")
        p = Path(directory)
        p = (ROOT / p).resolve() if not p.is_absolute() else p.resolve()
        eval_dirs[name] = (p, checked_manifest(p, base_sha256))

    tensors, results = {}, []
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        for li in layers:
            key = f"model.layers.{li}.self_attn.v_proj"
            wkey = key + ".weight"
            if wkey not in sf.keys() or tuple(sf.get_slice(wkey).get_shape()) != (hidden, hidden):
                raise RuntimeError(f"checkpoint tensor missing/wrong shape: {wkey}")
            norm = tensor_from_cbin(mm, header, blob, f"layers.{li}.in_norm")
            xc = production_attn_input(layer_states(args.calibration_dumps, cal_manifest, li, hidden, vocab), norm,
                                       float(cfg["eps"]), bool(cfg.get("hadamard")))
            H = xc.t() @ xc / xc.shape[0]
            W = sf.get_slice(wkey)[:].cuda().float()
            Wr = rotate_weight(W, bool(cfg.get("hadamard")))
            q, s, o = gptq_v2.gptq(Wr, H.clone(), args.group, bits=4, act_order=args.act_order, mse=args.mse,
                                   block=128, damp=args.damp, name=f"layer {li} v_proj")
            W4 = q.float() * s.float().t().repeat_interleave(args.group, 1) + o.float().t().repeat_interleave(args.group, 1)

            lm = header["linears"][f"layers.{li}.v"]
            qw8 = tensor_from_cbin(mm, header, blob, f"layers.{li}.v.qweight").cuda()
            sc8 = tensor_from_cbin(mm, header, blob, f"layers.{li}.v.scales").cuda()
            of8 = tensor_from_cbin(mm, header, blob, f"layers.{li}.v.offsets").cuda() if lm.get("has_offsets") else None
            W8 = dequantize_weight(qw8, sc8, of8, int(lm["bits"]), int(lm["group"])).t().contiguous()
            # A same-input, already-shipped W4 projection is a more useful local-error yardstick than W8 alone.
            qkey = f"model.layers.{li}.self_attn.q_proj.weight"
            Wq_ref = rotate_weight(sf.get_slice(qkey)[:].cuda().float(), bool(cfg.get("hadamard")))
            qm = header["linears"][f"layers.{li}.q"]
            qpw = tensor_from_cbin(mm, header, blob, f"layers.{li}.q.qweight").cuda()
            qsc = tensor_from_cbin(mm, header, blob, f"layers.{li}.q.scales").cuda()
            qof = tensor_from_cbin(mm, header, blob, f"layers.{li}.q.offsets").cuda() if qm.get("has_offsets") else None
            Wq_prod = dequantize_weight(qpw, qsc, qof, int(qm["bits"]), int(qm["group"])).t().contiguous()
            layer_result = {"layer": li, "calibration_rows": int(xc.shape[0]), "evaluations": {}}
            for domain, (directory, manifest) in eval_dirs.items():
                xe = production_attn_input(layer_states(directory, manifest, li, hidden, vocab), norm,
                                           float(cfg["eps"]), bool(cfg.get("hadamard")))
                q4 = quality(xe, Wr, W4)
                q8 = quality(xe, Wr, W8)
                qq = quality(xe, Wq_ref, Wq_prod)
                q4["squared_error_vs_serialized_w8_ratio"] = q4["squared_error"] / max(q8["squared_error"], 1e-30)
                layer_result["evaluations"][domain] = {"candidate_w4_vs_bf16": q4,
                                                        "production_w8_vs_bf16": q8,
                                                        "shipped_q_proj_w4_vs_bf16": qq}
                del xe
            tensors[key + ".qweight"] = pack_w4(q.t().contiguous().cpu())
            tensors[key + ".scales"] = s.cpu()
            tensors[key + ".offsets"] = o.cpu()
            results.append(layer_result)
            emit("layer", **layer_result)
            del xc, H, W, Wr, q, s, o, W4, qw8, sc8, of8, W8, Wq_ref, qpw, qsc, qof, Wq_prod
            torch.cuda.empty_cache()

    metadata = {"format": "carthage.gptq_w4_vproj.v1", "bits": "4", "group": str(args.group),
                "act_order": str(args.act_order).lower(), "mse": str(args.mse).lower(), "damp": str(args.damp),
                "base_sha256": base_sha256, "calibration_manifest_sha256": sha256(args.calibration_dumps / "meta.json"),
                "checkpoint_sha256": sha256(args.checkpoint), "seed": str(args.seed), "layers": ",".join(map(str, layers))}
    save_file(tensors, str(args.out), metadata=metadata)
    serialized = sum(t.numel() * t.element_size() for t in tensors.values())
    report = {
        "schema": "carthage.gptq_w4_vproj.v1", "command": " ".join(shlex.quote(x) for x in sys.argv),
        "seed": args.seed, "base": str(args.base), "base_sha256": metadata["base_sha256"],
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": metadata["checkpoint_sha256"],
        "calibration_dumps": str(args.calibration_dumps), "calibration_manifest_sha256": metadata["calibration_manifest_sha256"],
        "evaluation_dumps": {k: {"path": str(v[0]), "manifest_sha256": sha256(v[0] / "meta.json")} for k, v in eval_dirs.items()},
        "layers": layers, "group": args.group, "act_order": args.act_order, "mse": args.mse, "damp": args.damp,
        "output": str(args.out), "output_sha256": sha256(args.out), "serialized_bytes": serialized,
        "effective_bpw": 8.0 * serialized / (len(layers) * hidden * hidden), "results": results,
        "activation_path": "production CUDA rms_norm + quantize_per_token",
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "elapsed_seconds": time.time() - t0,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    mm.close()
    f.close()
    emit("complete", report=str(report_path), output_sha256=report["output_sha256"], layers=layers,
         serialized_bytes=serialized, effective_bpw=report["effective_bpw"], elapsed_seconds=report["elapsed_seconds"])


if __name__ == "__main__":
    main()
