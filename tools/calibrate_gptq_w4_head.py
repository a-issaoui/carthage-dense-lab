#!/usr/bin/env python3
"""Calibrate a power-of-two group W4 vocabulary head on hidden states from the production quantized engine.

The dump inputs must come from ``carthage-native dump`` on calibration documents.  This tool extracts only the
last residual stream of every token, applies the serialized final RMSNorm and the engine's per-64 INT8 activation
quantizer, builds the full 1024x1024 activation Hessian, and runs the repository's production GPTQ column solver.
Evaluation documents are never read here.  Output is a safetensors replacement consumed by make_hb_cbin.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import mmap
import os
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
from runtime.qlinear import pack_w4, unpack_w4  # noqa: E402

ALIGN = 256


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def emit(stage: str, **kw) -> None:
    print("@json " + json.dumps({"stage": stage, **kw}, sort_keys=True), flush=True)


def load_cbin_meta(path: Path):
    f = path.open("rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"CBIN0001":
        raise RuntimeError("bad CBIN magic")
    n = struct.unpack("<Q", mm[8:16])[0]
    h = json.loads(mm[16:16 + n])
    blob = (16 + n + ALIGN - 1) // ALIGN * ALIGN
    t = h["tensors"]["final_norm"]
    norm = np.frombuffer(mm[blob + t["offset"]:blob + t["offset"] + t["nbytes"]], np.float16).copy()
    mm.close()
    f.close()
    return h, norm


def final_states(path: Path, rows: int, hidden: int, vocab: int, chunk: int = 16) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) < 4 * vocab:
        raise RuntimeError(f"truncated dump {path}")
    body = np.frombuffer(raw[:len(raw) - 4 * vocab], np.float16)
    if rows % chunk or body.size % (rows * hidden):
        raise RuntimeError(f"unexpected dump layout {path}: {body.size} fp16 values")
    blocks = body.size // (rows * hidden)
    # Every 16-row forward writes layer inputs; the last block is the residual stream after the last transformer.
    return body.reshape(rows // chunk, blocks, chunk, hidden)[:, -1].reshape(rows, hidden).copy()


def production_head_activations(x: torch.Tensor, norm: torch.Tensor, eps: float) -> torch.Tensor:
    """Run production CUDA final RMSNorm/A8 and reconstruct the exact values consumed by the W4 head."""
    xh = x.cuda().half().contiguous()
    nh = norm.cuda().half().contiguous()
    y = carthage_qlinear.rms_norm(xh, nh, eps)
    a, scales, _ = carthage_qlinear.quantize_per_token(y, False)
    q = a.view(torch.int8).reshape(y.shape[0], y.shape[1]).float()
    return q * scales.repeat_interleave(64, dim=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("dumps", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/hf/Qwen3-0.6B/model.safetensors")
    ap.add_argument("--weight", default="lm_head.weight")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--chunk-rows", type=int, default=4096)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--mse", action="store_true")
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    if args.group < 64 or args.group > 1024 or args.group % 64 or 1024 % args.group:
        raise SystemExit("head calibration needs a multiple-of-64 group in [64,1024] dividing hidden=1024")
    if args.chunk_rows <= 0:  # no chunk would run: the uninitialised output tensors would be written
        raise SystemExit("--chunk-rows must be positive")
    for attr in ("base", "dumps", "checkpoint", "out"):
        p = getattr(args, attr)
        setattr(args, attr, (ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.report or args.out.with_suffix(args.out.suffix + ".json")
    report_path = (ROOT / report_path).resolve() if not report_path.is_absolute() else report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    t0 = time.time()

    header, norm_np = load_cbin_meta(args.base)
    cfg = header["config"]
    hidden, vocab = int(cfg["hidden"]), int(cfg["vocab"])
    manifest = json.loads((args.dumps / "meta.json").read_text())
    rows_per_dump = int(manifest["rows"])
    if (ROOT / manifest["model"]).resolve() != args.base:  # a relative path is ROOT-relative, as the CLI paths
        raise SystemExit("dump manifest was produced by a different base model")
    if manifest.get("model_sha256") != sha256(args.base):  # round-2: a base rebuilt in place, as the mlp / vproj calibrators
        raise SystemExit("dump manifest was produced by a different base model (model_sha256)")
    states = []
    for entry in manifest["dumps"]:
        p = ROOT / entry["path"]
        if p.stat().st_size != entry["bytes"] or sha256(p) != entry["sha256"]:
            raise SystemExit(f"dump checksum/size mismatch: {p}")
        states.append(torch.from_numpy(final_states(p, rows_per_dump, hidden, vocab)))
    x = torch.cat(states).cuda()
    norm = torch.from_numpy(norm_np).cuda()
    xq = production_head_activations(x, norm, float(cfg["eps"]))
    if not torch.isfinite(xq).all():
        raise SystemExit("non-finite calibrated head activations")
    H = xq.t() @ xq / xq.shape[0]
    eig = torch.linalg.eigvalsh(H.double()).cpu()
    emit("hessian", rows=xq.shape[0], hidden=hidden, min_eigenvalue=float(eig[0]),
         max_eigenvalue=float(eig[-1]), diagonal_min=float(H.diagonal().min()), diagonal_max=float(H.diagonal().max()),
         dump_manifest_sha256=sha256(args.dumps / "meta.json"))

    qweight = torch.empty((hidden // 8, vocab), dtype=torch.int32)
    scales = torch.empty((hidden // args.group, vocab), dtype=torch.float16)
    offsets = torch.empty_like(scales)
    cal_sse = cal_ref2 = cal_dot = cal_hat2 = 0.0
    max_abs = 0.0
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        if args.weight not in sf.keys() or tuple(sf.get_slice(args.weight).get_shape()) != (vocab, hidden):
            raise SystemExit(f"checkpoint {args.weight} does not match [{vocab},{hidden}]")
        ws = sf.get_slice(args.weight)
        for r0 in range(0, vocab, args.chunk_rows):
            r1 = min(vocab, r0 + args.chunk_rows)
            W = ws[r0:r1].float().cuda()
            q, s, o = gptq_v2.gptq(W, H.clone(), args.group, bits=4, act_order=args.act_order, mse=args.mse,
                                   block=max(128, args.group), damp=args.damp, name=f"lm_head rows {r0}:{r1}")
            qweight[:, r0:r1] = pack_w4(q.t().contiguous().cpu())
            scales[:, r0:r1] = s.cpu()
            offsets[:, r0:r1] = o.cpu()
            Wq = q.float() * s.float().t().repeat_interleave(args.group, 1) + o.float().t().repeat_interleave(args.group, 1)
            yr = xq @ W.t()
            yh = xq @ Wq.t()
            d = yh - yr
            cal_sse += d.double().square().sum().item()
            cal_ref2 += yr.double().square().sum().item()
            cal_hat2 += yh.double().square().sum().item()
            cal_dot += (yr.double() * yh.double()).sum().item()
            max_abs = max(max_abs, float(d.abs().max()))
            emit("gptq_chunk", row0=r0, row1=r1, calibration_squared_error=d.double().square().sum().item())
            del W, q, s, o, Wq, yr, yh, d
            torch.cuda.empty_cache()

    # Validate the bytes that will be serialized, independently of the solver's q tensor lifetime.
    probes = [0, vocab // 3, vocab // 2, vocab - 1]
    uq = unpack_w4(qweight[:, probes])
    if tuple(uq.shape) != (hidden, len(probes)) or int(uq.min()) < 0 or int(uq.max()) > 15:
        raise SystemExit("serialized qweight pack round-trip failed")
    tensors = {"lm_head.qweight": qweight, "lm_head.scales": scales, "lm_head.offsets": offsets}
    metadata = {
        "format": "carthage.gptq_w4_head.v1", "bits": "4", "group": str(args.group),
        "act_order": str(args.act_order).lower(), "mse": str(args.mse).lower(), "damp": str(args.damp),
        "base_sha256": sha256(args.base), "dump_manifest_sha256": sha256(args.dumps / "meta.json"),
        "checkpoint_sha256": sha256(args.checkpoint), "seed": str(args.seed),
    }
    save_file(tensors, str(args.out), metadata=metadata)
    serialized = sum(v.numel() * v.element_size() for v in tensors.values())
    report = {
        "schema": "carthage.gptq_w4_head.v1",
        "command": " ".join(shlex.quote(x) for x in sys.argv), "seed": args.seed,
        "base": str(args.base), "base_sha256": metadata["base_sha256"],
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": metadata["checkpoint_sha256"],
        "dump_manifest": str(args.dumps / "meta.json"), "dump_manifest_sha256": metadata["dump_manifest_sha256"],
        "calibration_rows": int(xq.shape[0]), "group": args.group, "act_order": args.act_order, "mse": args.mse,
        "damp": args.damp, "output": str(args.out), "output_sha256": sha256(args.out),
        "serialized_bytes": serialized, "effective_bpw": 8.0 * serialized / (vocab * hidden),
        "calibration_relative_squared_logit_error": cal_sse / cal_ref2,
        "calibration_cosine": cal_dot / (cal_ref2 * cal_hat2) ** 0.5,
        "calibration_max_absolute_logit_error": max_abs,
        "hessian_min_eigenvalue": float(eig[0]), "hessian_max_eigenvalue": float(eig[-1]),
        "activation_path": "production CUDA rms_norm + quantize_per_token",
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "elapsed_seconds": time.time() - t0,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    emit("complete", report=str(report_path), **{k: report[k] for k in
         ("output_sha256", "serialized_bytes", "effective_bpw", "calibration_relative_squared_logit_error",
          "calibration_cosine", "calibration_max_absolute_logit_error", "elapsed_seconds")})


if __name__ == "__main__":
    main()
