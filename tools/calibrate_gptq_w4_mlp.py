#!/usr/bin/env python3
"""Fit GPTQ MLP tensors (W4 by default; --bits 5 / 6 for tools/make_hb_cbin.py) from the exact A8 values consumed by
the CUDA engine. W4 output is packed (qweight); W5 / W6 output is raw codes (qcodes [K, N] uint8)."""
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
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import gptq_v2  # noqa: E402
from calibrate_gptq_w4_vproj import open_cbin, quality, rotate_weight, sha256, tensor_from_cbin  # noqa: E402
from runtime.qlinear import dequantize_weight, pack_w4, unpack_w4  # noqa: E402

MAGIC, VERSION = 0x51443841, 1
HEADER = struct.Struct("<10I")
STAGES = {"gate": 1, "up": 1, "down": 2}
HF_NAMES = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}


def checked_manifest(path: Path, base_sha256: str) -> dict:
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "carthage.mlp_a8_dump.v1":
        raise RuntimeError(f"{path}: wrong schema")
    if manifest.get("model_sha256") != base_sha256:  # A8 inputs of another model would fit the wrong activations
        raise RuntimeError(f"{path}: dumps were captured from a different model than the base")
    for entry in manifest["files"]:
        p = ROOT / entry["path"]
        if p.stat().st_size != entry["bytes"] or sha256(p) != entry["sha256"]:
            raise RuntimeError(f"{p}: checksum/size mismatch")
    return manifest


def exact_activations(manifest: dict, layer_wanted: int, stage_wanted: int) -> torch.Tensor:
    rows = []
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        with path.open("rb") as f:
            sequence = 0
            while raw := f.read(HEADER.size):
                if len(raw) != HEADER.size:
                    raise RuntimeError(f"{path}: truncated header")
                magic, version, seq, stage, layer, nrows, k, chunks, code_bytes, count = HEADER.unpack(raw)
                if magic != MAGIC or version != VERSION or seq != sequence or code_bytes != nrows * k or count != nrows * chunks:
                    raise RuntimeError(f"{path}: invalid record {sequence}")
                if layer != layer_wanted or stage != stage_wanted:
                    f.seek(code_bytes + count * 8, 1)
                    sequence += 1
                    continue
                codes = np.frombuffer(f.read(code_bytes), np.int8).copy()
                scales = np.frombuffer(f.read(count * 4), np.float32).copy()
                sums = np.frombuffer(f.read(count * 4), np.int32).copy()
                if codes.size != code_bytes or scales.size != count or sums.size != count:
                    raise RuntimeError(f"{path}: truncated record {sequence}")
                # Revalidate the native writer's invariant when consuming the artifact.
                actual_sums = codes.reshape(count, 64).astype(np.int32).sum(1)
                if not np.array_equal(actual_sums, sums):
                    raise RuntimeError(f"{path}: activation sums mismatch in record {sequence}")
                q = torch.from_numpy(codes.reshape(nrows, k)).float()
                s = torch.from_numpy(scales.reshape(nrows, chunks)).repeat_interleave(64, 1)
                rows.append(q * s)
                sequence += 1
    if not rows:
        raise RuntimeError(f"no records for layer={layer_wanted}, stage={stage_wanted}")
    result = torch.cat(rows)
    if result.shape[0] != int(manifest["rows"]):
        raise RuntimeError(f"row mismatch: got {result.shape[0]}, expected {manifest['rows']}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("calibration_manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--eval", action="append", default=[], metavar="NAME=META")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/hf/Qwen3-0.6B/model.safetensors")
    ap.add_argument("--layers", default="14")
    ap.add_argument("--projections", default="gate,up,down")
    ap.add_argument("--group", type=int, default=128)
    ap.add_argument("--bits", type=int, default=4, choices=(4, 5, 6))
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--act-order", action="store_true")
    ap.add_argument("--mse", action="store_true")
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    for attr in ("base", "calibration_manifest", "checkpoint", "out"):
        p = getattr(args, attr)
        setattr(args, attr, (ROOT / p).resolve() if not p.is_absolute() else p.resolve())
    if args.group not in (64, 128, 256) or args.group % 64:
        raise SystemExit("controlled MLP experiment supports group 64/128/256")
    layers = [int(v) for v in args.layers.split(",") if v]
    projections = [v for v in args.projections.split(",") if v]
    if (not layers or any(v < 0 or v >= 28 for v in layers) or not projections
            or any(v not in STAGES for v in projections)
            or len(set(layers)) != len(layers) or len(set(projections)) != len(projections)):  # duplicates: bpw counts
        raise SystemExit("bad layers/projections")
    torch.manual_seed(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.report or args.out.with_suffix(args.out.suffix + ".json")
    report_path = (ROOT / report_path).resolve() if not report_path.is_absolute() else report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    base_sha256 = sha256(args.base)
    calibration = checked_manifest(args.calibration_manifest, base_sha256)
    evaluations = {}
    for item in args.eval:
        name, sep, value = item.partition("=")
        if not sep or not name:
            raise SystemExit(f"bad --eval {item!r}")
        p = Path(value)
        p = (ROOT / p).resolve() if not p.is_absolute() else p.resolve()
        evaluations[name] = (p, checked_manifest(p, base_sha256))

    cbin_file, mm, header, blob = open_cbin(args.base)
    rotate = bool(header["config"].get("hadamard"))
    outputs, results = {}, []
    start = time.time()
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        for layer in layers:
            stage_cache = {}
            eval_cache: dict[tuple[str, int], torch.Tensor] = {}
            for projection in projections:
                stage = STAGES[projection]
                if stage not in stage_cache:
                    stage_cache[stage] = exact_activations(calibration, layer, stage).cuda()
                xc = stage_cache[stage]
                K = int(xc.shape[1])
                if K % args.group:
                    raise RuntimeError(f"{projection}: K={K} not divisible by group={args.group}")
                hf_key = f"model.layers.{layer}.mlp.{HF_NAMES[projection]}.weight"
                W = sf.get_slice(hf_key)[:].cuda().float()
                Wr = rotate_weight(W, rotate)
                H = xc.t() @ xc / xc.shape[0]
                q, s, o = gptq_v2.gptq(Wr, H, args.group, bits=args.bits, act_order=args.act_order, mse=args.mse,
                                       block=128, damp=args.damp, name=f"layer {layer} {projection}")
                codes = q.t().contiguous().cpu().to(torch.uint8)
                if args.bits == 4:
                    packed = pack_w4(q.t().contiguous().cpu())
                    roundtrip = unpack_w4(packed).to(torch.uint8)
                    if not torch.equal(roundtrip, codes):
                        raise RuntimeError(f"W4 pack roundtrip failed for layer {layer} {projection}")
                else:
                    if int(codes.max()) >= 2 ** args.bits:
                        raise RuntimeError(f"W{args.bits} code out of range for layer {layer} {projection}")
                    roundtrip = codes
                q_serialized = roundtrip.cuda().t().float()
                W4 = q_serialized * s.float().t().repeat_interleave(args.group, 1) + o.float().t().repeat_interleave(args.group, 1)

                linear_name = f"layers.{layer}.{projection}"
                lm = header["linears"][linear_name]
                pw = tensor_from_cbin(mm, header, blob, linear_name + ".qweight").cuda()
                ps = tensor_from_cbin(mm, header, blob, linear_name + ".scales").cuda()
                po = tensor_from_cbin(mm, header, blob, linear_name + ".offsets").cuda() if lm.get("has_offsets") else None
                Wprod = dequantize_weight(pw, ps, po, int(lm["bits"]), int(lm["group"])).t().contiguous()
                row = {"layer": layer, "projection": projection, "K": K, "N": int(W.shape[0]), "evaluations": {}}
                for domain, (_, manifest) in evaluations.items():
                    cache_key = (domain, stage)
                    if cache_key not in eval_cache:
                        eval_cache[cache_key] = exact_activations(manifest, layer, stage).cuda()
                    xe = eval_cache[cache_key]
                    candidate = quality(xe, Wr, W4)
                    production = quality(xe, Wr, Wprod)
                    candidate["squared_error_vs_shipped_w4_ratio"] = candidate["squared_error"] / max(production["squared_error"], 1e-30)
                    row["evaluations"][domain] = {f"candidate_group{args.group}_vs_bf16": candidate,
                                                   f"shipped_group{int(lm['group'])}_vs_bf16": production}
                key = f"model.layers.{layer}.mlp.{HF_NAMES[projection]}"
                if args.bits == 4:
                    outputs[key + ".qweight"] = packed
                else:
                    outputs[key + ".qcodes"] = codes
                outputs[key + ".scales"] = s.cpu()
                outputs[key + ".offsets"] = o.cpu()
                results.append(row)
                print("@json " + json.dumps({"stage": "projection", **row}, sort_keys=True), flush=True)
                del W, Wr, H, q, s, o, W4, pw, ps, po, Wprod
                torch.cuda.empty_cache()

    metadata = {"format": "carthage.gptq_w4_mlp.v1", "bits": str(args.bits), "group": str(args.group),
                "layers": ",".join(map(str, layers)), "projections": ",".join(projections),
                "act_order": str(args.act_order).lower(), "mse": str(args.mse).lower(), "damp": str(args.damp),
                "seed": str(args.seed), "base_sha256": base_sha256,
                "calibration_manifest_sha256": sha256(args.calibration_manifest),
                "checkpoint_sha256": sha256(args.checkpoint)}
    save_file(outputs, str(args.out), metadata=metadata)
    serialized = sum(t.numel() * t.element_size() for t in outputs.values())
    weights = sum(r["K"] * r["N"] for r in results)
    report = {
        "schema": "carthage.gptq_w4_mlp.v1", "command": " ".join(shlex.quote(v) for v in sys.argv),
        "seed": args.seed, "base": str(args.base), "base_sha256": metadata["base_sha256"],
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": metadata["checkpoint_sha256"],
        "calibration_manifest": str(args.calibration_manifest),
        "calibration_manifest_sha256": metadata["calibration_manifest_sha256"],
        "evaluation_manifests": {k: {"path": str(v[0]), "sha256": sha256(v[0])} for k, v in evaluations.items()},
        "layers": layers, "projections": projections, "group": args.group, "bits": args.bits, "act_order": args.act_order,
        "mse": args.mse, "damp": args.damp, "output": str(args.out), "output_sha256": sha256(args.out),
        "serialized_bytes": serialized, "weights": weights, "effective_bpw": 8.0 * serialized / weights,
        "activation_path": "native exact A8 codes * fp32 per-64 scales", "results": results,
        "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(), "elapsed_seconds": time.time() - start,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    mm.close()
    cbin_file.close()
    print("@json " + json.dumps({"stage": "complete", "report": str(report_path), "output": str(args.out),
                                  "effective_bpw": report["effective_bpw"]}, sort_keys=True))


if __name__ == "__main__":
    main()
