#!/usr/bin/env python3
"""Replace one CBIN vocabulary head with deterministic W4 (symmetric or asymmetric).

Serialized convention (shared by runtime/qlinear.py, native loader, CPU and CUDA kernels): codes 0..15 encode
signed integers -8..7 as code = signed + 8.  Only one FP16 scale is stored per 64 weights; the implicit offset is
-8 * scale.  This script never changes the embedding or transformer tensors in the base artifact.

Two scale rules are supported for either format:
  range: smallest FP16 scale that covers each group's positive/negative extrema with -8..7.
  mse:   independently search smaller scales and choose the one minimizing weight MSE in each group.

Every stage prints a machine-readable ``@json`` record.  The sidecar contains exact commands, hashes, versions,
quantization statistics and serialized byte counts; performance and model-quality claims belong in later reports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import shlex
import struct
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.qlinear import pack_w4, unpack_w4  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
from cbin_checksum import seal  # noqa: E402

ALIGN = 256
RATIOS = (1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.87, 0.84, 0.80, 0.76)


def emit(stage: str, **fields) -> None:
    print("@json " + json.dumps({"stage": stage, **fields}, sort_keys=True), flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def align(v: int) -> int:
    return (v + ALIGN - 1) // ALIGN * ALIGN


def quantize_rows(w: torch.Tensor, method: str, group: int, fmt: str = "symmetric") -> tuple:
    """w [rows,K] -> codes [K,rows], scales/optional offsets [G,rows], errors and ratio indices."""
    rows, k = w.shape
    wg = w.float().view(rows, k // group, group)
    lo, hi = wg.amin(-1), wg.amax(-1)
    # one trial per candidate ratio: (squared error, scale, offset or None, codes); metadata is rounded to fp16 before
    # the codes are derived, so the CPU simulation and CUDA see these exact values
    if fmt == "symmetric":
        base = torch.maximum(hi.clamp_min(0) / 7.0, (-lo).clamp_min(0) / 8.0).clamp_min(1e-8)

        def trial_sym(ratio):
            scale = (base * ratio).half().float().clamp_min(2 ** -24)
            q = torch.round(wg / scale.unsqueeze(-1)).clamp(-8, 7)
            rec = q * scale.unsqueeze(-1)
            return ((rec - wg) ** 2).sum(-1), scale, None, q
        trial = trial_sym
    else:
        center, half_range = (hi + lo) * 0.5, (hi - lo) * 0.5

        def trial_asym(ratio):
            low = (center - half_range * ratio).half().float()
            high = center + half_range * ratio
            scale = ((high - low) / 15.0).half().float().clamp_min(2 ** -24)
            q = torch.round((wg - low.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, 15)
            rec = q * scale.unsqueeze(-1) + low.unsqueeze(-1)
            return ((rec - wg) ** 2).sum(-1), scale, low, q
        trial = trial_asym
    candidates = RATIOS if method == "mse" else RATIOS[:1]
    best_err, best_scale, best_offset, best_q = trial(candidates[0])
    best_idx = torch.zeros_like(lo, dtype=torch.uint8)
    for ri, ratio in enumerate(candidates[1:], start=1):
        err, scale, offset, q = trial(ratio)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)
        best_q = torch.where(better.unsqueeze(-1), q, best_q)
        if offset is not None and best_offset is not None:  # asymmetric
            best_offset = torch.where(better, offset, best_offset)
        best_idx = torch.where(better, torch.full_like(best_idx, ri), best_idx)
    stored = best_q + 8 if fmt == "symmetric" else best_q
    codes = stored.to(torch.int32).view(rows, k).t().contiguous()
    offsets = best_offset.half().t().contiguous() if best_offset is not None else None
    return codes, best_scale.half().t().contiguous(), offsets, best_err, best_idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/hf/Qwen3-0.6B/model.safetensors")
    ap.add_argument("--weight", default="lm_head.weight")
    ap.add_argument("--format", choices=("symmetric", "asymmetric"), default="symmetric")
    ap.add_argument("--method", choices=("range", "mse"), default="mse")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--chunk-rows", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    if args.group not in (64, 128):
        raise SystemExit("head experiment supports group 64 or 128")
    if args.base.resolve() == args.out.resolve():
        raise SystemExit("output must differ from base (the base is preserved)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.report or args.out.with_suffix(args.out.suffix + ".json")
    torch.manual_seed(args.seed)
    started = time.time()
    emit("start", base=str(args.base), out=str(args.out), checkpoint=str(args.checkpoint), format=args.format, method=args.method,
         group=args.group, chunk_rows=args.chunk_rows, seed=args.seed)

    fb = args.base.open("rb")
    mm = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:8] != b"CBIN0001":
        raise SystemExit("base is not CBIN0001")
    hlen = struct.unpack("<Q", mm[8:16])[0]
    header = json.loads(mm[16:16 + hlen])
    blob0 = align(16 + hlen)
    meta = header["linears"].get("lm_head")
    if not meta:
        raise SystemExit("base has no lm_head")
    n, k = int(meta["n"]), int(meta["k"])
    if k % args.group or n % 4:
        raise SystemExit(f"unsupported lm_head shape [{n},{k}] for group {args.group}")
    emit("base_validated", n=n, k=k, bits=meta["bits"], has_offsets=meta.get("has_offsets", False),
         base_bytes=args.base.stat().st_size, w4_no_offset_semantics="code_minus_8")

    qweight = torch.empty((k // 8, n), dtype=torch.int32)
    scales = torch.empty((k // args.group, n), dtype=torch.float16)
    offsets = torch.empty_like(scales) if args.format == "asymmetric" else None
    sse = 0.0
    ref_energy = 0.0
    max_abs = 0.0
    ratio_hist: Counter[int] = Counter()
    with safe_open(str(args.checkpoint), framework="pt", device="cpu") as sf:
        if args.weight not in sf.keys():
            raise SystemExit(f"{args.weight!r} not found in {args.checkpoint}")
        ws = sf.get_slice(args.weight)
        if tuple(ws.get_shape()) != (n, k):
            raise SystemExit(f"checkpoint {args.weight} shape {tuple(ws.get_shape())} != CBIN head {(n, k)}")
        for row0 in range(0, n, args.chunk_rows):
            row1 = min(n, row0 + args.chunk_rows)
            w = ws[row0:row1].float().contiguous()
            codes, sc, off, err, ridx = quantize_rows(w, args.method, args.group, args.format)
            qweight[:, row0:row1] = pack_w4(codes)
            scales[:, row0:row1] = sc
            if offsets is not None:
                offsets[:, row0:row1] = off
            sse += err.double().sum().item()
            ref_energy += w.double().square().sum().item()
            qf = codes.t().contiguous().view(row1 - row0, k // args.group, args.group).float()
            rec = (qf - 8.0 if args.format == "symmetric" else qf) * sc.t().float().unsqueeze(-1)
            if off is not None:
                rec = rec + off.t().float().unsqueeze(-1)
            max_abs = max(max_abs, float(rec.sub(w.view_as(rec)).abs().max()))
            ratio_hist.update(Counter(ridx.flatten().tolist()))
            emit("quantize_chunk", row0=row0, row1=row1, groups=(row1 - row0) * (k // args.group),
                 sse=err.double().sum().item())
            del w, codes, sc, off, err, ridx, qf, rec

    # Decode the packed bytes, not the pre-pack codes, for a deterministic format sanity check.
    probes = sorted(set([0, n // 3, n // 2, n - 1]))
    decoded = unpack_w4(qweight[:, probes])
    if int(decoded.min()) < 0 or int(decoded.max()) > 15 or decoded.shape != (k, len(probes)):
        raise SystemExit("packed W4 round-trip failed")
    payload_bytes = qweight.numel() * qweight.element_size()
    scale_bytes = scales.numel() * scales.element_size()
    offset_bytes = offsets.numel() * offsets.element_size() if offsets is not None else 0
    serialized_bytes = payload_bytes + scale_bytes + offset_bytes
    bpw = 8.0 * serialized_bytes / (n * k)
    emit("packed_validated", probe_rows=probes, payload_bytes=payload_bytes, scale_bytes=scale_bytes,
         offset_bytes=offset_bytes, serialized_bytes=serialized_bytes, effective_bpw=bpw)

    # Preserve original tensor order and stream unchanged blobs directly from the read-only mmap.
    entries: OrderedDict[str, tuple] = OrderedDict()
    shapes = {}
    replacement_names = {"lm_head.qweight", "lm_head.scales", "lm_head.offsets"}
    for name, tm in header["tensors"].items():
        if name == "lm_head.qweight":
            entries[name] = ("tensor", qweight)
            shapes[name] = ("i32", list(qweight.shape))
            entries["lm_head.scales"] = ("tensor", scales)
            shapes["lm_head.scales"] = ("f16", list(scales.shape))
            if offsets is not None:
                entries["lm_head.offsets"] = ("tensor", offsets)
                shapes["lm_head.offsets"] = ("f16", list(offsets.shape))
        elif name in replacement_names:
            continue
        else:
            entries[name] = ("base", blob0 + int(tm["offset"]), int(tm["nbytes"]))
            shapes[name] = (tm["dtype"], tm["shape"])
    if "lm_head.qweight" not in entries:
        raise SystemExit("base tensor table has no lm_head.qweight")

    table, offset = {}, 0
    for name, source in entries.items():
        nbytes = (source[1].numel() * source[1].element_size()) if source[0] == "tensor" else source[2]
        table[name] = {"offset": offset, "nbytes": nbytes, "dtype": shapes[name][0], "shape": shapes[name][1]}
        offset += align(nbytes)
    out_header = dict(header)
    out_header["tensors"] = table
    out_header["linears"] = dict(header["linears"])
    out_header["linears"]["lm_head"] = dict(meta, bits=4, group=args.group, has_offsets=offsets is not None)
    out_header["w4_head_experiment"] = {
        "base": args.base.name, "checkpoint": str(args.checkpoint), "weight": args.weight, "method": args.method,
        "format": args.format, "group": args.group, "seed": args.seed,
        "ratios": list(RATIOS if args.method == "mse" else RATIOS[:1]),
        "convention": "stored_code_minus_8" if args.format == "symmetric" else "scale_times_code_plus_offset",
        "effective_bpw": bpw,
    }
    raw_header = json.dumps(out_header, sort_keys=True, separators=(",", ":")).encode()
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp.open("wb") as fo:
        fo.write(b"CBIN0001")
        fo.write(struct.pack("<Q", len(raw_header)))
        fo.write(raw_header)
        fo.write(b"\0" * (-fo.tell() % ALIGN))
        out_blob0 = fo.tell()
        for name, source in entries.items():
            fo.seek(out_blob0 + table[name]["offset"])
            if source[0] == "tensor":
                arr = source[1].contiguous().numpy()
                fo.write(memoryview(arr).cast("B"))
            else:
                pos, remain = source[1], source[2]
                while remain:
                    take = min(remain, 8 << 20)
                    fo.write(mm[pos:pos + take])
                    pos += take
                    remain -= take
        fo.truncate(out_blob0 + offset)
        fo.flush()
        os.fsync(fo.fileno())
    seal(str(tmp))  # the base header's checksum describes the base blob
    os.replace(tmp, args.out)
    mm.close()
    fb.close()

    ratio_counts = {str(RATIOS[i]): ratio_hist[i] for i in sorted(ratio_hist)}
    report = {
        "schema": "carthage.symmetric_w4_head.v1",
        "command": " ".join(shlex.quote(x) for x in sys.argv),
        "seed": args.seed,
        "torch_version": torch.__version__,
        "base": str(args.base), "base_sha256": sha256_file(args.base),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": sha256_file(args.checkpoint),
        "output": str(args.out), "output_sha256": sha256_file(args.out), "output_bytes": args.out.stat().st_size,
        "format": args.format, "method": args.method, "group": args.group, "shape": [n, k],
        "payload_bytes": payload_bytes, "scale_bytes": scale_bytes, "offset_bytes": offset_bytes,
        "metadata_bytes": scale_bytes + offset_bytes, "serialized_head_bytes": serialized_bytes,
        "effective_bpw": bpw, "squared_weight_error": sse, "relative_squared_weight_error": sse / ref_energy,
        "max_absolute_weight_error": max_abs, "ratio_group_counts": ratio_counts,
        "elapsed_seconds": time.time() - started,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    emit("complete", report=str(report_path), output_sha256=report["output_sha256"], output_bytes=report["output_bytes"],
         effective_bpw=bpw, relative_squared_weight_error=report["relative_squared_weight_error"],
         max_absolute_weight_error=max_abs, elapsed_seconds=report["elapsed_seconds"])


if __name__ == "__main__":
    main()
