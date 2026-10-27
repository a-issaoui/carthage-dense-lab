#!/usr/bin/env python3
"""Falsification screen for using an intermediate residual stream as a self-speculative draft.

The screen intentionally uses the serialized production W4 head and the exported production CUDA RMSNorm/A8/GEMV
kernels.  It measures one-step early-head agreement with the final-head argmax; it does not claim autoregressive
multi-token acceptance.  Low one-step agreement is enough to reject a depth before implementing a draft runtime.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import carthage_qlinear  # noqa: E402
import calibrate_gptq_w4_vproj as cbin  # noqa: E402


def load_depth(directory: Path, manifest: dict, depth: int, hidden: int, vocab: int) -> torch.Tensor:
    result = []
    rows = int(manifest["rows"])
    for entry in manifest["dumps"]:
        raw = (ROOT / entry["path"]).read_bytes()
        body = np.frombuffer(raw[: len(raw) - 4 * vocab], np.float16)
        if body.size % (rows * hidden):
            raise RuntimeError(f"unexpected dump layout: {entry['path']}")
        blocks = body.size // (rows * hidden)
        if not 0 <= depth < blocks:
            raise RuntimeError(f"depth {depth} outside dump's {blocks} residual blocks")
        result.append(torch.from_numpy(body.reshape(rows // 16, blocks, 16, hidden)[:, depth]
                                       .reshape(rows, hidden).copy()))
    return torch.cat(result)


@torch.inference_mode()
def head_argmax(x: torch.Tensor, norm: torch.Tensor, qw: torch.Tensor, scales: torch.Tensor,
                offsets: torch.Tensor | None, bits: int, group: int, eps: float, chunk: int,
                keep_logits: set[int] | None = None) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    out, kept = [], {}
    for start in range(0, x.shape[0], chunk):
        stop = min(start + chunk, x.shape[0])
        y = carthage_qlinear.rms_norm(x[start:stop].cuda().half().contiguous(), norm, eps)
        logits = carthage_qlinear.qlinear(y, qw, scales, offsets, None, bits, group, False)
        out.append(logits.argmax(-1).cpu())
        if keep_logits:
            for index in keep_logits:
                if start <= index < stop:
                    kept[index] = logits[index - start].float().cpu()
    return torch.cat(out), kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--eval", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--depths", default="0,2,4,6,8,12,16,20,24,28")
    ap.add_argument("--chunk", type=int, default=16,
                    help="rows per head call; must stay within native verify's exact 1..16-row GEMV family")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.model = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    args.out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    depths = [int(x) for x in args.depths.split(",")]
    if not 1 <= args.chunk <= 16 or len(set(depths)) != len(depths):
        ap.error("chunk must be in 1..16 and depths unique")

    f, mm, header, blob = cbin.open_cbin(args.model)
    cfg = header["config"]
    hidden, vocab, layers = int(cfg["hidden"]), int(cfg["vocab"]), int(cfg["layers"])
    if min(depths) < 0 or max(depths) > layers or layers not in depths:
        ap.error(f"depths must lie in 0..{layers} and include the final depth {layers}")
    lm = header["linears"]["lm_head"]
    qw = cbin.tensor_from_cbin(mm, header, blob, "lm_head.qweight").cuda().contiguous()
    scales = cbin.tensor_from_cbin(mm, header, blob, "lm_head.scales").cuda().contiguous()
    offsets = (cbin.tensor_from_cbin(mm, header, blob, "lm_head.offsets").cuda().contiguous()
               if lm.get("has_offsets") else None)
    norm = cbin.tensor_from_cbin(mm, header, blob, "final_norm").cuda().contiguous()

    model_sha256 = cbin.sha256(args.model)  # each --eval dump set must come from this model
    domains = {}
    for spec in args.eval:
        name, sep, raw_dir = spec.partition("=")
        if not sep or not name:
            ap.error(f"bad --eval {spec!r}")
        directory = Path(raw_dir)
        directory = (ROOT / directory).resolve() if not directory.is_absolute() else directory.resolve()
        manifest = cbin.checked_manifest(directory, model_sha256)
        if Path(manifest["model"]).resolve() != args.model:
            raise RuntimeError(f"{directory}: dump model does not match --model")
        domains[name] = (directory, manifest)

    results, debug = {}, {}
    for name, (directory, manifest) in domains.items():
        rows = int(manifest["rows"]) * len(manifest["dumps"])
        last_indices = {int(manifest["rows"]) * (i + 1) - 1 for i in range(len(manifest["dumps"]))}
        xf = load_depth(directory, manifest, layers, hidden, vocab)
        target, final_logits = head_argmax(xf, norm, qw, scales, offsets, int(lm["bits"]), int(lm["group"]),
                                           float(cfg["eps"]), args.chunk, last_indices)
        native_matches = 0
        max_logit_abs = 0.0
        unequal_logits = 0
        for dump_index, entry in enumerate(manifest["dumps"]):
            raw = (ROOT / entry["path"]).read_bytes()
            native = torch.from_numpy(np.frombuffer(raw[-4 * vocab:], np.float32).copy())
            index = int(manifest["rows"]) * (dump_index + 1) - 1
            calc = final_logits[index]
            native_matches += int(int(native.argmax()) == int(calc.argmax()))
            unequal_logits += int((native != calc).sum())
            max_logit_abs = max(max_logit_abs, float((native - calc).abs().max()))
        debug[name] = {
            "rows": rows,
            "native_last_row_argmax_matches": native_matches,
            "native_last_rows": len(manifest["dumps"]),
            "native_last_row_unequal_logits": unequal_logits,
            "native_last_row_max_logit_abs": max_logit_abs,
        }
        domain_rows = []
        for depth in depths:
            if depth == layers:
                prediction = target
            else:
                x = load_depth(directory, manifest, depth, hidden, vocab)
                prediction, _ = head_argmax(x, norm, qw, scales, offsets, int(lm["bits"]), int(lm["group"]),
                                            float(cfg["eps"]), args.chunk)
            agree = int((prediction == target).sum())
            row = {"depth": depth, "rows": rows, "top1_agree": agree, "top1_agreement": agree / rows}
            domain_rows.append(row)
            print("@json " + json.dumps({"domain": name, **row}, sort_keys=True), flush=True)
        results[name] = domain_rows

    report = {
        "schema": "carthage.early_exit_screen.v1",
        "classification": "measured one-step agreement; not autoregressive acceptance",
        "model": str(args.model),
        "model_sha256": cbin.sha256(args.model),
        "activation_and_head_path": "production CUDA rms_norm + quantize_per_token + serialized qlinear",
        "depth_semantics": "depth d is the residual stream after d transformer layers; depth 28 is final",
        "depths": depths,
        "chunk": args.chunk,
        "evaluations": {name: {"path": str(directory), "manifest_sha256": cbin.sha256(directory / "meta.json")}
                        for name, (directory, _) in domains.items()},
        "debug": debug,
        "results": results,
        "gpu": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "python": platform.python_version(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("@json " + json.dumps({"stage": "complete", "out": str(args.out), "debug": debug}, sort_keys=True))
    mm.close()
    f.close()


if __name__ == "__main__":
    main()
