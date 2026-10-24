#!/usr/bin/env python3
"""Production-engine, token-conditioned future-state feasibility screen.

This is intentionally an offline falsification test, not a speculative runtime.
It learns h[t], embedding(token[t+1]) -> h[t+1] from exact native residual
dumps, optimising the argmax chosen by the serialized production W4 head.  A
weak result rejects this draft family before any CUDA runtime is written.

The held-out screen is teacher-forced: token[t+1] is the actual next input in
the captured sequence.  That token would be known after an exact target step,
but corpus and greedy-rollout distributions differ.  Consequently this is an
optimistic one-step screen and must never be reported as autoregressive
acceptance or measured decode speed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import carthage_qlinear  # noqa: E402
import calibrate_gptq_w4_vproj as cbin  # noqa: E402
from runtime.qlinear import unpack_w4  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def checked_manifest(directory: Path, model: Path) -> dict:
    manifest_path = directory / "meta.json"
    manifest = json.loads(manifest_path.read_text())
    if Path(manifest["model"]).resolve() != model.resolve():
        raise RuntimeError(f"{directory}: manifest model differs from --model")
    if manifest.get("model_sha256") != sha256(model):
        raise RuntimeError(f"{directory}: model hash mismatch")
    if len(manifest.get("dumps", [])) != len(manifest.get("commands", [])):
        raise RuntimeError(f"{directory}: commands/dumps length mismatch")
    for entry in manifest["dumps"]:
        path = ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise RuntimeError(f"{path}: size/hash mismatch")
    return manifest


def load_final(directory: Path, manifest: dict, hidden: int, vocab: int, layers: int
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return final residuals [sequences, rows, H] and captured input IDs."""
    states, tokens = [], []
    rows = int(manifest["rows"])
    for entry, command in zip(manifest["dumps"], manifest["commands"]):
        ids = torch.tensor([int(x) for x in command[-1].split(",")], dtype=torch.long)
        if len(ids) != rows:
            raise RuntimeError(f"{entry['path']}: {len(ids)} token IDs != {rows} rows")
        raw = (ROOT / entry["path"]).read_bytes()
        residual_bytes = len(raw) - 4 * vocab
        expected = rows * (layers + 1) * hidden * 2
        if residual_bytes != expected:
            raise RuntimeError(f"{entry['path']}: residual bytes {residual_bytes} != {expected}")
        body = np.frombuffer(raw[:residual_bytes], np.float16)
        # Native processes at most 16 rows per forward_part; every part writes
        # depth 0 followed by each layer's output.
        x = body.reshape(rows // 16, layers + 1, 16, hidden)[:, layers].reshape(rows, hidden).copy()
        if not np.isfinite(x).all():
            raise RuntimeError(f"{entry['path']}: non-finite final residual")
        states.append(torch.from_numpy(x))
        tokens.append(ids)
    return torch.stack(states), torch.stack(tokens)


def unpack_w8_columns(packed: torch.Tensor, scales: torch.Tensor, ids: torch.Tensor, group: int) -> torch.Tensor:
    """Dequantize selected embedding rows from Carthage's packed W8 [K/4,N]."""
    ids = ids.long().cpu()
    words = packed[:, ids].contiguous()
    k4, count = words.shape
    q = words.view(torch.int8).reshape(k4, count, 4).permute(0, 2, 1).reshape(k4 * 4, count).float()
    s = scales[:, ids].float().repeat_interleave(group, dim=0)
    result = (q * s).t().contiguous()
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite dequantized embeddings")
    return result


def dequant_w4_head(qweight: torch.Tensor, scales: torch.Tensor, offsets: torch.Tensor,
                    group: int, chunk: int = 4096) -> torch.Tensor:
    """Dequantize the serialized head to FP32 [V,K] in bounded chunks."""
    _, vocab = qweight.shape
    pieces = []
    for n0 in range(0, vocab, chunk):
        n1 = min(n0 + chunk, vocab)
        q = unpack_w4(qweight[:, n0:n1]).float()
        s = scales[:, n0:n1].float().repeat_interleave(group, dim=0)
        o = offsets[:, n0:n1].float().repeat_interleave(group, dim=0)
        pieces.append((q * s + o).t().contiguous())
    result = torch.cat(pieces)
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite dequantized head")
    return result


@torch.inference_mode()
def exact_head_argmax(x: torch.Tensor, norm: torch.Tensor, qw: torch.Tensor, scales: torch.Tensor,
                      offsets: torch.Tensor, group: int, eps: float, chunk: int = 16) -> torch.Tensor:
    out = []
    for start in range(0, len(x), chunk):
        y = carthage_qlinear.rms_norm(x[start:start + chunk].cuda().half().contiguous(), norm, eps)
        logits = carthage_qlinear.qlinear(y, qw, scales, offsets, None, 4, group, False)
        out.append(logits.argmax(-1).cpu())
    return torch.cat(out)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight


class TokenTransition(nn.Module):
    def __init__(self, hidden: int, rank: int):
        super().__init__()
        self.xnorm = nn.LayerNorm(hidden)
        self.enorm = nn.LayerNorm(hidden)
        self.up = nn.Linear(2 * hidden, rank, bias=False)
        self.down = nn.Linear(rank, hidden, bias=False)
        nn.init.normal_(self.up.weight, std=0.02)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        z = torch.cat((self.xnorm(x), self.enorm(embedding)), -1)
        return x + self.down(torch.nn.functional.silu(self.up(z)))


def pairs(states: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hidden = states.shape[-1]
    return (states[:, :-1].reshape(-1, hidden).float(),
            tokens[:, 1:].reshape(-1), states[:, 1:].reshape(-1, hidden).float())


def metrics(pred: torch.Tensor, target: torch.Tensor, prediction: torch.Tensor, labels: torch.Tensor) -> dict:
    diff = pred.float() - target.float()
    return {
        "examples": len(target),
        "top1_agree": int((prediction == labels).sum()),
        "top1_agreement": float((prediction == labels).float().mean()),
        "hidden_mse": float(diff.square().mean()),
        "hidden_relative_l2_mean": float(torch.linalg.vector_norm(diff, dim=1).div(
            torch.linalg.vector_norm(target.float(), dim=1).clamp_min(1e-12)).mean()),
        "hidden_cosine_mean": float(torch.nn.functional.cosine_similarity(pred.float(), target.float()).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("calibration", type=Path)
    ap.add_argument("--cal-extra", action="append", default=[], type=Path,
                    help="additional calibration dump directory; repeat for mixed-domain fitting")
    ap.add_argument("--eval", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mse-weight", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    model_path = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    cal_dir = (ROOT / args.calibration).resolve() if not args.calibration.is_absolute() else args.calibration.resolve()
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    if args.rank < 1 or args.epochs < 1 or args.batch < 1 or not 0 <= args.mse_weight:
        ap.error("rank/epochs/batch must be positive and mse-weight nonnegative")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.use_deterministic_algorithms(True)

    f, mm, header, blob = cbin.open_cbin(model_path)
    cfg, linears = header["config"], header["linears"]
    hidden, vocab, layers = int(cfg["hidden"]), int(cfg["vocab"]), int(cfg["layers"])
    lm, emb = linears["lm_head"], linears["embed"]
    if int(lm["bits"]) != 4 or not lm.get("has_offsets") or int(emb["bits"]) != 8:
        raise RuntimeError("screen requires asymmetric W4 head and symmetric W8 embedding")
    # clone() deliberately severs mmap ownership; otherwise closing the model
    # after the run can fail even though every CUDA operation has completed.
    qw = cbin.tensor_from_cbin(mm, header, blob, "lm_head.qweight").clone().contiguous()
    scales = cbin.tensor_from_cbin(mm, header, blob, "lm_head.scales").clone().contiguous()
    offsets = cbin.tensor_from_cbin(mm, header, blob, "lm_head.offsets").clone().contiguous()
    eqw = cbin.tensor_from_cbin(mm, header, blob, "embed.qweight").clone().contiguous()
    esc = cbin.tensor_from_cbin(mm, header, blob, "embed.scales").clone().contiguous()
    norm_cpu = cbin.tensor_from_cbin(mm, header, blob, "final_norm").float().clone().contiguous()
    norm_cuda = norm_cpu.half().cuda().contiguous()

    cal_dirs = [cal_dir] + [(ROOT / p).resolve() if not p.is_absolute() else p.resolve()
                            for p in args.cal_extra]
    cal_manifests = [checked_manifest(p, model_path) for p in cal_dirs]
    loaded_cal = [load_final(p, m, hidden, vocab, layers) for p, m in zip(cal_dirs, cal_manifests)]
    cal_states = torch.cat([x[0] for x in loaded_cal])
    cal_tokens = torch.cat([x[1] for x in loaded_cal])
    eval_sets = {}
    for spec in args.eval:
        name, sep, raw = spec.partition("=")
        if not sep or not name or name in eval_sets:
            ap.error(f"bad/duplicate --eval {spec!r}")
        directory = (ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        manifest = checked_manifest(directory, model_path)
        eval_sets[name] = (directory, manifest, *load_final(directory, manifest, hidden, vocab, layers))

    x_train, tok_train, y_train = pairs(cal_states, cal_tokens)
    unique_tokens, inverse = torch.unique(tok_train, sorted=True, return_inverse=True)
    embed_unique = unpack_w8_columns(eqw, esc, unique_tokens, int(emb["group"]))
    e_train = embed_unique[inverse]

    # Exact serialized W4 labels.  The future residual's argmax is the token a
    # verifier must reproduce; corpus IDs are transition inputs, not labels.
    labels_train = exact_head_argmax(y_train, norm_cuda, qw.cuda(), scales.cuda(), offsets.cuda(),
                                     int(lm["group"]), float(cfg["eps"]))
    head = dequant_w4_head(qw, scales, offsets, int(lm["group"])).cuda()
    norm = norm_cpu.cuda()
    # Quantify the differentiable dequantized surrogate before training.
    with torch.inference_mode():
        sample = y_train[:128].cuda()
        approximate = (rms_norm(sample, norm, float(cfg["eps"])) @ head.t()).argmax(-1).cpu()
        surrogate_agreement = float((approximate == labels_train[:128]).float().mean())

    transition = TokenTransition(hidden, args.rank).cuda()
    optimizer = torch.optim.AdamW(transition.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    history, t0 = [], time.time()
    target_energy = float(y_train.square().mean())
    for epoch in range(args.epochs):
        order = torch.randperm(len(x_train), generator=generator)
        loss_sum = ce_sum = mse_sum = 0.0
        transition.train()
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            x = x_train[idx].cuda(); e = e_train[idx].cuda(); target = y_train[idx].cuda()
            label = labels_train[idx].cuda()
            optimizer.zero_grad(set_to_none=True)
            pred = transition(x, e)
            logits = rms_norm(pred, norm, float(cfg["eps"])) @ head.t()
            ce = torch.nn.functional.cross_entropy(logits, label)
            mse = torch.nn.functional.mse_loss(pred, target) / max(target_energy, 1e-12)
            loss = ce + args.mse_weight * mse
            loss.backward()
            optimizer.step()
            n = len(idx); loss_sum += float(loss.detach()) * n
            ce_sum += float(ce.detach()) * n; mse_sum += float(mse.detach()) * n
        row = {"epoch": epoch + 1, "loss": loss_sum / len(x_train),
               "cross_entropy": ce_sum / len(x_train), "relative_mse": mse_sum / len(x_train)}
        history.append(row)
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            print("@json " + json.dumps({"stage": "train", **row}, sort_keys=True), flush=True)

    results = {}
    transition.eval()
    with torch.inference_mode():
        for name, (_, manifest, states, tokens) in eval_sets.items():
            x, token, target = pairs(states, tokens)
            unique, inv = torch.unique(token, sorted=True, return_inverse=True)
            embedding = unpack_w8_columns(eqw, esc, unique, int(emb["group"]))[inv]
            pred_parts = []
            for start in range(0, len(x), 256):
                pred_parts.append(transition(x[start:start + 256].cuda(),
                                             embedding[start:start + 256].cuda()).half().cpu())
            pred = torch.cat(pred_parts)
            target_labels = exact_head_argmax(target, norm_cuda, qw.cuda(), scales.cuda(), offsets.cuda(),
                                               int(lm["group"]), float(cfg["eps"]))
            prediction = exact_head_argmax(pred, norm_cuda, qw.cuda(), scales.cuda(), offsets.cuda(),
                                            int(lm["group"]), float(cfg["eps"]))
            baseline = exact_head_argmax(x, norm_cuda, qw.cuda(), scales.cuda(), offsets.cuda(),
                                         int(lm["group"]), float(cfg["eps"]))
            row = metrics(pred, target, prediction, target_labels)
            row["copy_current_hidden_top1_agreement"] = float((baseline == target_labels).float().mean())
            row["manifest_sha256"] = sha256(Path(eval_sets[name][0]) / "meta.json")
            results[name] = row
            print("@json " + json.dumps({"stage": "evaluation", "domain": name, **row}, sort_keys=True), flush=True)

    parameter_count = sum(p.numel() for p in transition.parameters())
    report = {
        "schema": "carthage.production_token_transition.v1",
        "classification": "optimistic teacher-forced one-step feasibility; not autoregressive acceptance or speed",
        "command": " ".join(__import__("shlex").quote(x) for x in sys.argv),
        "model": str(model_path.relative_to(ROOT)), "model_sha256": sha256(model_path),
        "calibrations": [{"path": str(p.relative_to(ROOT)), "manifest_sha256": sha256(p / "meta.json")}
                         for p in cal_dirs],
        "calibration_examples": len(x_train), "rank": args.rank, "parameters": parameter_count,
        "fp16_parameter_bytes": 2 * parameter_count, "seed": args.seed, "epochs": args.epochs,
        "batch": args.batch, "lr": args.lr, "mse_weight": args.mse_weight,
        "surrogate_head_argmax_agreement_on_128_train_rows": surrogate_agreement,
        "results": results, "history": history, "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "limitations": [
            "teacher-forced next-input tokens, not target-engine greedy rollouts",
            "one-step only; no prefix acceptance measurement",
            "proposal CUDA latency not implemented or measured",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": transition.state_dict(), "rank": args.rank, "schema": report["schema"]},
               out.with_suffix(".pt"))
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("@json " + json.dumps({"stage": "complete", "out": str(out), "results": results,
                                  "elapsed_seconds": report["elapsed_seconds"]}, sort_keys=True))
    mm.close(); f.close()


if __name__ == "__main__":
    main()
