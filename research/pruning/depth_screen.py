#!/usr/bin/env python3
"""Falsify structured layer removal before changing the native runtime.

Layer candidates are ranked from exact promoted-engine residual dumps.  Quality
is screened by physically removing the same non-adjacent layers from the local
BF16 Qwen3 reference and scoring only the continuation half of deterministic
256-token items.  This is an architecture-level sensitivity test, not a claim
about quantized-engine perplexity or speed.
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
from transformers import AutoModelForCausalLM


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def layer_statistics(directory: Path, hidden: int, vocab: int, layers: int) -> tuple[list[dict], dict]:
    manifest_path = directory / "meta.json"
    manifest = json.loads(manifest_path.read_text())
    delta_sum = np.zeros(layers, np.float64)
    cosine_sum = np.zeros(layers, np.float64)
    rows_total = 0
    for entry in manifest["dumps"]:
        path = ROOT / entry["path"]
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise RuntimeError(f"{path}: size/hash mismatch")
        rows = int(manifest["rows"])
        raw = path.read_bytes()
        residual_bytes = len(raw) - 4 * vocab
        expected = rows * (layers + 1) * hidden * 2
        if residual_bytes != expected:
            raise RuntimeError(f"{path}: residual bytes {residual_bytes} != {expected}")
        body = np.frombuffer(raw[:residual_bytes], np.float16).reshape(
            rows // 16, layers + 1, 16, hidden).transpose(0, 2, 1, 3).reshape(rows, layers + 1, hidden).astype(np.float32)
        if not np.isfinite(body).all():
            raise RuntimeError(f"{path}: non-finite residual")
        before, after = body[:, :-1], body[:, 1:]
        bn = np.linalg.norm(before, axis=2)
        an = np.linalg.norm(after, axis=2)
        delta_sum += (np.linalg.norm(after - before, axis=2) / np.maximum(bn, 1e-12)).sum(0)
        cosine_sum += ((before * after).sum(2) / np.maximum(bn * an, 1e-12)).sum(0)
        rows_total += rows
    stats = [{"layer": i, "relative_delta_mean": float(delta_sum[i] / rows_total),
              "residual_cosine_mean": float(cosine_sum[i] / rows_total)} for i in range(layers)]
    return stats, {"path": str(directory.relative_to(ROOT)), "manifest_sha256": sha256(manifest_path),
                   "model": manifest["model"], "model_sha256": manifest["model_sha256"], "rows": rows_total}


def nonadjacent_order(stats: list[dict]) -> list[int]:
    """Greedy low-delta ordering, deferring adjacent removals until necessary."""
    ranked = [x["layer"] for x in sorted(stats, key=lambda x: (x["relative_delta_mean"], -x["residual_cosine_mean"]))]
    chosen, deferred = [], []
    for layer in ranked:
        if all(abs(layer - x) > 1 for x in chosen):
            chosen.append(layer)
        else:
            deferred.append(layer)
    return chosen + deferred


def load_items(path: Path, count: int) -> list[list[int]]:
    result = []
    for line in path.read_text().splitlines():
        left, sep, right = line.partition(" | ")
        if not sep:
            continue
        ids = [int(x) for x in (left + " " + right).split()]
        split = len(left.split())
        if len(ids) != 256 or split != 128:
            raise RuntimeError(f"{path}: expected 128 context + 128 continuation tokens")
        result.append(ids)
        if len(result) == count:
            break
    if len(result) != count:
        raise RuntimeError(f"{path}: requested {count} items, found {len(result)}")
    return result


@torch.inference_mode()
def score(model: torch.nn.Module, items: list[list[int]]) -> dict:
    logprob, tokens = 0.0, 0
    for ids in items:
        x = torch.tensor([ids], dtype=torch.long, device="cuda")
        logits = model(x, use_cache=False).logits[0]
        target = x[0, 128:]
        # Position 127 predicts token 128; position 254 predicts token 255.
        nll = torch.nn.functional.cross_entropy(logits[127:255].float(), target, reduction="sum")
        logprob -= float(nll)
        tokens += len(target)
    mean_nll = -logprob / tokens
    return {"items": len(items), "tokens": tokens, "logprob": logprob,
            "mean_nll": mean_nll, "perplexity": math.exp(mean_nll)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "models/hf/Qwen3-0.6B")
    ap.add_argument("--eval", action="append", required=True, metavar="NAME=ITEMS")
    ap.add_argument("--counts", default="0,2,4,6,8,10")
    ap.add_argument("--items", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    dumps = (ROOT / args.dumps).resolve() if not args.dumps.is_absolute() else args.dumps.resolve()
    checkpoint = (ROOT / args.checkpoint).resolve() if not args.checkpoint.is_absolute() else args.checkpoint.resolve()
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    counts = [int(x) for x in args.counts.split(",")]
    if not counts or counts[0] != 0 or counts != sorted(set(counts)) or counts[-1] >= 28 or args.items < 1:
        ap.error("counts must be sorted unique, start at 0 and remain below 28; items must be positive")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed); torch.use_deterministic_algorithms(True)

    eval_sets = {}
    for spec in args.eval:
        name, sep, raw = spec.partition("=")
        if not sep or not name or name in eval_sets:
            ap.error(f"bad/duplicate --eval {spec!r}")
        path = (ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        eval_sets[name] = {"path": path, "sha256": sha256(path), "items": load_items(path, args.items)}

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, dtype=torch.float16,
                                                 attn_implementation="eager").cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = len(model.model.layers)
    stats, dump_info = layer_statistics(dumps, int(model.config.hidden_size), int(model.config.vocab_size), layers)
    order = nonadjacent_order(stats)
    original = list(model.model.layers)
    results = []
    for count in counts:
        skipped = sorted(order[:count])
        kept = [layer for i, layer in enumerate(original) if i not in set(skipped)]
        model.model.layers = nn_layers = torch.nn.ModuleList(kept)
        row = {"removed": count, "kept": len(nn_layers), "skipped_layers": skipped, "evaluations": {}}
        for name, info in eval_sets.items():
            row["evaluations"][name] = score(model, info["items"])
        results.append(row)
        print("@json " + json.dumps({"stage": "candidate", **row}, sort_keys=True), flush=True)
    model.model.layers = torch.nn.ModuleList(original)

    baselines = results[0]["evaluations"]
    for row in results:
        for name, value in row["evaluations"].items():
            value["relative_perplexity_increase"] = value["perplexity"] / baselines[name]["perplexity"] - 1.0
    report = {
        "schema": "carthage.bf16_structured_depth_screen.v1",
        "classification": "BF16 architecture sensitivity; not quantized quality or measured native speed",
        "command": " ".join(__import__("shlex").quote(x) for x in sys.argv),
        "checkpoint": str(checkpoint.relative_to(ROOT)), "seed": args.seed,
        "dump_source": dump_info, "layer_statistics": stats, "selection_order": order,
        "evaluations": {name: {"path": str(info["path"].relative_to(ROOT)), "sha256": info["sha256"],
                               "items": args.items} for name, info in eval_sets.items()},
        "results": results, "elapsed_seconds": time.time() - t0,
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("@json " + json.dumps({"stage": "complete", "out": str(out),
                                  "elapsed_seconds": report["elapsed_seconds"]}, sort_keys=True))


if __name__ == "__main__":
    main()
