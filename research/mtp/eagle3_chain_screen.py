#!/usr/bin/env python3
"""Offline causal-chain proposer screen on exact target-greedy rollouts.

This is deliberately described as EAGLE-3-*style*, not a reproduction of the
published training recipe.  It materially differs from the rejected low-rank
transition by fusing early/middle/final target features, using a causal decoder
layer, predicting tokens directly through a compact target-head subset, and
feeding predictions back during rollout training/evaluation.

No speed claim from this file is measured.  It only decides whether acceptance
is high enough to justify a CUDA implementation and NCU profiling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import shlex
import sys
import time
from collections import Counter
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
from tools.speculation_gate import parse_rowcost  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def checked_manifest(directory: Path, model: Path) -> dict:
    path = directory / "meta.json"
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "carthage.target_greedy_feature_dump.v2":
        raise RuntimeError(f"{path}: wrong schema")
    if Path(manifest["model"]).resolve() != model or manifest.get("model_sha256") != sha256(model):
        raise RuntimeError(f"{path}: model identity mismatch")
    if len(manifest.get("dumps", [])) != len(manifest.get("commands", [])):
        raise RuntimeError(f"{path}: command/dump count mismatch")
    if not manifest.get("determinism_checked"):
        raise RuntimeError(f"{path}: target rollout lacks fresh-process determinism check")
    source_manifest = manifest.get("items_manifest")
    source_manifest_hash = manifest.get("items_manifest_sha256")
    if not source_manifest or not source_manifest_hash:
        raise RuntimeError(f"{path}: document provenance manifest is required")
    source_path = Path(source_manifest)
    if not source_path.is_file() or sha256(source_path) != source_manifest_hash:
        raise RuntimeError(f"{path}: document provenance hash mismatch")
    source_record = json.loads(source_path.read_text())
    if not isinstance(source_record.get("text_sha256"), str):
        raise RuntimeError(f"{source_path}: source text hash is required")
    manifest["_source_text_sha256"] = source_record["text_sha256"]
    for entry in manifest["dumps"]:
        artifact = ROOT / entry["path"]
        if artifact.stat().st_size != int(entry["bytes"]) or sha256(artifact) != entry["sha256"]:
            raise RuntimeError(f"{artifact}: size/hash mismatch")
        token_path = ROOT / entry["tokens_path"]
        if sha256(token_path) != entry["tokens_sha256"]:
            raise RuntimeError(f"{token_path}: token hash mismatch")
    return manifest


def assert_document_disjoint(calibration: list[tuple[Path, dict]], evaluations: dict[str, tuple[Path, dict]]) -> None:
    by_source: dict[str, set[int]] = {}
    for _, manifest in calibration:
        source = manifest.get("_source_text_sha256")
        docs = manifest.get("document_ids")
        if not source or docs is None:
            raise RuntimeError("calibration capture lacks document provenance")
        by_source.setdefault(source, set()).update(map(int, docs))
    for name, (_, manifest) in evaluations.items():
        source = manifest.get("_source_text_sha256")
        docs = manifest.get("document_ids")
        if not source or docs is None:
            raise RuntimeError(f"{name}: evaluation capture lacks document provenance")
        overlap = by_source.get(source, set()).intersection(map(int, docs))
        if overlap:
            raise RuntimeError(f"{name}: calibration/evaluation document overlap {sorted(overlap)}")


def captured_tokens(entry: dict, rows: int) -> torch.Tensor:
    try:
        tokens = torch.tensor([int(value) for value in (ROOT / entry["tokens_path"]).read_text().split()],
                              dtype=torch.long)
    except (ValueError, KeyError) as exc:
        raise RuntimeError("malformed captured token list") from exc
    if len(tokens) != rows + 1:
        raise RuntimeError(f"captured list has {len(tokens)} tokens, expected {rows + 1}")
    return tokens


def load_rollouts(directory: Path, manifest: dict, depths: list[int], hidden: int, layers: int,
                  vocab: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows = int(manifest["rows"])
    if rows % 16:
        raise RuntimeError(f"{directory}: rows must be divisible by native dump chunk 16")
    if min(depths) < 0 or max(depths) > layers:
        raise RuntimeError(f"requested depth outside [0,{layers}]")
    features, tokens = [], []
    expected_residual_bytes = rows * (layers + 1) * hidden * 2
    for entry in manifest["dumps"]:
        path = ROOT / entry["path"]
        raw = path.read_bytes()
        if len(raw) != expected_residual_bytes:
            raise RuntimeError(f"{path}: unexpected dump layout")
        body = np.frombuffer(raw, np.float16, count=rows * (layers + 1) * hidden)
        # greedydump performs one S=1 call per row, so each call writes all
        # depths contiguously before the next row begins.
        blocks = body.reshape(rows, layers + 1, hidden)
        selected = np.stack([blocks[:, depth] for depth in depths], axis=1).copy()
        if not np.isfinite(selected).all():
            raise RuntimeError(f"{path}: non-finite selected feature")
        features.append(torch.from_numpy(selected))
        tokens.append(captured_tokens(entry, rows))
    return torch.stack(features), torch.stack(tokens)


def build_samples(features: torch.Tensor, tokens: torch.Tensor, start_row: int, drafts: int
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (context features, draft inputs, next-token labels, future final residuals)."""
    sequences, rows, _, _ = features.shape
    if start_row < 0 or drafts < 1 or rows <= start_row + drafts:
        raise ValueError("rollout is too short for requested prompt/draft lengths")
    if tokens.shape[1] != rows + 1:
        raise ValueError("decode feature rows require one extra target token")
    contexts, inputs, labels, hidden_targets = [], [], [], []
    final_depth = features.shape[2] - 1
    for sequence in range(sequences):
        for index in range(start_row, rows - drafts):
            contexts.append(features[sequence, index])
            inputs.append(tokens[sequence, index + 1:index + drafts + 1])
            labels.append(tokens[sequence, index + 2:index + drafts + 2])
            hidden_targets.append(features[sequence, index + 1:index + drafts + 1, final_depth])
    return (torch.stack(contexts), torch.stack(inputs), torch.stack(labels), torch.stack(hidden_targets))


def candidate_vocabulary(inputs: torch.Tensor, labels: torch.Tensor, size: int, vocab: int) -> torch.Tensor:
    counts = Counter(map(int, torch.cat((inputs.flatten(), labels.flatten())).tolist()))
    required = sorted(counts, key=lambda token: (-counts[token], token))
    if len(required) > size:
        raise ValueError(f"candidate size {size} cannot contain {len(required)} calibration tokens")
    selected = required[:]
    present = set(selected)
    for token in range(vocab):
        if token not in present:
            selected.append(token)
            if len(selected) == size:
                break
    return torch.tensor(selected, dtype=torch.long)


def id_map(ids: torch.Tensor, vocab: int) -> torch.Tensor:
    result = torch.full((vocab,), -1, dtype=torch.long)
    result[ids] = torch.arange(len(ids))
    return result


def unpack_w8_rows(packed: torch.Tensor, scales: torch.Tensor, ids: torch.Tensor, group: int) -> torch.Tensor:
    words = packed[:, ids.cpu()].contiguous()
    k4, count = words.shape
    q = words.view(torch.int8).reshape(k4, count, 4).permute(0, 2, 1).reshape(k4 * 4, count).float()
    scale = scales[:, ids.cpu()].float().repeat_interleave(group, dim=0)
    result = (q * scale).t().contiguous()
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite W8 embedding rows")
    return result


def unpack_w4_rows(qweight: torch.Tensor, scales: torch.Tensor, offsets: torch.Tensor,
                   ids: torch.Tensor, group: int) -> torch.Tensor:
    q = unpack_w4(qweight[:, ids.cpu()].contiguous()).float()
    scale = scales[:, ids.cpu()].float().repeat_interleave(group, dim=0)
    offset = offsets[:, ids.cpu()].float().repeat_interleave(group, dim=0)
    result = (q * scale + offset).t().contiguous()
    if not torch.isfinite(result).all():
        raise RuntimeError("non-finite W4 head rows")
    return result


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps).to(x.dtype) * weight


class CausalFeatureProposer(nn.Module):
    def __init__(self, depths: int, hidden: int, width: int, heads: int, drafts: int,
                 embeddings: torch.Tensor, head: torch.Tensor, final_norm: torch.Tensor, eps: float):
        super().__init__()
        if width % heads:
            raise ValueError("draft width must be divisible by attention heads")
        self.feature_norm = nn.LayerNorm(hidden)
        self.fuse = nn.Linear(depths * hidden, width, bias=False)
        self.token_project = nn.Linear(hidden, width, bias=False)
        layer = nn.TransformerEncoderLayer(width, heads, 3 * width, dropout=0.0,
                                           activation=torch.nn.functional.silu,
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.to_target_hidden = nn.Linear(width, hidden, bias=False)
        self.position = nn.Parameter(torch.zeros(drafts + 1, width))
        nn.init.normal_(self.position, std=0.01)
        self.register_buffer("embeddings", embeddings, persistent=False)
        self.register_buffer("head", head, persistent=False)
        self.register_buffer("final_norm", final_norm, persistent=False)
        self.eps = eps

    def forward(self, features: torch.Tensor, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length = input_ids.shape
        context = self.fuse(self.feature_norm(features).flatten(1)).unsqueeze(1)
        tokens = self.token_project(self.embeddings[input_ids])
        sequence = torch.cat((context, tokens), dim=1)
        sequence = sequence + self.position[:length + 1]
        mask = torch.triu(torch.ones(length + 1, length + 1, device=sequence.device, dtype=torch.bool), 1)
        encoded = self.decoder(sequence, mask=mask)
        hidden = self.to_target_hidden(encoded[:, 1:])
        logits = rms_norm(hidden, self.final_norm, self.eps) @ self.head.t()
        return logits, hidden


@torch.inference_mode()
def exact_argmax(hidden: torch.Tensor, norm: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor,
                 offsets: torch.Tensor, group: int, eps: float, chunk: int = 32) -> torch.Tensor:
    predictions = []
    for start in range(0, len(hidden), chunk):
        x = hidden[start:start + chunk].cuda().half().contiguous()
        x = carthage_qlinear.rms_norm(x, norm, eps)
        logits = carthage_qlinear.qlinear(x, qweight, scales, offsets, None, 4, group, False)
        predictions.append(logits.argmax(-1).cpu())
    return torch.cat(predictions)


def debug_alignment(samples: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], norm: torch.Tensor,
                    qweight: torch.Tensor, scales: torch.Tensor, offsets: torch.Tensor, group: int,
                    eps: float, limit: int) -> dict:
    context, inputs, labels, targets = samples
    count = min(limit, len(context))
    indices = torch.linspace(0, len(context) - 1, count).round().long()
    # Current final residual predicts the exact token used to seed the draft;
    # every future final residual predicts its corresponding next-token label.
    current = exact_argmax(context[indices, -1], norm, qweight, scales, offsets, group, eps)
    current_mismatch = int((current != inputs[indices, 0]).sum())
    future_hidden = targets[indices].reshape(-1, targets.shape[-1])
    future = exact_argmax(future_hidden, norm, qweight, scales, offsets, group, eps).reshape(count, -1)
    future_mismatch = int((future != labels[indices]).sum())
    if current_mismatch or future_mismatch:
        raise RuntimeError(f"dump/token alignment failed: current={current_mismatch}, future={future_mismatch}")
    return {"rows": count, "current_argmax_mismatches": 0, "future_argmax_mismatches": 0}


@torch.inference_mode()
def evaluate(model: CausalFeatureProposer, samples, input_map: torch.Tensor, candidate: torch.Tensor,
             candidate_map: torch.Tensor, batch_size: int) -> dict:
    contexts, inputs, labels, _ = samples
    coverage = candidate_map[labels]
    per_position_coverage = [(coverage[:, index] >= 0).float().mean().item() for index in range(labels.shape[1])]
    histogram = [0] * (labels.shape[1] + 1)
    position_correct = torch.zeros(labels.shape[1], dtype=torch.long)
    for start in range(0, len(contexts), batch_size):
        context = contexts[start:start + batch_size].cuda().float()
        target = labels[start:start + batch_size]
        prefix_prod = inputs[start:start + batch_size, :1].clone()
        active = torch.ones(len(prefix_prod), dtype=torch.bool)
        accepted = torch.zeros(len(prefix_prod), dtype=torch.long)
        for step in range(labels.shape[1]):
            local = input_map[prefix_prod]
            if (local < 0).any():
                raise RuntimeError("evaluation input token missing from embedding table")
            logits, _ = model(context, local.cuda())
            prediction = candidate[logits[:, -1].argmax(-1).cpu()]
            match = prediction == target[:, step]
            position_correct[step] += int(match.sum())
            active &= match
            accepted += active.long()
            prefix_prod = torch.cat((prefix_prod, prediction[:, None]), dim=1)
        for value in accepted.tolist():
            histogram[value] += 1
    total = len(contexts)
    accepted_mean = sum(index * count for index, count in enumerate(histogram)) / total
    return {
        "examples": total,
        "candidate_coverage_by_position": per_position_coverage,
        "candidate_coverage_all": float((coverage >= 0).float().mean()),
        "independent_accuracy_by_position": (position_correct.float() / total).tolist(),
        "accepted_draft_prefix_histogram": histogram,
        "accepted_drafts_mean": accepted_mean,
        "emitted_tokens_per_pass": 1.0 + accepted_mean,
        "all_drafts_accepted": histogram[-1] / total,
    }


def speed_estimate(result: dict, verify_ms: float, draft_ms: float, drafts: int) -> dict:
    emitted = float(result["emitted_tokens_per_pass"])
    return {
        "classification": "estimated lower-bound draft latency plus measured verifier latency",
        "verify_ms_measured": verify_ms,
        "draft_ms_estimated_per_autoregressive_step": draft_ms,
        "total_ms_estimated": verify_ms + drafts * draft_ms,
        "tok_s_estimated": 1000.0 * emitted / (verify_ms + drafts * draft_ms),
        "tok_s_zero_draft_cost_ceiling": 1000.0 * emitted / verify_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--cal-extra", action="append", type=Path, default=[])
    parser.add_argument("--eval", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--depths", default="7,14,28")
    parser.add_argument("--drafts", type=int, default=3)
    parser.add_argument("--candidate-vocab", type=int, default=32768)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--mse-weight", type=float, default=0.05)
    parser.add_argument("--rollout-weight", type=float, default=0.5)
    parser.add_argument("--debug-rows", type=int, default=128)
    parser.add_argument("--rowcost", type=Path, required=True)
    parser.add_argument("--bandwidth-gb-s", type=float, default=182.5)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model_path = (ROOT / args.model).resolve() if not args.model.is_absolute() else args.model.resolve()
    out = (ROOT / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    rowcost_path = (ROOT / args.rowcost).resolve() if not args.rowcost.is_absolute() else args.rowcost.resolve()
    depths = [int(value) for value in args.depths.split(",")]
    if len(depths) < 2 or len(set(depths)) != len(depths) or min(args.drafts, args.epochs, args.batch) < 1:
        parser.error("depths must be distinct; drafts/epochs/batch must be positive")
    if args.candidate_vocab < 1 or args.width < 1 or args.heads < 1 or args.bandwidth_gb_s <= 0:
        parser.error("invalid candidate/model/hardware argument")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed); torch.use_deterministic_algorithms(True)

    f, mm, header, blob = cbin.open_cbin(model_path)
    config, linears = header["config"], header["linears"]
    hidden, layers, vocab = (int(config[key]) for key in ("hidden", "layers", "vocab"))
    if depths[-1] != layers:
        parser.error(f"--depths must include final depth {layers} as its last value")
    lm, embedding = linears["lm_head"], linears["embed"]
    if int(lm["bits"]) != 4 or not lm.get("has_offsets") or int(embedding["bits"]) != 8:
        raise RuntimeError("screen requires asymmetric W4 head and symmetric W8 embedding")
    qw = cbin.tensor_from_cbin(mm, header, blob, "lm_head.qweight").clone().contiguous()
    scales = cbin.tensor_from_cbin(mm, header, blob, "lm_head.scales").clone().contiguous()
    offsets = cbin.tensor_from_cbin(mm, header, blob, "lm_head.offsets").clone().contiguous()
    eqw = cbin.tensor_from_cbin(mm, header, blob, "embed.qweight").clone().contiguous()
    escales = cbin.tensor_from_cbin(mm, header, blob, "embed.scales").clone().contiguous()
    norm = cbin.tensor_from_cbin(mm, header, blob, "final_norm").float().clone().contiguous()

    cal_dirs = [(ROOT / args.calibration).resolve() if not args.calibration.is_absolute()
                else args.calibration.resolve()]
    cal_dirs += [(ROOT / path).resolve() if not path.is_absolute() else path.resolve() for path in args.cal_extra]
    calibrations = [(path, checked_manifest(path, model_path)) for path in cal_dirs]
    evaluations: dict[str, tuple[Path, dict]] = {}
    for spec in args.eval:
        name, separator, raw = spec.partition("=")
        if not separator or not name or name in evaluations:
            parser.error(f"bad or duplicate evaluation {spec!r}")
        path = (ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
        evaluations[name] = (path, checked_manifest(path, model_path))
    assert_document_disjoint(calibrations, evaluations)

    cal_loaded = [load_rollouts(path, manifest, depths, hidden, layers, vocab)
                  for path, manifest in calibrations]
    cal_features = torch.cat([loaded[0] for loaded in cal_loaded])
    cal_tokens = torch.cat([loaded[1] for loaded in cal_loaded])
    train = build_samples(cal_features, cal_tokens, 0, args.drafts)
    eval_samples = {}
    for name, (path, manifest) in evaluations.items():
        features, tokens = load_rollouts(path, manifest, depths, hidden, layers, vocab)
        eval_samples[name] = build_samples(features, tokens, 0, args.drafts)

    candidate = candidate_vocabulary(train[1], train[2], args.candidate_vocab, vocab)
    candidate_map = id_map(candidate, vocab)
    all_input_tokens = torch.unique(torch.cat([candidate, train[1].flatten()] +
                                               [samples[1].flatten() for samples in eval_samples.values()]), sorted=True)
    input_map = id_map(all_input_tokens, vocab)
    embeddings = unpack_w8_rows(eqw, escales, all_input_tokens, int(embedding["group"]))
    compact_head = unpack_w4_rows(qw, scales, offsets, candidate, int(lm["group"]))
    debug = {"calibration": debug_alignment(train, norm.half().cuda(), qw.cuda(), scales.cuda(), offsets.cuda(),
                                              int(lm["group"]), float(config["eps"]), args.debug_rows)}
    for name, samples in eval_samples.items():
        debug[name] = debug_alignment(samples, norm.half().cuda(), qw.cuda(), scales.cuda(), offsets.cuda(),
                                      int(lm["group"]), float(config["eps"]), args.debug_rows)

    model = CausalFeatureProposer(len(depths), hidden, args.width, args.heads, args.drafts,
                                  embeddings.cuda(), compact_head.cuda(), norm.cuda(), float(config["eps"])).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    label_local = candidate_map[train[2]]
    input_local = input_map[train[1]]
    if (label_local < 0).any() or (input_local < 0).any():
        raise RuntimeError("calibration vocabulary mapping failed")
    candidate_to_input = input_map[candidate]
    history, start_time = [], time.time()
    target_energy = float(train[3].float().square().mean())
    for epoch in range(args.epochs):
        order = torch.randperm(len(train[0]), generator=generator)
        sums = Counter()
        model.train()
        for begin in range(0, len(order), args.batch):
            index = order[begin:begin + args.batch]
            context = train[0][index].cuda().float()
            inputs = input_local[index].cuda()
            labels = label_local[index].cuda()
            targets = train[3][index].cuda().float()
            optimizer.zero_grad(set_to_none=True)
            logits, predicted_hidden = model(context, inputs)
            teacher_ce = torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
            mse = torch.nn.functional.mse_loss(predicted_hidden, targets) / max(target_energy, 1e-12)
            rollout_ce = torch.zeros((), device="cuda")
            prefix = inputs[:, :1]
            for step in range(args.drafts):
                rollout_logits, _ = model(context, prefix)
                last = rollout_logits[:, -1]
                rollout_ce = rollout_ce + torch.nn.functional.cross_entropy(last, labels[:, step])
                predicted_candidate = last.detach().argmax(-1)
                prefix = torch.cat((prefix, candidate_to_input[predicted_candidate.cpu()].cuda()[:, None]), 1)
            rollout_ce = rollout_ce / args.drafts
            loss = teacher_ce + args.mse_weight * mse + args.rollout_weight * rollout_ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            n = len(index)
            for key, value in (("loss", loss), ("teacher_ce", teacher_ce), ("relative_mse", mse),
                               ("rollout_ce", rollout_ce)):
                sums[key] += float(value.detach()) * n
        row = {key: value / len(train[0]) for key, value in sums.items()}
        row["epoch"] = epoch + 1
        history.append(row)
        print("@json " + json.dumps({"stage": "train", **row}, sort_keys=True), flush=True)

    model.eval()
    results = {name: evaluate(model, samples, input_map, candidate, candidate_map, args.batch)
               for name, samples in eval_samples.items()}
    rowcost = parse_rowcost(rowcost_path.read_text())
    verify_rows = args.drafts + 1
    if verify_rows not in rowcost:
        raise RuntimeError(f"rowcost lacks R={verify_rows}")
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters())
    # Optimistic byte floor: W4g128 for trainable weights, actual W4 head group,
    # token embedding lookup excluded because the production embedding is reused.
    trainable_bytes = trainable_parameters * (4.0 / 8.0 + 4.0 / 128.0)
    compact_head_bytes = len(candidate) * hidden * (4.0 / 8.0 + 4.0 / int(lm["group"]))
    estimated_streamed_bytes = trainable_bytes + compact_head_bytes
    draft_ms_floor = estimated_streamed_bytes / (args.bandwidth_gb_s * 1e6)
    for result in results.values():
        result["speed"] = speed_estimate(result, rowcost[verify_rows], draft_ms_floor, args.drafts)

    report = {
        "schema": "carthage.eagle3_style_chain_screen.v1",
        "classification": "offline acceptance measured; draft latency estimated; no CUDA proposer implemented",
        "command": " ".join(shlex.quote(value) for value in sys.argv),
        "model": str(model_path.relative_to(ROOT)), "model_sha256": sha256(model_path),
        "calibrations": [{"path": str(path.relative_to(ROOT)), "manifest_sha256": sha256(path / "meta.json")}
                         for path, _ in calibrations],
        "evaluations": {name: {"path": str(path.relative_to(ROOT)),
                                "manifest_sha256": sha256(path / "meta.json")}
                        for name, (path, _) in evaluations.items()},
        "architecture": {"depths": depths, "drafts": args.drafts, "width": args.width, "heads": args.heads,
                         "candidate_vocab": len(candidate), "candidate_sha256": hashlib.sha256(
                             candidate.numpy().tobytes()).hexdigest(), "trainable_parameters": trainable_parameters,
                         "estimated_streamed_bytes": estimated_streamed_bytes,
                         "draft_ms_bandwidth_floor": draft_ms_floor,
                         "bandwidth_gb_s_assumption": args.bandwidth_gb_s},
        "training": {"examples": len(train[0]), "epochs": args.epochs, "batch": args.batch, "lr": args.lr,
                     "mse_weight": args.mse_weight, "rollout_weight": args.rollout_weight,
                     "history": history, "elapsed_seconds": time.time() - start_time},
        "debug_alignment": debug,
        "results": results,
        "rowcost": {"path": str(rowcost_path.relative_to(ROOT)), "sha256": sha256(rowcost_path),
                    "verify_ms": rowcost[verify_rows]},
        "seed": args.seed, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "python": platform.python_version(),
        "limitations": [
            "architecture is EAGLE-3-style, not an exact reproduction of the published recipe",
            "draft latency is an optimistic bandwidth-floor estimate, not a CUDA measurement",
            "fixed compact vocabulary is calibration-derived; out-of-vocabulary targets force rejection",
            "full exact decode quality is preserved only after a future exact verifier integration",
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"schema": report["schema"], "candidate": candidate,
                  "input_vocabulary": all_input_tokens,
                  "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()
                                 if name not in ("embeddings", "head", "final_norm")}}
    torch.save(checkpoint, out.with_suffix(".pt"))
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("@json " + json.dumps({"stage": "complete", "out": str(out), "results": results}, sort_keys=True))
    mm.close(); f.close()


if __name__ == "__main__":
    main()
