#!/usr/bin/env python3
"""Falsification prototype for learned multi-token prediction.

This is deliberately offline. It asks whether small residual MLPs can predict
future final hidden states well enough to match the BF16 model's future greedy
argmax. Exact target verification would preserve output quality, but runtime
integration is justified only if prefix acceptance clears the measured TU117
row-cost threshold.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
ROW_MS = {1: 3.001, 2: 3.787, 3: 4.185, 4: 4.735}


class FutureHead(nn.Module):
    def __init__(self, hidden: int, rank: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.up = nn.Linear(hidden, rank, bias=False)
        self.down = nn.Linear(rank, hidden, bias=False)
        nn.init.zeros_(self.down.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(torch.nn.functional.silu(self.up(self.norm(x))))


def chunks(ids: list[int], seq: int, count: int) -> list[list[int]]:
    usable = min(len(ids) // seq, count)
    return [ids[i * seq:(i + 1) * seq] for i in range(usable)]


@torch.no_grad()
def extract(base: nn.Module, sequences: list[list[int]], device: str) -> torch.Tensor:
    rows = []
    for i, ids in enumerate(sequences):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        h = base(x, use_cache=False).last_hidden_state[0].half().cpu()
        rows.append(h)
        print(json.dumps({"extract": i + 1, "of": len(sequences)}), flush=True)
    return torch.stack(rows)


@torch.no_grad()
def labels(lm_head: nn.Module, hidden: torch.Tensor, device: str, batch: int = 128) -> torch.Tensor:
    flat = hidden.flatten(0, 1)
    out = []
    for i in range(0, len(flat), batch):
        logits = lm_head(flat[i:i + batch].to(device)).float()
        out.append(logits.argmax(-1).cpu())
    return torch.cat(out).reshape(hidden.shape[:2])


def dataset(hidden: torch.Tensor, horizon: int) -> tuple[torch.Tensor, list[torch.Tensor]]:
    x = hidden[:, :-horizon].reshape(-1, hidden.shape[-1]).float()
    ys = [hidden[:, h:, :][:, :hidden.shape[1] - horizon].reshape(-1, hidden.shape[-1]).float()
          for h in range(1, horizon + 1)]
    return x, ys


@torch.no_grad()
def argmax_for(lm_head: nn.Module, h: torch.Tensor, device: str, batch: int = 128) -> torch.Tensor:
    result = []
    for i in range(0, len(h), batch):
        result.append(lm_head(h[i:i + batch].to(device).half()).float().argmax(-1).cpu())
    return torch.cat(result)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--train-tokens", type=int, default=8192)
    ap.add_argument("--eval-tokens", type=int, default=2048)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--horizons", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261019)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    device = "cuda"
    model_path = ROOT / "models/hf/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    train_ids = tokenizer.encode((ROOT / "data/wikitext2-train.raw").read_text(), add_special_tokens=False)
    eval_ids = tokenizer.encode((ROOT / "data/wikitext2-test.raw").read_text(), add_special_tokens=False)
    train_seq = chunks(train_ids, args.seq, (args.train_tokens + args.seq - 1) // args.seq)
    eval_seq = chunks(eval_ids, args.seq, (args.eval_tokens + args.seq - 1) // args.seq)

    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.float16,
                                                 attn_implementation="eager").to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    train_h = extract(model.model, train_seq, device)
    eval_h = extract(model.model, eval_seq, device)
    eval_labels = labels(model.lm_head, eval_h, device)
    x_train, y_train = dataset(train_h, args.horizons)
    x_eval, y_eval = dataset(eval_h, args.horizons)
    label_eval = [eval_labels[:, h:][:, :eval_h.shape[1] - args.horizons].reshape(-1)
                  for h in range(1, args.horizons + 1)]
    del train_h, eval_h

    heads = nn.ModuleList([FutureHead(model.config.hidden_size, args.rank) for _ in range(args.horizons)]).to(device)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=2e-3, weight_decay=1e-4)
    batch = 256
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        order = torch.randperm(len(x_train), generator=generator)
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            x = x_train[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = 0.0
            for head, y in zip(heads, y_train):
                target = y[idx].to(device)
                pred = head(x)
                loss = loss + torch.nn.functional.mse_loss(pred, target)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(idx)
        if epoch % 5 == 0 or epoch + 1 == args.epochs:
            print(json.dumps({"epoch": epoch + 1, "mse_sum": total / len(x_train)}), flush=True)

    predictions = []
    hidden_metrics = []
    for head, target_h in zip(heads, y_eval):
        pred_parts = []
        for start in range(0, len(x_eval), batch):
            pred_parts.append(head(x_eval[start:start + batch].to(device)).half().cpu())
        pred_h = torch.cat(pred_parts)
        predictions.append(argmax_for(model.lm_head, pred_h, device))
        hidden_metrics.append({
            "mse": float(torch.mean((pred_h.float() - target_h) ** 2)),
            "cosine": float(torch.nn.functional.cosine_similarity(pred_h.float(), target_h).mean()),
        })
    matches = [p == y for p, y in zip(predictions, label_eval)]
    prefix = torch.ones_like(matches[0], dtype=torch.bool)
    horizons = []
    expected = 0.0
    for i, match in enumerate(matches):
        prefix &= match
        acc = float(match.float().mean())
        joint = float(prefix.float().mean())
        expected += joint
        horizons.append({"horizon": i + 1, "independent_argmax_agreement": acc,
                         "prefix_acceptance": joint, **hidden_metrics[i]})
    estimates = []
    for k in range(1, args.horizons + 1):
        accepted = sum(x["prefix_acceptance"] for x in horizons[:k])
        tok_per_pass = 1.0 + accepted
        estimates.append({"draft_tokens": k, "expected_accepted": accepted, "tokens_per_pass": tok_per_pass,
                          "zero_draft_cost_tok_s": 1000.0 * tok_per_pass / ROW_MS[k + 1],
                          "classification": "estimated upper bound"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": heads.state_dict(), "rank": args.rank, "horizons": args.horizons},
               args.out.with_suffix(".pt"))
    report = {"seed": args.seed, "rank": args.rank, "epochs": args.epochs,
              "train_examples": len(x_train), "eval_examples": len(x_eval), "horizons": horizons,
              "estimates": estimates, "elapsed_sec": time.time() - t0,
              "note": "BF16 hidden-state feasibility; target-engine agreement is not yet measured"}
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
