#!/usr/bin/env python3
"""Evaluate useful fixed-budget tree topologies for the saved proposer.

This is an offline acceptance screen.  It does not implement tree attention or
claim CUDA latency.  Topologies consume one, three, or seven draft nodes (R=2,
R=4, or R=8 including the mandatory root row) and use the matching measured
verifier cost.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.mtp import eagle3_chain_screen as chain


def accepted_prefix(labels: torch.Tensor, predictions: torch.Tensor) -> torch.Tensor:
    """Number of consecutive matching columns for [examples, positions]."""
    if labels.shape != predictions.shape or labels.ndim != 2:
        raise ValueError("labels and predictions must have the same rank-2 shape")
    return (labels == predictions).cumprod(1).sum(1)


def topk_hit(labels: torch.Tensor, predictions: torch.Tensor, k: int) -> torch.Tensor:
    if labels.ndim != 1 or predictions.ndim != 2 or len(labels) != len(predictions):
        raise ValueError("labels must be rank 1 and predictions rank 2 with matching rows")
    if not 1 <= k <= predictions.shape[1]:
        raise ValueError("k is outside the available predictions")
    return (labels[:, None] == predictions[:, :k]).any(1).long()


def summarize(accepted: torch.Tensor, nodes: int, verify_ms: float) -> dict:
    hist = torch.bincount(accepted.cpu(), minlength=nodes + 1).tolist()
    mean = float(accepted.float().mean())
    emitted = 1.0 + mean
    return {
        "examples": len(accepted),
        "accepted_draft_prefix_histogram": hist,
        "accepted_drafts_mean": mean,
        "emitted_tokens_per_pass": emitted,
        "verify_rows": nodes + 1,
        "verify_ms_measured": verify_ms,
        "tok_s_zero_draft_cost_ceiling": 1000.0 * emitted / verify_ms,
    }


@torch.inference_mode()
def evaluate(model: chain.CausalFeatureProposer, samples, input_map: torch.Tensor,
             candidate: torch.Tensor, batch_size: int, rowcost: dict[int, float]) -> dict:
    contexts, inputs, labels, _ = samples
    nodes = {
        "r2_chain1": 1,
        "r4_chain_1_1_1": 3,
        "r4_root3": 3,
        "r4_root2_then_top1": 3,
        "r4_top1_then_depth2_top2": 3,
        "r8_root7": 7,
        "r8_binary_plus_deepest": 7,
        "r8_root3_each_top1_plus_deepest": 7,
        "r8_top1_depth2_top3_each_top1": 7,
    }
    outputs = {name: [] for name in nodes}
    for start in range(0, len(contexts), batch_size):
        context = contexts[start:start + batch_size].cuda().float()
        target = labels[start:start + batch_size]
        seed = input_map[inputs[start:start + batch_size, :1]].cuda()
        if (seed < 0).any():
            raise RuntimeError("evaluation seed token missing from proposer input vocabulary")

        root_logits, _ = model(context, seed)
        root_local = root_logits[:, -1].topk(7, dim=-1).indices.cpu()
        root_tokens = candidate[root_local]
        depth2 = []
        for root_index in range(3):
            root_input = input_map[root_tokens[:, root_index:root_index + 1]].cuda()
            logits, _ = model(context, torch.cat((seed, root_input), 1))
            depth2.append(candidate[logits[:, -1].topk(3, dim=-1).indices.cpu()])
        depth3 = []
        root1_input = input_map[root_tokens[:, :1]].cuda()
        for depth2_index in range(3):
            second_input = input_map[depth2[0][:, depth2_index:depth2_index + 1]].cuda()
            logits, _ = model(context, torch.cat((seed, root1_input, second_input), 1))
            depth3.append(candidate[logits[:, -1].argmax(-1).cpu()])

        outputs["r2_chain1"].append((target[:, 0] == root_tokens[:, 0]).long())
        chain_predictions = torch.stack((root_tokens[:, 0], depth2[0][:, 0], depth3[0]), 1)
        outputs["r4_chain_1_1_1"].append(accepted_prefix(target, chain_predictions))

        root3 = topk_hit(target[:, 0], root_tokens, 3)
        outputs["r4_root3"].append(root3)

        root2 = target[:, 0, None] == root_tokens[:, :2]
        fork = root2.any(1).long()
        fork += (root2[:, 0] & (target[:, 1] == depth2[0][:, 0])).long()
        outputs["r4_root2_then_top1"].append(fork)

        deep = (target[:, 0] == root_tokens[:, 0]).long()
        deep += ((target[:, 0] == root_tokens[:, 0]) &
                 (target[:, 1, None] == depth2[0][:, :2]).any(1)).long()
        outputs["r4_top1_then_depth2_top2"].append(deep)

        outputs["r8_root7"].append(topk_hit(target[:, 0], root_tokens, 7))

        # Seven nodes: two roots; two children under each; one grandchild under root-0/child-0.
        binary = (target[:, 0, None] == root_tokens[:, :2]).any(1).long()
        for root_index in range(2):
            root_match = target[:, 0] == root_tokens[:, root_index]
            binary += (root_match & (target[:, 1, None] == depth2[root_index][:, :2]).any(1)).long()
        binary += ((target[:, 0] == root_tokens[:, 0]) & (target[:, 1] == depth2[0][:, 0]) &
                   (target[:, 2] == depth3[0])).long()
        outputs["r8_binary_plus_deepest"].append(binary)

        # Seven nodes: three roots; one child under each; one grandchild under the top path.
        root3_deep = (target[:, 0, None] == root_tokens[:, :3]).any(1).long()
        for root_index in range(3):
            root_match = target[:, 0] == root_tokens[:, root_index]
            root3_deep += (root_match & (target[:, 1] == depth2[root_index][:, 0])).long()
        root3_deep += ((target[:, 0] == root_tokens[:, 0]) & (target[:, 1] == depth2[0][:, 0]) &
                       (target[:, 2] == depth3[0])).long()
        outputs["r8_root3_each_top1_plus_deepest"].append(root3_deep)

        # Seven nodes: top root; three second-level candidates; one child under each.
        deep3 = (target[:, 0] == root_tokens[:, 0]).long()
        deep3 += ((target[:, 0] == root_tokens[:, 0]) &
                  (target[:, 1, None] == depth2[0]).any(1)).long()
        for depth2_index in range(3):
            deep3 += ((target[:, 0] == root_tokens[:, 0]) &
                      (target[:, 1] == depth2[0][:, depth2_index]) &
                      (target[:, 2] == depth3[depth2_index])).long()
        outputs["r8_top1_depth2_top3_each_top1"].append(deep3)

    return {name: summarize(torch.cat(values), count, rowcost[count + 1])
            for name, values in outputs.items() for count in (nodes[name],)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, help="saved chain-screen JSON")
    parser.add_argument("--rowcost", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")

    root = chain.ROOT
    report_path = (root / args.report).resolve() if not args.report.is_absolute() else args.report.resolve()
    saved = json.loads(report_path.read_text())
    checkpoint_path = report_path.with_suffix(".pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_path = (root / saved["model"]).resolve()
    architecture = saved["architecture"]
    depths = list(map(int, architecture["depths"]))
    drafts = int(architecture["drafts"])
    if drafts != 3:
        raise RuntimeError("the three-node topology screen requires a proposer trained for three drafts")

    f, mm, header, blob = chain.cbin.open_cbin(model_path)
    config, linears = header["config"], header["linears"]
    hidden, layers, vocab = (int(config[key]) for key in ("hidden", "layers", "vocab"))
    lm, embedding = linears["lm_head"], linears["embed"]
    candidate = checkpoint["candidate"].long()
    input_vocabulary = checkpoint["input_vocabulary"].long()
    input_map = chain.id_map(input_vocabulary, vocab)

    qw = chain.cbin.tensor_from_cbin(mm, header, blob, "lm_head.qweight").clone().contiguous()
    scales = chain.cbin.tensor_from_cbin(mm, header, blob, "lm_head.scales").clone().contiguous()
    offsets = chain.cbin.tensor_from_cbin(mm, header, blob, "lm_head.offsets").clone().contiguous()
    eqw = chain.cbin.tensor_from_cbin(mm, header, blob, "embed.qweight").clone().contiguous()
    escales = chain.cbin.tensor_from_cbin(mm, header, blob, "embed.scales").clone().contiguous()
    norm = chain.cbin.tensor_from_cbin(mm, header, blob, "final_norm").float().clone().contiguous()
    embeddings = chain.unpack_w8_rows(eqw, escales, input_vocabulary, int(embedding["group"]))
    compact_head = chain.unpack_w4_rows(qw, scales, offsets, candidate, int(lm["group"]))
    model = chain.CausalFeatureProposer(len(depths), hidden, int(architecture["width"]),
                                        int(architecture["heads"]), drafts, embeddings.cuda(),
                                        compact_head.cuda(), norm.cuda(), float(config["eps"])).cuda()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    rowcost_path = (root / args.rowcost).resolve() if not args.rowcost.is_absolute() else args.rowcost.resolve()
    rowcost = chain.parse_rowcost(rowcost_path.read_text())
    if not {2, 4, 8}.issubset(rowcost):
        raise RuntimeError("row-cost record lacks one or more of R=2/R=4/R=8")

    results = {}
    for name, record in saved["evaluations"].items():
        directory = (root / record["path"]).resolve()
        manifest = chain.checked_manifest(directory, model_path)
        features, tokens = chain.load_rollouts(directory, manifest, depths, hidden, layers, vocab)
        samples = chain.build_samples(features, tokens, 0, drafts)
        results[name] = evaluate(model, samples, input_map, candidate, args.batch, rowcost)
        expected = saved["results"][name]["accepted_draft_prefix_histogram"]
        observed = results[name]["r4_chain_1_1_1"]["accepted_draft_prefix_histogram"]
        if observed != expected:
            raise RuntimeError(f"{name}: checkpoint replay differs from saved chain result: {observed} != {expected}")

    output = {
        "schema": "carthage.eagle3_style_fixed_tree_screen.v1",
        "classification": "offline acceptance measured; zero-draft-cost ceiling calculated; no tree CUDA runtime",
        "source_report": str(report_path.relative_to(root)),
        "source_report_sha256": chain.sha256(report_path),
        "checkpoint": str(checkpoint_path.relative_to(root)),
        "checkpoint_sha256": chain.sha256(checkpoint_path),
        "model": saved["model"],
        "model_sha256": saved["model_sha256"],
        "verifier_rowcost": str(rowcost_path.relative_to(root)),
        "verifier_ms": {str(rows): rowcost[rows] for rows in (2, 4, 8)},
        "topologies": {
            "r2_chain1": "one root candidate",
            "r4_chain_1_1_1": "one child at each of three depths; exact saved-chain replay",
            "r4_root3": "three root candidates; maximum accepted draft depth one",
            "r4_root2_then_top1": "two root candidates and one child below the top root candidate",
            "r4_top1_then_depth2_top2": "top root candidate and two candidates at depth two",
            "r8_root7": "seven root candidates; maximum accepted draft depth one",
            "r8_binary_plus_deepest": "two roots, two children per root, one top-path grandchild",
            "r8_root3_each_top1_plus_deepest": "three roots, one child each, one top-path grandchild",
            "r8_top1_depth2_top3_each_top1": "one root, three children, one grandchild per child",
        },
        "results": results,
        "limitations": [
            "same trained proposer and held-out rollouts as the source chain screen",
            "only verifier-node allocation changes; tree attention latency is not implemented or measured",
            "the saved proposer was trained for a three-token chain, not retrained for branch diversity",
        ],
    }
    out = (root / args.out).resolve() if not args.out.is_absolute() else args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output["results"], indent=2, sort_keys=True))
    mm.close(); f.close()


if __name__ == "__main__":
    main()
