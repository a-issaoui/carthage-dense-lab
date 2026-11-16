#!/usr/bin/env python3
"""N35 stage 1b, all 40 layers: transformers' Qwen3_5MoeDecoderLayer against tests/q35_blocks_ref.layer_forward on the
KAT-Coder-V2.5-Dev weights, one layer at a time, CPU only. Writes q35_layer_parity.json beside this file.

Needs transformers >= 5.2 (the repository's pin has no qwen3_5_moe), so it runs in a separate Python:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 nice -n 10 <python> research/n5/results/n35/q35_layer_parity.py [SEED ...]
(default seeds 1 2 3; every seed is one entry of the JSON's "runs").

Input: N seeded token ids (not text); the residual stream entering layer i is the fp32 output of q35_blocks_ref's
layer i - 1. N = 80 crosses the reference's 64-token chunk of the delta rule. Per layer, four full passes: mine fp32,
reference fp32, mine fp64, reference fp64 (fp64 end to end, see ref_true_fp64 in tests/test_q35_block_parity.py).
Rule per layer (tests/q35_blocks_ref.py, where it is derived): |mine32 - ref64| <= C x 2^-24 x S with S = max(max|layer
input|, max|ref64|) and C = 29.7; |mine64 - ref64| <= 1e-10 x max|ref64|; and the same experts in the same order in
both dtypes. The earlier ratio to the reference's own fp32 error is still recorded, not judged (N5 G488).

Memory: tensors are read with pread (no mmap of the 5 GiB shards), a layer's experts only if routed to, one dtype at a
time, freed pages handed back with malloc_trim; the peak RSS of each layer is recorded (VmHWM, reset per layer).
"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tests"))
import q35_blocks_ref as qb
import test_q35_block_parity as tp

N, SEEDS = 80, (1, 2, 3)
LIBC, rss_gib, reset_peak = tp.LIBC, tp.rss_gib, tp.reset_peak  # one implementation, in the test module


PreadWeights = tp.Weights  # the reader lives in the test module (no mmap of the shards)


def one(cfg, i, name, x32):
    """One (layer, dtype): mine and the reference, full pass over N tokens."""
    dtype = tp.DT[name]
    kind, p, eps = cfg["layer_types"][i], qb.LAYER.format(i), cfg["rms_norm_eps"]
    W, x = PreadWeights(tp.MODEL_DIR, dtype), x32.to(dtype)
    n = x.shape[0]
    u = qb.rms_norm(x, W[p + "input_layernorm.weight"], eps)
    mix = (qb.deltanet_forward if kind == "linear_attention" else qb.gated_attention)(W, cfg, i, u)[0]
    u2 = qb.rms_norm(x + mix, W[p + "post_attention_layernorm.weight"], eps)
    idx, _, probs = qb.moe_route(W, cfg, i, u2)
    srt, k = probs.sort(dim=-1, descending=True).values, cfg["num_experts_per_tok"]
    hit = set(idx.flatten().tolist())
    with tp.ref_true_fp64(name == "fp64"):
        rc = tp.ref_config(cfg)
        # the reference layer first: it reads each routed expert once, straight into its stacked storage, which W
        # then points at, so mine (below) and the reference share one copy
        layer, rot = tp.build_ref_layer(rc, W, i, hit), tp._mq().Qwen3_5MoeTextRotaryEmbedding(rc)
        gc.collect()
        LIBC.malloc_trim(0)
        pe = tp.ref_positions(rot, 0, n, x[None])
        amask = None if kind == "linear_attention" else tp.causal_mask(n, n, dtype)
        _, _, ridx = layer.mlp.gate(u2)
        ref = layer(x[None], position_embeddings=pe, attention_mask=amask, past_key_values=None)[0]
    mine, _ = qb.layer_forward(W, cfg, i, x)
    r = {"mine": mine.clone(), "ref": ref.clone(), "route_equal": bool(torch.equal(ridx, idx)), "idx": idx.clone(),
         "experts_hit": len(hit), "route_min_gap": float((srt[:, k - 1] - srt[:, k]).min())}
    W.close()
    del layer, W
    gc.collect()
    LIBC.malloc_trim(0)
    return r


def run_seed(cfg, seed):
    """All layers for one seed: {"seed", "layers": [row], "summary"}."""
    W = PreadWeights(tp.MODEL_DIR, torch.float32)
    ids = torch.randint(0, cfg["vocab_size"], (N,), generator=torch.Generator().manual_seed(seed)).tolist()
    x = W.rows(qb.EMBED, ids)
    W.close()
    C, rows = qb.fp32_rule_c(cfg), []
    for i in range(cfg["num_hidden_layers"]):
        reset_peak()
        t0 = time.time()
        a = one(cfg, i, "fp32", x)
        b = one(cfg, i, "fp64", x)
        scale = float(b["ref"].abs().max())
        row = {"seed": seed, "layer": i, "kind": cfg["layer_types"][i], "max_abs_in": float(x.abs().max()), "max_abs_ref": scale,
               "mine32_vs_ref32": tp.md(a["mine"], a["ref"]), "mine32_vs_ref64": tp.md(a["mine"], b["ref"]),
               "ref32_vs_ref64": tp.md(a["ref"], b["ref"]), "mine64_vs_ref64": tp.md(b["mine"], b["ref"]),
               "route_equal_fp32": a["route_equal"], "route_equal_fp64": b["route_equal"],
               "route_fp32_is_fp64": bool(torch.equal(a["idx"], b["idx"])),
               "route_min_gap_fp64": b["route_min_gap"], "experts_hit": b["experts_hit"]}
        row["tolerance_abs"] = qb.fp32_bound(cfg, x, b["ref"])
        row["mine32_over_bound"] = row["mine32_vs_ref64"] / row["tolerance_abs"]
        row["ref32_over_bound"] = row["ref32_vs_ref64"] / row["tolerance_abs"]  # the reference's own fp32: not judged
        row["mine32_over_u_scale"], row["ref32_over_u_scale"] = C * row["mine32_over_bound"], C * row["ref32_over_bound"]
        row["ratio_mine32_over_ref32_error"] = row["mine32_vs_ref64"] / row["ref32_vs_ref64"]  # the earlier rule's ratio (<= 4): not judged
        row["rel_mine64_vs_ref64"] = row["mine64_vs_ref64"] / scale
        row["finite"] = bool(torch.isfinite(a["mine"]).all() and torch.isfinite(a["ref"]).all())
        row["pass"] = bool(row["finite"] and row["mine32_vs_ref64"] <= row["tolerance_abs"]
                           and row["rel_mine64_vs_ref64"] <= tp.FP64_REL
                           and row["route_equal_fp32"] and row["route_equal_fp64"])
        row["seconds"] = round(time.time() - t0, 1)
        row["peak_rss_gib"] = round(rss_gib("VmHWM"), 2)
        rows.append(row)
        x = a["mine"].float()
        del a, b
        gc.collect()
        print(json.dumps(row), flush=True)
    return {"seed": seed, "layers": rows, "summary": summary(rows)}


def summary(rows):
    worst = max(rows, key=lambda r: r["mine32_over_bound"])
    return {"layers_done": len(rows), "failing": [[r["seed"], r["layer"]] for r in rows if not r["pass"]],
            "fp32_routes_differ_from_fp64": [[r["seed"], r["layer"]] for r in rows if not r["route_fp32_is_fp64"]],
            "worst_mine32_over_bound": {k: worst[k] for k in ("seed", "layer", "kind", "mine32_over_bound", "mine32_over_u_scale")},
            "old_rule_would_fail": [[r["seed"], r["layer"]] for r in rows if r["ratio_mine32_over_ref32_error"] > 4.0],
            **{f"{f}_{k}": fn(r[f] for r in rows) for f in (
                "mine32_vs_ref32", "mine32_vs_ref64", "ref32_vs_ref64", "mine64_vs_ref64", "rel_mine64_vs_ref64",
                "mine32_over_bound", "ref32_over_bound", "ratio_mine32_over_ref32_error", "peak_rss_gib")
               for k, fn in (("min", min), ("max", max))}}


def main(seeds=SEEDS):
    torch.manual_seed(0)
    cfg = tp.text_config()
    out = {"what": "transformers Qwen3_5MoeDecoderLayer vs tests/q35_blocks_ref.layer_forward, every layer, full pass",
           "model": "KAT-Coder-V2.5-Dev", "tokens": N, "seeds": list(seeds), "label": "measured",
           "input": "layer i gets the fp32 output of q35_blocks_ref layer i-1 (embedding rows of seeded ids at layer 0)",
           "rule": f"mine32_vs_ref64 <= C * 2^-24 * max(max_abs_in, max_abs_ref), C = {qb.fp32_rule_c(cfg):.4f} "
                   f"(tests/q35_blocks_ref.py); mine64_vs_ref64 <= {tp.FP64_REL} * max_abs_ref; same experts, same order, "
                   "fp32 and fp64",
           "torch": torch.__version__, "transformers": __import__("transformers").__version__,
           "threads": torch.get_num_threads(), "runs": []}
    with torch.no_grad():
        for seed in seeds:
            out["runs"].append(run_seed(cfg, seed))
            out["summary"] = summary([r for run in out["runs"] for r in run["layers"]])
            (HERE / "q35_layer_parity.json").write_text(json.dumps(out, indent=1) + "\n")
    return 1 if out["summary"]["failing"] else 0


if __name__ == "__main__":
    sys.exit(main(tuple(int(a) for a in sys.argv[1:]) or SEEDS))
