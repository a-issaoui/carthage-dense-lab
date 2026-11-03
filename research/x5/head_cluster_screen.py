"""X5 HC-0 (research/x5/PLAN.md): an oracle screen for exact branch-and-bound over vocabulary clusters (external idea,
2026-11-01; materially different from the closed LH1 / LH1b, which bounded by a prefix of the hidden dimensions).
Qwen3-0.6B (tied head), fp32 HF weights on the CPU. Rows are clustered by k-means (C clusters); per cluster the
centroid c and the radius r = max ||w_i - c||, so every logit in it is <= h.c + ||h|| r. Real final hidden states
(the head's input; teacher-forced on repository text, positions after the first 64). With the ORACLE threshold (the
exact top logit) a cluster is pruned when its bound is below it: the pruned share of rows is the maximum the bounds
allow (a real search finds the top only after evaluating clusters, and quantisation / rounding margins add slack);
reported overall and for small-margin positions (top-1 - top-2 < 1 and < 0.1). The bound itself costs C dot products.
Kill: oracle pruning < 50% of rows at the best C.
  CUDA_VISIBLE_DEVICES= python3 research/x5/head_cluster_screen.py
"""
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HF = ROOT / "models/hf/Qwen3-0.6B"
torch.set_num_threads(10)
tok = AutoTokenizer.from_pretrained(HF)
m = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32).eval()
ids = tok((ROOT / "docs/ROADMAP.md").read_text())["input_ids"][:3 * 320]
H = []
with torch.no_grad():
    for w in range(3):
        out = m(torch.tensor([ids[w * 320:(w + 1) * 320]]), output_hidden_states=True)
        H.append(out.hidden_states[-1][0, 64:].numpy())
H = np.concatenate(H).astype(np.float64)
W = m.lm_head.weight.detach().numpy().astype(np.float32)
L = H @ W.T.astype(np.float64)
top2 = np.sort(L, 1)[:, -2:]
top, margin = top2[:, 1], top2[:, 1] - top2[:, 0]
print(f"states {H.shape}, head {W.shape}, median margin {np.median(margin):.2f}", flush=True)
rng = np.random.default_rng(0)
res = {"states": int(len(H)), "vocab": int(len(W)), "median_top1_top2_margin": float(np.median(margin))}
for C in (256, 1024, 4096):
    cent = W[rng.choice(len(W), C, replace=False)].copy()
    wn = (W * W).sum(1)[:, None]
    for _ in range(6):
        lab = (wn - 2 * W @ cent.T + (cent * cent).sum(1)[None]).argmin(1)
        for c in range(C):
            sel = W[lab == c]
            if len(sel):
                cent[c] = sel.mean(0)
    size = np.bincount(lab, minlength=C)
    rad = np.array([np.sqrt(((W[lab == c] - cent[c]) ** 2).sum(1)).max() if size[c] else 0.0 for c in range(C)])
    hn = np.linalg.norm(H, axis=1)
    ub = H @ cent.T.astype(np.float64) + hn[:, None] * rad[None]
    pruned = ((ub < top[:, None]) * size[None]).sum(1) / len(W)
    r = {"median_rows_pruned": float(np.median(pruned)), "p10": float(np.percentile(pruned, 10)),
         "margin_lt_1": float(np.median(pruned[margin < 1])) if (margin < 1).any() else None,
         "margin_lt_0.1": float(np.median(pruned[margin < 0.1])) if (margin < 0.1).any() else None,
         "n_margin_lt_1": int((margin < 1).sum()), "n_margin_lt_0.1": int((margin < 0.1).sum()),
         "mean_radius": float(rad.mean()), "mean_h_norm": float(hn.mean()),
         "mean_bound_slack": float((hn[:, None] * rad[None]).mean()), "bound_cost_rows": C}
    res[C] = r
    print(C, json.dumps(r), flush=True)
(ROOT / "research/x5/results/head_cluster_screen.json").write_text(json.dumps(res, indent=1) + "\n")
