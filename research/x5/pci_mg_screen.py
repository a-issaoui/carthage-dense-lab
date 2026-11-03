"""X5 screens for two ideas from the 2026-10-31 heretical reports, CPU only, before any kernel or engine work.

PCI (progressive contiguous innovation, exact on the greedy path): y_t = y_{t-1} + W dx_t with dx_t = x_t - x_{t-1}.
It saves weight bytes only if, in one fixed basis (PCA of dx on set A, folded into the weights offline), most of dx's
energy sits in a short contiguous prefix, and the tail bound can certify skipping the rest. Measured here on decode
positions of the recorded greedy traces (teacher forcing, HF fp32 Qwen2.5-1.5B-Instruct: the dense parent, not the
W4 artifact): per site, ||dx|| / ||x||, held-out energy of dx in the first 5 / 10 / 20 / 50% of the basis, and for
the LM head the rigorous per-row bound |(WB)_{i,k:} . dz_{k:}| <= ||(WB)_{i,k:}|| ||dz_{k:}|| against half the top-1
/ top-2 logit margin (a token is certified at prefix k when every row's bound fits: the earliest such k).

MG-FAS (multigrid with a Galerkin-projected coarse model of the same weights): its coarse grid is useful only if the
residual stream lives near a fixed low-rank subspace. Upper bound on the coarse model's quality: run the full model
with every decoder layer's input residual projected onto its rank-r PCA basis (fit on set A) and compare the greedy
token with the unprojected model's on set B (a real Galerkin core also reduces the inner dimensions, so it can only
be worse than this).

Kill thresholds, fixed before running:
  PCI    alive only if at the MLP inputs the 20% prefix holds >= 90% of held-out dx energy at most sites AND the LM
         head certifies a <= 20% prefix on >= 50% of tokens
  MG-FAS alive only if the rank-256 (d / 6) projected model agrees with the full model on >= 90% of greedy tokens

  nice -n 19 python3 research/x5/pci_mg_screen.py SET_A.json SET_B.json OUT.json [ROWS] [MAXLEN] [THREADS]
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HF = "/models/carthage-archive/models/Qwen2.5-1.5B-Instruct"
LAYERS = [0, 4, 9, 14, 19, 23, 27]
RANKS = [0, 64, 128, 256, 512, 1024]  # 0: identity through the same hook, the control (must agree ~100%)
PREFIX = [0.05, 0.10, 0.20, 0.50]


def seqs(path, rows, maxlen):
    out = []
    for r in json.loads(Path(path).read_text())["rows"][:rows]:
        ids = (r["prompt"] + r["out"])[-maxlen:]
        gen0 = max(1, len(ids) - len(r["out"]))
        out.append((ids, gen0))
    return out


def capture(model, data):
    """Decode-position activations: MLP inputs (post-attention norm output) at LAYERS, and the LM-head input."""
    acts = {f"mlp{li}": [] for li in LAYERS} | {"head": []}
    cur = {}
    hooks = [model.model.layers[li].post_attention_layernorm.register_forward_hook(
        lambda m, i, o, li=li: cur.__setitem__(f"mlp{li}", o[0])) for li in LAYERS]
    hooks.append(model.model.norm.register_forward_hook(lambda m, i, o: cur.__setitem__("head", o[0])))
    logits = []
    with torch.no_grad():
        for ids, g in data:
            out = model(torch.tensor([ids]))
            for k in acts:
                acts[k].append(cur[k][g - 1:].double().numpy())  # g-1: the previous position gives the first delta
            lg = out.logits[0, g - 1:].double()
            top2 = lg.topk(2, dim=1).values.numpy()  # keep only what the screens use: the margin and the argmax
            logits.append(np.column_stack([top2, lg.argmax(1).double().numpy()]))
    for h in hooks:
        h.remove()
    return acts, logits


def deltas(chunks):
    return np.vstack([c[1:] - c[:-1] for c in chunks]), np.vstack([c[1:] for c in chunks])


def pci(fit, test, model, test_logits):
    res = {}
    for site in fit:
        dfit, _ = deltas(fit[site])
        dte, xte = deltas(test[site])
        _, _, vt = np.linalg.svd(dfit, full_matrices=False)  # rows of vt: the basis, highest dx energy first
        e = ((dte @ vt.T) ** 2).sum(0)
        cum = np.cumsum(e) / e.sum()
        d = vt.shape[0]
        res[site] = {"dx_over_x": float(np.linalg.norm(dte) / np.linalg.norm(xte)),
                     "prefix_energy": {p: float(cum[int(p * d) - 1]) for p in PREFIX}}
        if site == "head":
            W = model.lm_head.weight.detach().double().numpy()
            wb = W @ vt.T  # rows of the rotated head
            # worst row's tail norm at each prefix k: max_i ||wb[i, k:]|| (the bound is this times ||dz_{k:}||)
            colmax = np.sqrt(np.cumsum((wb ** 2)[:, ::-1], axis=1)[:, ::-1]).max(0)
            del wb
            lg = np.vstack([lg[1:] for lg in test_logits])
            half = (lg[:, 0] - lg[:, 1]) / 2
            z = dte @ vt.T
            ztail = np.sqrt(np.cumsum((z ** 2)[:, ::-1], axis=1)[:, ::-1])
            okm = colmax[None, :] * ztail < half[:, None]
            ks = np.where(okm.any(1), okm.argmax(1), d)
            res[site]["head_certified_prefix"] = {p: float((ks <= int(p * d)).mean()) for p in PREFIX}
            res[site]["head_median_prefix"] = float(np.median(ks) / d)
    return res


def mg(model, fit, test_data, base_logits):
    """Greedy agreement of the model whose decoder-layer inputs are projected onto rank-r PCA bases (fit on set A)."""
    n = len(model.model.layers)
    res = {}
    for r in RANKS:
        P = []
        for li in range(n):
            if r == 0:
                P.append(torch.eye(fit[li].shape[1]))
                continue
            if len(fit[li]) < 2 * r:
                raise SystemExit(f"rank {r}: only {len(fit[li])} fit samples")
            _, _, vt = np.linalg.svd(fit[li], full_matrices=False)
            P.append(torch.tensor(vt[:r].T @ vt[:r], dtype=torch.float32))
        hooks = [model.model.layers[li].register_forward_pre_hook(
            lambda m, args, kw, li=li, P=P: ((args[0] @ P[li],) + args[1:], kw) if args else
            ((), kw | {"hidden_states": kw["hidden_states"] @ P[li]}), with_kwargs=True) for li in range(n)]
        agree = tot = 0
        with torch.no_grad():
            for (ids, g), bl in zip(test_data, base_logits, strict=True):
                lg = model(torch.tensor([ids])).logits[0, g - 1:].double().numpy()
                agree += int((lg.argmax(1) == bl[:, 2]).sum())
                tot += len(bl)
        for h in hooks:
            h.remove()
        res[r] = agree / tot
        print(f"MG rank {r}: greedy agreement {agree / tot:.3f} ({tot} tokens)", flush=True)
    return res


def residual_inputs(model, data):
    """Every decoder layer's input residual on decode positions (set A), for the MG bases."""
    n = len(model.model.layers)
    acc = [[] for _ in range(n)]

    def pre(m, args, kw, li):
        h = args[0] if args else kw["hidden_states"]
        acc[li].append(h[0, cur_g[0] - 1:].double().numpy())
    cur_g = [0]
    hooks = [model.model.layers[li].register_forward_pre_hook(
        lambda m, a, k, li=li: pre(m, a, k, li), with_kwargs=True) for li in range(n)]
    with torch.no_grad():
        for ids, g in data:
            cur_g[0] = g
            model(torch.tensor([ids]))
    for h in hooks:
        h.remove()
    return [np.vstack(a) for a in acc]


def main(a_path, b_path, out, rows, maxlen, threads):
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(threads)
    model = AutoModelForCausalLM.from_pretrained(HF, dtype=torch.float32, local_files_only=True).eval()
    A, B = seqs(a_path, rows, maxlen), seqs(b_path, rows, maxlen)
    fit, _ = capture(model, A)
    test, test_logits = capture(model, B)
    res = {"rows": rows, "maxlen": maxlen, "pci": pci(fit, test, model, test_logits)}
    for site, v in res["pci"].items():
        print(site, json.dumps(v), flush=True)
    res["mg_agreement"] = mg(model, residual_inputs(model, A), B, test_logits)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[3]) if len(a) > 3 else 16, int(a[4]) if len(a) > 4 else 1024,
         int(a[5]) if len(a) > 5 else 4)
