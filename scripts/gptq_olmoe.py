#!/usr/bin/env python3
"""GPTQ for OLMoE's experts, in Carthage's W4 format (w = scale * q + offset, q in 0..15, per-group asymmetric).

Measured result (BENCHMARK_RESULTS.md §14): with the correct RMSNorm epsilon round-to-nearest W4 g64 + W8 attention
is already +1.3% WikiText-2 perplexity over bf16, and GPTQ experts give 10.85 vs 10.82 — no gain. Kept as a tool.
GPTQ quantizes each column and pushes its rounding error onto the not-yet-quantized columns, weighted by the
inverse Hessian of the layer's inputs, H = X^T X over calibration tokens.

Runs layer by layer so a 4 GB GPU suffices: one layer's bf16 weights (~0.8 GB) plus the per-expert Hessians of that
layer (~1.3 GB) are on the GPU at a time. Each expert's Hessian comes only from the calibration tokens routed to it.
The full-precision residual stream is propagated (non-sequential GPTQ). All 64 experts of a layer are quantized in one
batched pass over the columns.

    python3 scripts/gptq_olmoe.py                      # -> models/OLMoE-1B-7B-0924-Instruct/carthage_experts_gptq_w4g64.safetensors
Calibration: WikiText-2 *train* (the perplexity benchmark uses the test split), 128 x 512 tokens.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime.qlinear import pack_w4  # noqa: E402

MODEL = os.path.join(ROOT, "models", "OLMoE-1B-7B-0924-Instruct")
# The repository's pinned local calibration corpus (document-disjoint from data/wikitext2-test.raw). No network
# fallback: an unpinned download would make the calibration set, and therefore the artifact, unreproducible.
TRAIN = os.path.join(ROOT, "data", "wikitext2-train.raw")


def calibration_ids(tok, n_seq: int, seq_len: int):
    if not os.path.exists(TRAIN):
        raise FileNotFoundError(f"calibration corpus {TRAIN} is missing (see data/*.json manifests)")
    with open(TRAIN) as f:
        ids = tok(f.read(), add_special_tokens=False).input_ids
    g = torch.Generator().manual_seed(0)
    if len(ids) <= seq_len:
        raise ValueError(f"calibration corpus has {len(ids)} tokens, need more than seq_len={seq_len}")
    starts = torch.randint(0, len(ids) - seq_len, (n_seq,), generator=g).tolist()  # kept as-is: reproducible samples
    return [ids[s:s + seq_len] for s in starts]


class Weights:
    def __init__(self, path):
        idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.where = {k: os.path.join(path, v) for k, v in idx.items()}
        self.h = {}

    def __call__(self, name, dev="cuda"):
        f = self.where[name]
        if f not in self.h:
            self.h[f] = safe_open(f, "pt", device="cpu")
        return self.h[f].get_tensor(name).to(dev)


def rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(x, cos, sin):
    half = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin


@torch.no_grad()
def _inv_chol_upper(h: torch.Tensor, d: float, name: str = "") -> torch.Tensor:
    """Upper Cholesky factor of h^-1 (h already dampened by d). A Hessian dominated by one huge channel (MiniCPM3's
    massive activation) can lose positive-definiteness in fp32: retry in fp64, then add 10x more dampening per retry,
    as reference GPTQ implementations do. Every fallback is logged."""
    x, eye = h, None
    for _ in range(5):
        try:
            L = torch.linalg.cholesky(x)
            return torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True).to(h.dtype)
        except torch.linalg.LinAlgError:  # pyright: ignore[reportPrivateImportUsage] - public (torch docs), not re-exported by the stubs
            if x.dtype != torch.float64:
                print(f"  Hessian {name} K={h.shape[0]} (dampening {d:.3g}): not positive-definite in fp32, retrying in "
                      "fp64", flush=True)
                x = x.double()
            else:
                d *= 10
                print(f"  Hessian {name} K={h.shape[0]}: still not positive-definite, dampening +{d:.3g}", flush=True)
                eye = torch.eye(x.shape[0], dtype=x.dtype, device=x.device) if eye is None else eye
                x = x + d * eye
    raise RuntimeError(f"Hessian K={h.shape[0]} not positive-definite even with extra dampening")


def gptq_batched(W: torch.Tensor, H: torch.Tensor, group: int, block: int = 128, damp: float = 0.01, name: str = ""):
    """W [E, N, K] fp32, H [E, K, K] fp32 -> (q [E, N, K] int in 0..15, scales/offsets [E, K/group, N] fp16)."""
    E, N, K = W.shape
    assert block % group == 0 and K % block == 0
    W = W.clone()
    diag = torch.diagonal(H, dim1=1, dim2=2)
    dead = diag == 0
    for e in range(E):  # columns no calibration token touched: any value works, zero them
        H[e, dead[e], dead[e]] = 1
        W[e][:, dead[e]] = 0
    # dampening and the inverse in place (H is the caller's copy): a 7B down_proj Hessian is 1.34 GB, and the
    # out-of-place version held about four of them at once
    H.diagonal(dim1=1, dim2=2).add_(damp * diag.mean(-1)[:, None])
    # per matrix: the batched cholesky_inverse (MAGMA) hits an illegal memory access on this PyTorch build
    for e in range(E):
        H[e] = _inv_chol_upper(H[e], damp * diag[e].mean().item(), name)
    Hinv = H
    Q = torch.zeros(E, N, K, dtype=torch.uint8, device=W.device)
    scales = torch.zeros(E, K // group, N, device=W.device)
    offsets = torch.zeros(E, K // group, N, device=W.device)
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, :, i1:i2].clone()
        Err = torch.zeros_like(W1)
        Hi = Hinv[:, i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:  # group parameters from the error-updated weights (block % group == 0: in-block)
                g = W1[:, :, i:i + group]
                lo, hi = g.amin(-1), g.amax(-1)
                s = ((hi - lo) / 15).clamp(min=1e-8).half().float().clamp(min=6e-8)
                o = lo.half().float()
                scales[:, col // group], offsets[:, col // group] = s, o
            s, o = scales[:, col // group], offsets[:, col // group]
            w = W1[:, :, i]
            q = torch.clamp(torch.round((w - o) / s), 0, 15)
            Q[:, :, col] = q.to(torch.uint8)
            err = (w - (q * s + o)) / Hi[:, i, i][:, None]
            W1[:, :, i:] -= err[:, :, None] * Hi[:, i, i:][:, None, :]
            Err[:, :, i] = err
        W[:, :, i2:] -= Err @ Hinv[:, i1:i2, i2:]
    return Q, scales.half(), offsets.half()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--nseq", type=int, default=128)
    ap.add_argument("--seqlen", type=int, default=512)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    cfg = json.load(open(os.path.join(MODEL, "config.json")))
    L, E, k, D = cfg["num_hidden_layers"], cfg["num_experts"], cfg["num_experts_per_tok"], cfg["hidden_size"]
    H_heads = cfg["num_attention_heads"]
    hd, eps = D // H_heads, cfg.get("rms_norm_eps", 1e-5)  # transformers' OlmoeConfig default
    tok = AutoTokenizer.from_pretrained(MODEL)
    seqs = calibration_ids(tok, a.nseq, a.seqlen)
    W = Weights(MODEL)
    emb = W("model.embed_tokens.weight", "cpu")
    X = [emb[torch.tensor(s)].half() for s in seqs]  # residual stream per sequence, kept in host RAM
    del emb
    inv = 1.0 / (cfg["rope_theta"] ** (torch.arange(0, hd, 2, device="cuda").float() / hd))
    ang = torch.outer(torch.arange(a.seqlen, device="cuda").float(), inv)
    cos, sin = torch.cat([ang, ang], -1).cos().half(), torch.cat([ang, ang], -1).sin().half()
    out, t0 = {}, time.time()
    for l in range(L):
        p = f"model.layers.{l}."
        get = lambda n: W(p + n).half()  # noqa: E731, B023
        wq, wk, wv, wo = (get(f"self_attn.{n}_proj.weight") for n in "qkvo")
        qn, kn = get("self_attn.q_norm.weight"), get("self_attn.k_norm.weight")
        n1, n2, router = get("input_layernorm.weight"), get("post_attention_layernorm.weight"), get("mlp.gate.weight")
        gate = torch.stack([get(f"mlp.experts.{e}.gate_proj.weight") for e in range(E)])  # [E, I, D]
        up = torch.stack([get(f"mlp.experts.{e}.up_proj.weight") for e in range(E)])
        down = torch.stack([get(f"mlp.experts.{e}.down_proj.weight") for e in range(E)])  # [E, D, I]
        I = gate.shape[1]
        H_gu = torch.zeros(E, D, D, device="cuda")
        H_d = torch.zeros(E, I, I, device="cuda")
        for si in range(len(X)):
            x = X[si].cuda()
            S = x.shape[0]
            h = rms(x, n1, eps)
            q = rms(h @ wq.t(), qn, eps).view(S, H_heads, hd)
            kk = rms(h @ wk.t(), kn, eps).view(S, H_heads, hd)
            v = (h @ wv.t()).view(S, H_heads, hd)
            q, kk = rope(q, cos[:S, None], sin[:S, None]), rope(kk, cos[:S, None], sin[:S, None])
            att = F.scaled_dot_product_attention(q.transpose(0, 1), kk.transpose(0, 1), v.transpose(0, 1),
                                                 is_causal=True).transpose(0, 1).reshape(S, D)
            x = x + att @ wo.t()
            h2 = rms(x, n2, eps)
            w, idx = torch.topk(F.softmax((h2 @ router.t()).float(), -1), k, -1)
            moe = torch.zeros_like(x, dtype=torch.float32)
            for e in idx.unique().tolist():
                rows, slot = (idx == e).nonzero(as_tuple=True)
                xe = h2[rows]
                H_gu[e] += xe.float().t() @ xe.float()
                m = F.silu(xe @ gate[e].t()) * (xe @ up[e].t())
                H_d[e] += m.float().t() @ m.float()
                moe.index_add_(0, rows, (m @ down[e].t()).float() * w[rows, slot][:, None])
            X[si] = (x + moe.half()).cpu()
        del wq, wk, wv, wo
        # GPTQ, all experts of the layer at once (gate/up share the input Hessian)
        for name, Wm, Hm in (("gate", gate, H_gu), ("up", up, H_gu), ("down", down, H_d)):
            for e0 in range(0, E, 8):  # 8 experts per batch keeps the fp32 copies + Cholesky factors small
                Q, s, o = gptq_batched(Wm[e0:e0 + 8].float(), Hm[e0:e0 + 8].clone(), a.group)
                for j in range(Q.shape[0]):
                    key = f"{p}mlp.experts.{e0 + j}.{name}_proj"
                    out[key + ".qweight"] = pack_w4(Q[j].t().contiguous()).cpu()  # [K/8, N]
                    out[key + ".scales"] = s[j].cpu()
                    out[key + ".offsets"] = o[j].cpu()
                del Q, s, o
        del gate, up, down, H_gu, H_d
        torch.cuda.empty_cache()
        print(f"layer {l}: done ({time.time() - t0:.0f} s)", flush=True)
    dst = os.path.join(MODEL, f"carthage_experts_gptq_w4g{a.group}.safetensors")
    save_file(out, dst, metadata={"bits": "4", "group": str(a.group), "method": "gptq", "calibration":
                                  f"wikitext-2 train, {a.nseq} x {a.seqlen} tokens"})
    print("wrote", dst)


if __name__ == "__main__":
    main()
