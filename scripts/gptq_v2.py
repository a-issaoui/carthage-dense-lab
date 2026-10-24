"""GPTQ column algorithm, step 5.2d variant: any bit width (asymmetric, codes 0..2^bits-1, w = s * q + off), optional
act-order with STATIC groups (group parameters fixed from the weights before any update, so the stored per-group
format is unchanged and act-order costs nothing at inference), optional MSE group range (per group, the [lo, hi]
shrink from a small grid that minimises the rounding error; the engine's CLIP_SEARCH idea applied inside GPTQ).

With bits=4, act_order=False, mse=False it is scripts/gptq_olmoe.py's gptq_batched for one matrix (same arithmetic).
"""
import torch

from gptq_olmoe import _inv_chol_upper


def _group_params(g: torch.Tensor, L: int, mse: bool):
    """g [N, group] -> (s, o) [N] fp16-rounded, as the kernel reads them."""
    lo, hi = g.amin(-1), g.amax(-1)
    if mse:
        best = None
        for r in (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79):
            c, h = (hi + lo) / 2, (hi - lo) / 2 * r
            l2, h2 = c - h, c + h
            s = ((h2 - l2) / L).clamp(min=1e-8).half().float().clamp(min=6e-8)
            o = l2.half().float()
            err = ((torch.clamp(torch.round((g - o[:, None]) / s[:, None]), 0, L) * s[:, None] + o[:, None] - g) ** 2
                   ).sum(-1)
            if best is None:
                best, bs, bo = err, s, o
            else:
                m = err < best
                best, bs, bo = torch.where(m, err, best), torch.where(m, s, bs), torch.where(m, o, bo)
        return bs, bo
    s = ((hi - lo) / L).clamp(min=1e-8).half().float().clamp(min=6e-8)
    return s, lo.half().float()


@torch.no_grad()
def gptq(W: torch.Tensor, H: torch.Tensor, group: int, bits: int = 4, act_order: bool = False, mse: bool = False,
         block: int = 128, damp: float = 0.01, name: str = ""):
    """W [N, K] fp32, H [K, K] fp32 (consumed) -> (q [N, K] uint8 in 0..2^bits-1, scales / offsets [K/group, N] fp16)."""
    N, K = W.shape
    L = 2 ** bits - 1
    assert block % group == 0 and K % block == 0
    W = W.clone()
    diag = torch.diagonal(H)
    dead = diag == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    scales = torch.zeros(K // group, N, device=W.device)
    offsets = torch.zeros(K // group, N, device=W.device)
    if act_order:  # static groups: parameters from the untouched weights
        for g0 in range(0, K, group):
            scales[g0 // group], offsets[g0 // group] = _group_params(W[:, g0:g0 + group], L, mse)
        perm = torch.argsort(torch.diagonal(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    else:
        perm = torch.arange(K, device=W.device)
    dmean = torch.diagonal(H).mean()
    H.diagonal().add_(damp * dmean)
    Hinv = _inv_chol_upper(H, damp * dmean.item(), name)
    Q = torch.zeros(N, K, dtype=torch.uint8, device=W.device)
    for i1 in range(0, K, block):
        i2 = i1 + block
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(block):
            col = i1 + i
            gi = int(perm[col]) // group
            if not act_order and col % group == 0:  # group parameters from the error-updated weights
                scales[gi], offsets[gi] = _group_params(W1[:, i:i + group], L, mse)
            s, o = scales[gi], offsets[gi]
            w = W1[:, i]
            q = torch.clamp(torch.round((w - o) / s), 0, L)
            Q[:, col] = q.to(torch.uint8)
            err = (w - (q * s + o)) / Hi[i, i]
            W1[:, i:] -= err[:, None] * Hi[i, i:][None, :]
            Err[:, i] = err
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    if act_order:
        Qo = torch.empty_like(Q)
        Qo[:, perm] = Q
        Q = Qo
    return Q, scales.half(), offsets.half()
