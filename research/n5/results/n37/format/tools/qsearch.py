"""Prototype quantisers for the KAT format study (scratch, not repo code).

W [N, K] (nn.Linear layout); groups of `g` along K. Representation w = s * q + m, q in 0..2^b-1, s and m fp16
(the existing asymmetric kernel format). `imp` [K] or [N, K]: optional per-input importance (E[x^2]) for the
weighted error sum_k imp_k (w_k - w^_k)^2, which is the expected output-error energy for independent inputs.
"""
from typing import Optional, Tuple

import torch


def minmax(W: torch.Tensor, bits: int, g: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, K = W.shape
    nmax = 2 ** bits - 1
    Wg = W.float().view(N, K // g, g)
    mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    s = ((mx - mn) / nmax).clamp(min=1e-8).half().float().clamp(min=6e-8)
    m = mn.half().float()
    q = torch.clamp(torch.round((Wg - m) / s), 0, nmax)
    return q, s, m


def search(W: torch.Tensor, bits: int, g: int, imp: Optional[torch.Tensor] = None, nstep: int = 20,
           rmin: float = -1.0, rdelta: float = 0.1, iters: int = 1) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Error-minimising (scale, min) per group: a grid of inverse scales around the min-max one (llama.cpp's
    make_qkx2 shape), each followed by the weighted least-squares (s, m) for its codes; then `iters` refinement
    rounds (re-round, re-solve) on the best; s, m rounded to fp16 and the codes re-rounded against them."""
    N, K = W.shape
    nmax = 2 ** bits - 1
    Wg = W.float().view(N, K // g, g)
    if imp is None:
        a = torch.ones_like(Wg)
    else:
        a = (imp.float().view(1, K // g, g) if imp.dim() == 1 else imp.float().view(N, K // g, g)).expand_as(Wg)
        a = a + 1e-12
    mn, mx = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
    rng = (mx - mn).clamp(min=1e-12)
    A = a.sum(-1, keepdim=True)
    D = (a * Wg).sum(-1, keepdim=True)

    def solve(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        aq = a * q
        B = aq.sum(-1, keepdim=True)
        C = (aq * q).sum(-1, keepdim=True)
        E = (aq * Wg).sum(-1, keepdim=True)
        det = A * C - B * B
        ok = det > 1e-20 * (A * C).clamp(min=1e-30)
        s = torch.where(ok, (A * E - B * D) / torch.where(ok, det, torch.ones_like(det)), rng / nmax)
        m = torch.where(ok, (C * D - B * E) / torch.where(ok, det, torch.ones_like(det)), mn)
        err = (a * (s * q + m - Wg) ** 2).sum(-1, keepdim=True)
        return s, m, err

    # the min-max start (what the converter writes today) is a candidate, so the search is never worse in fp32
    s0 = rng / nmax
    best_q = torch.clamp(torch.round((Wg - mn) / s0), 0, nmax)
    best_s, best_m = s0, mn
    best_e = (a * (best_s * best_q + best_m - Wg) ** 2).sum(-1, keepdim=True)
    for i in range(nstep + 1):
        iscale = (rmin + rdelta * i + nmax) / rng
        q = torch.clamp(torch.round((Wg - mn) * iscale), 0, nmax)
        s, m, e = solve(q)
        better = (e < best_e) & (s > 0)
        best_e = torch.where(better, e, best_e)
        best_s, best_m = torch.where(better, s, best_s), torch.where(better, m, best_m)
        best_q = torch.where(better, q, best_q)
    for _ in range(iters):
        q = torch.clamp(torch.round((Wg - best_m) / best_s.clamp(min=1e-12)), 0, nmax)
        s, m, e = solve(q)
        better = (e < best_e) & (s > 0)
        best_e = torch.where(better, e, best_e)
        best_s, best_m = torch.where(better, s, best_s), torch.where(better, m, best_m)
    s = best_s.clamp(min=1e-8).half().float().clamp(min=6e-8)
    m = best_m.half().float()
    q = torch.clamp(torch.round((Wg - m) / s), 0, nmax)
    return q, s, m


def deq(q: torch.Tensor, s: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    N = q.shape[0]
    return (q * s + m).view(N, -1)


def w8sym(W: torch.Tensor, g: int) -> torch.Tensor:
    N, K = W.shape
    Wg = W.float().view(N, K // g, g)
    s = (Wg.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-8).half().float().clamp(min=6e-8)
    return (torch.clamp(torch.round(Wg / s), -127, 127) * s).view(N, K)
