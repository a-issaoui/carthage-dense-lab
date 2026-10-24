"""Deterministic calibration-only vector quantizer for the locked Stage-A grid."""
from __future__ import annotations

import math
import numpy as np
import torch

from .vector_format import VectorArtifact


SEED = 20261024
LLOYD_ITERS = 20
REFIT_ITERS = 4
FIT_VECTORS = 262_144
ASSIGN_BATCH = 4096


def _assign(x: torch.Tensor, weights: torch.Tensor, codebook: torch.Tensor,
            batch: int = ASSIGN_BATCH) -> tuple[torch.Tensor, float]:
    """Weighted nearest-centroid assignment without an [B,E,D] temporary."""
    if x.shape != weights.shape or x.ndim != 2 or codebook.shape[1] != x.shape[1]:
        raise ValueError("assignment geometry mismatch")
    result = torch.empty(x.shape[0], dtype=torch.long, device=x.device)
    total = 0.0
    ct = codebook.t().contiguous()
    c2t = codebook.square().t().contiguous()
    for lo in range(0, x.shape[0], batch):
        hi = min(x.shape[0], lo + batch)
        xb, wb = x[lo:hi], weights[lo:hi]
        dist = (wb * xb.square()).sum(1, keepdim=True)
        dist = dist + wb @ c2t - 2.0 * (wb * xb) @ ct
        values, labels = dist.min(1)
        result[lo:hi] = labels
        total += values.double().sum().item()
    return result, total


def _initial_metadata(W: torch.Tensor, group: int, affine: bool) -> tuple[torch.Tensor, torch.Tensor]:
    g = W.reshape(-1, group)
    if affine:
        lo, hi = g.amin(1), g.amax(1)
        scale = ((hi - lo) * 0.5).clamp(min=6e-8)
        offset = (hi + lo) * 0.5
    else:
        scale = g.abs().amax(1).clamp(min=6e-8)
        offset = torch.zeros_like(scale)
    return scale, offset


def _sample_normalized_vectors(W: torch.Tensor, hdiag: torch.Tensor, vector_dim: int,
                               group: int, affine: bool) -> tuple[torch.Tensor, torch.Tensor]:
    n, k = W.shape
    ng, vpg = k // group, group // vector_dim
    scale, offset = _initial_metadata(W, group, affine)
    vectors = ((W.reshape(-1, group) - offset[:, None]) / scale[:, None]).reshape(-1, vector_dim)
    total = vectors.shape[0]
    count = min(total, FIT_VECTORS)
    # Integer arithmetic yields unique, evenly spaced indices including both
    # ends without depending on floating-point linspace rounding.
    ids = torch.div(torch.arange(count, device=W.device, dtype=torch.int64) * total,
                    count, rounding_mode="floor")
    sampled = vectors[ids].contiguous()
    hbase = hdiag.reshape(ng, vpg, vector_dim).reshape(ng * vpg, vector_dim)
    sampled_w = hbase[ids.remainder(ng * vpg)].contiguous()
    return sampled, sampled_w


def fit_codebook(W: torch.Tensor, hdiag: torch.Tensor, vector_dim: int, entries: int,
                 group: int, affine: bool) -> tuple[torch.Tensor, list[float]]:
    x, weights = _sample_normalized_vectors(W, hdiag, vector_dim, group, affine)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    projection = torch.randn(vector_dim, generator=gen, dtype=torch.float32).to(W.device)
    projection /= projection.norm().clamp(min=1e-12)
    order = torch.argsort(x @ projection, stable=True)
    pick = torch.div((torch.arange(entries, device=W.device) * 2 + 1) * x.shape[0],
                     2 * entries, rounding_mode="floor").clamp(max=x.shape[0] - 1)
    codebook = x[order[pick]].clone()
    # CUDA scatter_add uses atomics and produced different FP16 codebooks across
    # otherwise identical runs.  Keep the expensive nearest-neighbour search on
    # GPU, but accumulate each centroid in fixed input order with NumPy float64.
    # This is an offline PTQ fitter; determinism is more important than shaving
    # milliseconds from calibration.
    x_cpu = x.float().cpu().numpy().astype(np.float64, copy=False)
    w_cpu = weights.float().cpu().numpy().astype(np.float64, copy=False)
    history: list[float] = []
    for _ in range(LLOYD_ITERS):
        labels, error = _assign(x, weights, codebook)
        history.append(error)
        labels_cpu = labels.cpu().numpy()
        old_cpu = codebook.float().cpu().numpy().astype(np.float64, copy=False)
        new_cpu = old_cpu.copy()
        for j in range(vector_dim):
            den = np.bincount(labels_cpu, weights=w_cpu[:, j], minlength=entries)
            num = np.bincount(labels_cpu, weights=w_cpu[:, j] * x_cpu[:, j], minlength=entries)
            used = den > 0
            new_cpu[used, j] = num[used] / den[used]
        codebook = torch.from_numpy(new_cpu.astype(np.float32)).to(W.device)
    # Runtime and serialized simulations consume the exact FP16 centroids.
    codebook = codebook.half().float()
    if not bool(torch.isfinite(codebook).all()):
        raise RuntimeError("non-finite fitted codebook")
    return codebook, history


def fit_artifact(W: torch.Tensor, hdiag: torch.Tensor, vector_dim: int, entries: int,
                 scheme: str, row_group_batch: int = 256) -> tuple[VectorArtifact, dict]:
    if W.ndim != 2 or hdiag.shape != (W.shape[1],) or not W.is_cuda or not hdiag.is_cuda:
        raise ValueError("W and hdiag must be CUDA tensors with matching K")
    group = 64 if scheme == "sym_g64" else 128
    affine = scheme == "affine_g128"
    if scheme not in ("sym_g64", "sym_g128", "affine_g128"):
        raise ValueError("unknown scheme")
    n, k = map(int, W.shape)
    if k % group or group % vector_dim:
        raise ValueError("invalid fit geometry")
    codebook, history = fit_codebook(W, hdiag, vector_dim, entries, group, affine)
    cb = codebook
    ng, vpg = k // group, group // vector_dim
    groups = W.float().reshape(n * ng, group)
    hbase = hdiag.float().reshape(ng, group)
    out_idx = torch.empty((n * ng, vpg), dtype=torch.uint8, device="cpu")
    out_sc = torch.empty(n * ng, dtype=torch.float16, device="cpu")
    out_of = torch.empty(n * ng, dtype=torch.float16, device="cpu") if affine else None
    calibration_sse = 0.0

    for lo in range(0, n * ng, row_group_batch):
        hi = min(n * ng, lo + row_group_batch)
        g = groups[lo:hi]
        gids = torch.arange(lo, hi, device=W.device).remainder(ng)
        hw = hbase[gids]
        if affine:
            low, high = g.amin(1), g.amax(1)
            scale = ((high - low) * 0.5).clamp(min=6e-8)
            offset = (high + low) * 0.5
        else:
            scale = g.abs().amax(1).clamp(min=6e-8)
            offset = torch.zeros_like(scale)

        labels = None
        for _ in range(REFIT_ITERS):
            normalized = ((g - offset[:, None]) / scale[:, None]).reshape(-1, vector_dim)
            labels, _ = _assign(normalized, hw.reshape(-1, vector_dim), cb)
            levels = cb[labels].reshape(-1, group)
            if affine:
                a = (hw * levels.square()).sum(1)
                b = (hw * levels).sum(1)
                c = hw.sum(1)
                d = (hw * levels * g).sum(1)
                e = (hw * g).sum(1)
                den = a * c - b.square()
                ns = (d * c - e * b) / den.clamp(min=1e-20)
                no = (a * e - b * d) / den.clamp(min=1e-20)
                valid = torch.isfinite(ns) & torch.isfinite(no) & (ns > 5.96e-8) & (den > 1e-20)
                scale = torch.where(valid, ns, scale)
                offset = torch.where(valid, no, offset)
            else:
                den = (hw * levels.square()).sum(1)
                ns = (hw * levels * g).sum(1) / den.clamp(min=1e-20)
                scale = torch.where(torch.isfinite(ns) & (ns > 5.96e-8), ns, scale)

        # Round metadata before final assignment and error measurement.
        scale = scale.clamp(min=6e-8).half().float()
        offset = offset.half().float() if affine else offset
        normalized = ((g - offset[:, None]) / scale[:, None]).reshape(-1, vector_dim)
        labels, _ = _assign(normalized, hw.reshape(-1, vector_dim), cb)
        levels = cb[labels].reshape(-1, group)
        reconstructed = levels * scale[:, None] + offset[:, None]
        calibration_sse += (hw * (reconstructed - g).square()).double().sum().item()
        out_idx[lo:hi] = labels.reshape(hi - lo, vpg).to(torch.uint8).cpu()
        out_sc[lo:hi] = scale.half().cpu()
        if out_of is not None:
            out_of[lo:hi] = offset.half().cpu()

    artifact = VectorArtifact(
        out_idx.reshape(n, ng * vpg).numpy(),
        cb.half().cpu().numpy(),
        out_sc.reshape(n, ng).numpy(),
        None if out_of is None else out_of.reshape(n, ng).numpy(),
        group,
        scheme,
    )
    artifact.validate()
    return artifact, {
        "calibration_weighted_sse": calibration_sse,
        "lloyd_error_first": history[0],
        "lloyd_error_last": history[-1],
        "lloyd_monotonic": all(b <= a * (1.0 + 1e-6) for a, b in zip(history, history[1:])),
        "fit_vectors": min(n * (k // vector_dim), FIT_VECTORS),
        "seed": SEED,
        "lloyd_iterations": LLOYD_ITERS,
        "refit_iterations": REFIT_ITERS,
    }
