"""Paper-derived ADMM-Q solver for Carthage's group-64 asymmetric W3 grid.

The paper formulates weights as [input, output].  Carthage stores nn.Linear
weights as [output, input], so public functions use the latter and transpose
only inside the solver.  This is not claimed to be the authors' unreleased
implementation: the update equations and published hyperparameters are
reproduced, while the quantization set is adapted to Carthage's group-64,
FP16-scale/offset wire format.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class Grid:
    codes: torch.Tensor       # uint8 [N,K]
    scales: torch.Tensor      # fp16 [K/group,N]
    offsets: torch.Tensor     # fp16 [K/group,N]

    def dequantize(self) -> torch.Tensor:
        n, k = self.codes.shape
        group = k // self.scales.shape[0]
        q = self.codes.float().reshape(n, k // group, group)
        s = self.scales.t().float().unsqueeze(-1)
        o = self.offsets.t().float().unsqueeze(-1)
        return (q * s + o).reshape(n, k)


def _validate(weight: torch.Tensor, hessian: torch.Tensor, group: int, bits: int) -> None:
    if weight.ndim != 2 or hessian.ndim != 2 or hessian.shape[0] != hessian.shape[1]:
        raise ValueError("weight must be [N,K] and Hessian [K,K]")
    if weight.shape[1] != hessian.shape[0] or weight.shape[1] % group:
        raise ValueError("weight/Hessian/group dimensions are inconsistent")
    if bits < 2 or bits > 8 or group <= 0:
        raise ValueError("unsupported bits or group")
    if not bool(torch.isfinite(weight).all()) or not bool(torch.isfinite(hessian).all()):
        raise ValueError("non-finite quantizer input")


@torch.no_grad()
def fit_grid(weight: torch.Tensor, bits: int = 3, group: int = 64,
             mse_steps: int = 100, min_shrink: float = 0.8) -> Grid:
    """Fit an asymmetric uniform grid and round-trip FP16 metadata.

    ``min_shrink=0.8`` and 100 candidates reproduce the grid-search range
    reported by ADMM-Q.  All comparisons use the values reconstructed from the
    FP16 metadata that the eventual CUDA kernel would read.
    """
    n, k = weight.shape
    if k % group or mse_steps < 1 or not 0 < min_shrink <= 1:
        raise ValueError("invalid group or MSE search")
    levels = (1 << bits) - 1
    values = weight.float().reshape(n, k // group, group)
    lo, hi = values.amin(-1), values.amax(-1)
    center, radius = (hi + lo) * 0.5, (hi - lo) * 0.5
    best_error = torch.full_like(lo, torch.inf)
    best_scale = torch.empty_like(lo)
    best_offset = torch.empty_like(lo)
    for shrink in torch.linspace(1.0, min_shrink, mse_steps, device=weight.device):
        low = center - radius * shrink
        high = center + radius * shrink
        scale = ((high - low) / levels).clamp_min(1e-8).half().float().clamp_min(6e-8)
        offset = low.half().float()
        code = torch.round((values - offset.unsqueeze(-1)) / scale.unsqueeze(-1)).clamp(0, levels)
        error = ((code * scale.unsqueeze(-1) + offset.unsqueeze(-1) - values) ** 2).sum(-1)
        take = error < best_error
        best_error = torch.where(take, error, best_error)
        best_scale = torch.where(take, scale, best_scale)
        best_offset = torch.where(take, offset, best_offset)
    codes = torch.round((values - best_offset.unsqueeze(-1)) / best_scale.unsqueeze(-1)).clamp(
        0, levels).to(torch.uint8).reshape(n, k)
    return Grid(codes, best_scale.t().half().contiguous(), best_offset.t().half().contiguous())


@torch.no_grad()
def project_fixed(weight: torch.Tensor, scales: torch.Tensor, offsets: torch.Tensor,
                  bits: int = 3) -> Grid:
    """Project [N,K] onto an existing FP16 group grid."""
    n, k = weight.shape
    groups = scales.shape[0]
    if scales.shape != offsets.shape or scales.shape[1] != n or k % groups:
        raise ValueError("grid metadata shape mismatch")
    group = k // groups
    levels = (1 << bits) - 1
    s = scales.t().float().unsqueeze(-1)
    o = offsets.t().float().unsqueeze(-1)
    code = torch.round((weight.float().reshape(n, groups, group) - o) / s).clamp(0, levels)
    return Grid(code.to(torch.uint8).reshape(n, k), scales, offsets)


def hessian_objective(reference: torch.Tensor, candidate: torch.Tensor,
                      hessian: torch.Tensor) -> float:
    """Return sum_n (candidate-reference)_n H (candidate-reference)_n^T."""
    error = candidate.float() - reference.float()
    return float((error @ hessian.float() * error).sum().item())


@torch.no_grad()
def quantize(weight: torch.Tensor, hessian: torch.Tensor, *, bits: int = 3,
             group: int = 64, iterations: int = 300, rho0: float = 0.1,
             gamma: float = 1.1, damp: float = 0.01, mse_steps: int = 100,
             min_shrink: float = 0.8, refresh_iteration: int | None = None,
             trace_every: int = 25,
             trace: Callable[[dict], None] | None = None) -> tuple[Grid, list[dict]]:
    """Run the ADMM updates and return an engine-compatible W3 grid.

    The implementation follows equations 7--10 and the published T=300,
    rho0=0.1, gamma=1.1 settings.  At most one grid refresh is attempted.  The
    pair-swap post-pass is deliberately excluded from this first screen because
    the paper's W3A16 ablation did not improve perplexity with it; this choice is
    recorded by the caller rather than silently presented as official ADMM-Q.
    """
    _validate(weight, hessian, group, bits)
    if iterations < 1 or rho0 <= 0 or gamma <= 1 or damp < 0:
        raise ValueError("invalid ADMM hyperparameters")
    device = weight.device
    h = hessian.float().clone()
    diagonal = h.diagonal()
    dead = diagonal <= 0
    if bool(dead.any()):
        h[dead, dead] = 1.0
        weight = weight.clone()
        weight[:, dead] = 0.0
    h.diagonal().add_(damp * h.diagonal().mean())
    sigma = h.diagonal().rsqrt()
    scaled_h = sigma[:, None] * h * sigma[None, :]
    scaled_h = (scaled_h + scaled_h.t()) * 0.5
    eigenvalues, eigenvectors = torch.linalg.eigh(scaled_h)
    eigenvalues.clamp_(min=0)
    # Paper orientation is [K,N].  W_hat is Sigma^-1 times original weights.
    original_t = weight.float().t().contiguous()
    scaled_reference = original_t / sigma[:, None]
    d_state = scaled_reference.clone()
    dual = torch.zeros_like(d_state)
    constant = scaled_h @ scaled_reference
    grid = fit_grid(weight, bits, group, mse_steps, min_shrink)
    history: list[dict] = []
    rho = float(rho0)
    refreshed = False

    def record(iteration: int, continuous: torch.Tensor, discrete: torch.Tensor) -> None:
        primal = float(torch.linalg.vector_norm(continuous - discrete).item())
        represented = (sigma[:, None] * discrete).t().contiguous()
        row = {
            "iteration": iteration,
            "rho": rho,
            "primal_norm": primal,
            "hessian_objective": hessian_objective(weight, represented, hessian),
            "finite": bool(torch.isfinite(continuous).all() and torch.isfinite(discrete).all()),
            "refreshed": refreshed,
        }
        if not row["finite"]:
            raise RuntimeError(f"non-finite ADMM state at iteration {iteration}")
        history.append(row)
        if trace is not None:
            trace(row)

    continuous = scaled_reference
    for iteration in range(iterations):
        rhs = constant + rho * d_state - dual
        spectral = eigenvectors.t() @ rhs
        continuous = eigenvectors @ (spectral / (eigenvalues + rho)[:, None])
        target = continuous + dual / rho
        original_target = (sigma[:, None] * target).t().contiguous()
        old_grid = project_fixed(original_target, grid.scales, grid.offsets, bits)
        new_discrete = old_grid.dequantize().t() / sigma[:, None]
        if refresh_iteration is not None and iteration == refresh_iteration and not refreshed:
            candidate_grid = fit_grid(original_target, bits, group, mse_steps, min_shrink)
            candidate_discrete = candidate_grid.dequantize().t() / sigma[:, None]
            old_distance = torch.linalg.vector_norm(new_discrete - target)
            new_distance = torch.linalg.vector_norm(candidate_discrete - target)
            if bool(new_distance <= old_distance):
                dual.add_(rho * (new_discrete - candidate_discrete))
                grid = candidate_grid
                new_discrete = candidate_discrete
                refreshed = True
        dual.add_(rho * (continuous - new_discrete))
        d_state = new_discrete
        if iteration == 0 or (iteration + 1) % trace_every == 0 or iteration + 1 == iterations:
            record(iteration + 1, continuous, d_state)
        rho *= gamma

    represented = (sigma[:, None] * d_state).t().contiguous()
    final = project_fixed(represented, grid.scales, grid.offsets, bits)
    if not torch.equal(final.codes, grid.codes):
        # ``grid.codes`` corresponds to the last target, while ``d_state`` is the
        # authoritative ADMM state.  Replace codes but retain its accepted grid.
        grid = final
    return grid, history

