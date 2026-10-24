from __future__ import annotations

import torch

from research.admmq.admmq import fit_grid, hessian_objective, project_fixed, quantize


def test_grid_fp16_roundtrip_and_fixed_projection():
    torch.manual_seed(7)
    weight = torch.randn(5, 128)
    grid = fit_grid(weight, bits=3, group=64, mse_steps=8)
    assert grid.codes.dtype == torch.uint8
    assert grid.scales.dtype == grid.offsets.dtype == torch.float16
    assert grid.codes.shape == weight.shape
    assert grid.scales.shape == (2, 5)
    replay = project_fixed(grid.dequantize(), grid.scales, grid.offsets, bits=3)
    assert torch.equal(grid.codes, replay.codes)
    assert torch.equal(grid.scales, replay.scales)
    assert torch.equal(grid.offsets, replay.offsets)


def test_admm_identity_hessian_is_finite_and_deterministic():
    torch.manual_seed(11)
    weight = torch.randn(4, 64)
    hessian = torch.eye(64)
    first, history = quantize(weight, hessian, iterations=8, gamma=1.2,
                              mse_steps=4, refresh_iteration=3, trace_every=1)
    second, second_history = quantize(weight, hessian, iterations=8, gamma=1.2,
                                      mse_steps=4, refresh_iteration=3, trace_every=1)
    assert torch.equal(first.codes, second.codes)
    assert torch.equal(first.scales, second.scales)
    assert torch.equal(first.offsets, second.offsets)
    assert history == second_history
    assert all(row["finite"] for row in history)
    assert hessian_objective(weight, first.dequantize(), hessian) >= 0


def test_invalid_shapes_are_rejected():
    with torch.no_grad():
        try:
            quantize(torch.zeros(2, 63), torch.eye(63), iterations=1)
        except ValueError as error:
            assert "dimensions" in str(error)
        else:
            raise AssertionError("invalid group shape was accepted")

