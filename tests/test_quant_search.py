"""The error-minimising W4 quantiser (runtime.qlinear.quantize_weight(search=True), N5 KAT format study): CPU only.

The format is unchanged (asymmetric W4: q in 0..15, fp16 scale and offset per group, the kernels' layout); only the
choice of each group's (scale, offset) differs. The contract tested here:
  - search=False is the existing min-max quantiser, byte for byte;
  - per group, the importance-weighted squared error of the stored (fp16) parameters is never above the min-max one;
  - the importance moves the error to the channels that matter (imp = E[x_k^2]: the output-error energy);
  - the codes are the rounding of the weight against the stored fp16 scale and offset, as the min-max path writes.
"""
from typing import Optional

import pytest
import torch

from runtime.qlinear import dequantize_weight, quantize_weight


def weights(n: int = 96, k: int = 512, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g) * 0.02
    w[torch.rand(n, k, generator=g) < 0.002] *= 12.0  # outliers: where min-max wastes most of the range
    return w


def group_err(W: torch.Tensor, deq: torch.Tensor, group: int, imp: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per (output row, group) weighted squared error. deq: [K, N] as dequantize_weight returns it."""
    N, K = W.shape
    a = torch.ones(K) if imp is None else imp
    e = (deq.t() - W.float()) ** 2 * a
    return e.view(N, K // group, group).sum(-1)


def minmax_reference(W: torch.Tensor, group: int):
    """The min-max quantiser as written before the search existed (runtime/qlinear.py, bits 4, CLIP_SEARCH off)."""
    N, K = W.shape
    Wg = W.float().t().contiguous().view(K // group, group, N)
    wmin, wmax = Wg.amin(1, keepdim=True), Wg.amax(1, keepdim=True)
    scale = ((wmax - wmin) / 15.0).clamp(min=1e-8).half().float().clamp(min=6e-8)
    off = wmin.half().float()
    q = torch.clamp(torch.round((Wg - off) / scale), 0, 15).view(K, N)
    return q, scale.view(K // group, N).half(), off.view(K // group, N).half()


@pytest.mark.parametrize("group", [64, 128])
def test_search_off_is_the_minmax_quantiser(group):
    W = weights()
    qw, sc, off = quantize_weight(W, 4, group)
    _, sc_ref, off_ref = minmax_reference(W, group)
    assert off is not None and torch.equal(sc, sc_ref) and torch.equal(off, off_ref)
    assert torch.equal(quantize_weight(W, 4, group, search=False)[0], qw)


@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("weighted", [False, True])
def test_search_is_never_worse_per_group(group, weighted):
    W = weights(seed=1)
    imp = torch.rand(W.shape[1], generator=torch.Generator().manual_seed(2)) ** 4 * 10 if weighted else None
    base = group_err(W, dequantize_weight(*quantize_weight(W, 4, group), 4, group), group, imp)
    got = group_err(W, dequantize_weight(*quantize_weight(W, 4, group, imp=imp, search=True), 4, group), group, imp)
    assert base is not None and got is not None
    assert bool((got <= base * (1 + 1e-6) + 1e-30).all())
    assert float(got.sum()) < 0.95 * float(base.sum())  # and better overall on outlier-bearing weights


def test_importance_moves_the_error_to_the_channels_that_matter():
    W = weights(seed=3)
    K = W.shape[1]
    imp = torch.full((K,), 1e-3)
    imp[::7] = 1.0  # a few channels carry the input energy
    plain = dequantize_weight(*quantize_weight(W, 4, 128, search=True), 4, 128)
    weighted = dequantize_weight(*quantize_weight(W, 4, 128, imp=imp, search=True), 4, 128)
    e_plain = float(((plain.t() - W) ** 2 * imp).sum())
    e_weighted = float(((weighted.t() - W) ** 2 * imp).sum())
    assert e_weighted < 0.9 * e_plain


def test_codes_round_against_the_stored_parameters():
    W = weights(seed=4)
    qw, sc, off = quantize_weight(W, 4, 128, imp=torch.rand(W.shape[1]) + 0.1, search=True)
    assert off is not None
    from runtime.qlinear import unpack_w4
    q = unpack_w4(qw).float()
    K, N = q.shape
    s = sc.float().repeat_interleave(128, 0)
    m = off.float().repeat_interleave(128, 0)
    want = torch.clamp(torch.round((W.float().t() - m) / s), 0, 15)
    assert torch.equal(q, want)
    assert sc.dtype == torch.float16 and off.dtype == torch.float16 and sc.shape == (K // 128, N)
    assert bool((sc.float() > 0).all())


def test_search_is_deterministic_and_row_chunk_independent():
    W = weights(n=64, seed=5)
    imp = torch.rand(W.shape[1]) + 0.01
    a = quantize_weight(W, 4, 128, imp=imp, search=True)
    b = quantize_weight(W, 4, 128, imp=imp, search=True)
    top = quantize_weight(W[:32], 4, 128, imp=imp, search=True)
    for x, y, t in zip(a, b, top, strict=True):
        assert x is not None and y is not None and t is not None
        assert torch.equal(x, y) and torch.equal(x[:, :32], t)


def test_degenerate_groups():
    W = torch.zeros(8, 128)
    W[1] = 0.5                      # a constant group
    W[2, 3] = 1.0                   # a single non-zero
    imp = torch.zeros(128)          # no input energy at all: falls back to the unweighted error
    for i in (None, imp):
        qw, sc, off = quantize_weight(W, 4, 128, imp=i, search=True)
        deq = dequantize_weight(qw, sc, off, 4, 128).t()
        assert bool(torch.isfinite(deq).all()) and float((deq - W).abs().max()) < 1e-3


def test_rejects_search_and_importance_where_they_do_not_apply():
    W = weights()
    with pytest.raises(ValueError):
        quantize_weight(W, 8, 128, search=True)
    with pytest.raises(ValueError):
        quantize_weight(W, 4, 128, imp=torch.ones(W.shape[1]))  # an importance without the search: refused
    with pytest.raises(ValueError):
        quantize_weight(W, 4, 128, imp=torch.ones(7), search=True)
    with pytest.raises(ValueError):
        quantize_weight(W, 4, 128, imp=-torch.ones(W.shape[1]), search=True)


def test_sparse_importance_is_never_worse_under_the_true_objective():
    """Codex r1: a floor added to the importance changed the objective the guard measured; with importance on three
    channels only, every group's true weighted error must still be at most the min-max one."""
    for seed in (1172, 3, 9):
        W = weights(seed=seed)
        imp = torch.zeros(W.shape[1])
        imp[[3, 22, 38, 200]] = torch.tensor([1.0, 0.5, 2.0, 0.1])
        base = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64), 4, 64), 64, imp)
        got = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64, imp=imp, search=True), 4, 64), 64, imp)
        assert bool((got <= base).all()), seed


def test_one_hot_importance_still_improves_that_input():
    """Codex r2: with the weight on one input per group the least-squares system is singular; the search keeps the
    candidate scale and fits the offset, so that input's error drops instead of falling back to min-max."""
    W = weights(seed=11)
    imp = torch.zeros(W.shape[1])
    imp[7::64] = 1.0
    base = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64), 4, 64), 64, imp)
    got = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64, imp=imp, search=True), 4, 64), 64, imp)
    assert bool((got <= base).all()) and float(got.sum()) < 0.5 * float(base.sum())


def test_weights_far_from_zero_and_rescaled_importance():
    """Codex r3: the moment sums cancelled for weights far from 0 (the search fell back to min-max); and a uniform
    rescaling of the importance must not change the result."""
    W = (100 + 0.1 * torch.randn(2048, 64, generator=torch.Generator().manual_seed(0)))[1281:1282]  # one group of 64
    base = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64), 4, 64), 64)
    got = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64, search=True), 4, 64), 64)
    assert float(got.sum()) < 0.8 * float(base.sum()), (float(got.sum()), float(base.sum()))
    W = torch.randn(8, 128, generator=torch.Generator().manual_seed(1)) * 0.02
    a = quantize_weight(W, 4, 128, imp=torch.ones(128), search=True)
    for k in (1e-35, 1e30):
        b = quantize_weight(W, 4, 128, imp=torch.full((128,), k), search=True)
        assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None)


def test_subnormal_scale_codes_match_the_stored_parameters():
    """Codex r4: a searched scale at fp16's floor was used as 6e-8 for the codes but stored as 2^-24."""
    g = torch.Generator().manual_seed(5)
    W = torch.randn(64, 128, generator=g) * 1e-7  # ranges near 15 x 2^-24: searched scales at the fp16 floor
    qw, sc, off = quantize_weight(W, 4, 128, search=True)
    _, sc0, off0 = quantize_weight(W, 4, 128)
    assert off is not None and off0 is not None
    from runtime.qlinear import unpack_w4
    s, m = sc.float().repeat_interleave(128, 0), off.float().repeat_interleave(128, 0)
    q = unpack_w4(qw).float()
    searched = ((sc != sc0) | (off != off0)).view(-1)
    assert bool((searched & (sc.float().view(-1) == 2.0 ** -24)).any())
    want = torch.clamp(torch.round((W.float().t() - m) / s), 0, 15)
    assert torch.equal(q[:, searched], want[:, searched])


def test_never_worse_at_the_fp16_scale_floor():
    """Codex r5: min-max writes codes against 6e-8 but stores 2^-24; the guard must compare the stored weights."""
    W = torch.randn(32, 128, generator=torch.Generator().manual_seed(3)) * 3e-8
    base = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64), 4, 64), 64)
    got = group_err(W, dequantize_weight(*quantize_weight(W, 4, 64, search=True), 4, 64), 64)
    assert bool((got <= base).all())


def test_integer_importance_is_read_as_its_values():
    """Codex r6: an int64 importance whose sum overflows must not read as all-zero."""
    W = weights(seed=12)
    imp = torch.zeros(W.shape[1], dtype=torch.int64)
    imp[[5, 300]] = 2 ** 62
    got = quantize_weight(W, 4, 128, imp=imp, search=True)
    want = quantize_weight(W, 4, 128, imp=imp.double(), search=True)
    assert all(torch.equal(x, y) for x, y in zip(got, want, strict=True) if x is not None and y is not None)
