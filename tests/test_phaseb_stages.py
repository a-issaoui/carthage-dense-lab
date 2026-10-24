import os
import tempfile

import numpy as np
import torch

from w3c import asym_format as A
from w3c import quant as Q
from w3c.phaseb_quality import SHRINK, SHIFT, calibrated_diag, local_gptq, mixed_blocks


def scalar_code(words: np.ndarray, n: int, c: int, kk: int, col: int) -> int:
    """Independent scalar statement of the on-disk bit layout."""
    j, b = divmod(kk, 4)
    lo = (int(words[c * 6 + j // 4, col]) >> (8 * b + 2 * (j % 4))) & 3
    hi = (int(words[c * 6 + 4 + j // 8, col]) >> (8 * b + j % 8)) & 1
    return lo | (hi << 2)


def test_every_packed_code_matches_independent_scalar_decoder():
    g = torch.Generator().manual_seed(123)
    codes = torch.randint(0, 8, (13, 192), dtype=torch.uint8, generator=g)
    words = A.pack_codes(codes)
    for col in range(codes.shape[0]):
        for k in range(codes.shape[1]):
            assert scalar_code(words, codes.shape[0], k // 64, k % 64, col) == int(codes[col, k])


def test_rtn_matches_independent_numpy_reference_after_fp16_metadata_roundtrip():
    rng = np.random.default_rng(5)
    w = (rng.standard_normal((5, 128)) * 0.17).astype(np.float32)
    # Exact half-way and constant-group cases exercise rounding and minimum scale.
    w[0, :8] = np.array([-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 1], np.float32)
    w[1, 64:] = np.float32(0.03125)
    got = A.quantize_rtn(torch.from_numpy(w))
    q = np.empty_like(w, dtype=np.uint8)
    scales = np.empty((2, 5), dtype=np.float16)
    offsets = np.empty((2, 5), dtype=np.float16)
    for n in range(5):
        for c in range(2):
            v = w[n, c * 64:(c + 1) * 64]
            off = np.float32(np.float16(v.min()))
            scale = np.float32(np.float16(max(np.float32((v.max() - v.min()) / 7.0), np.float32(1e-8))))
            scale = max(scale, np.float32(6e-8))
            q[n, c * 64:(c + 1) * 64] = np.clip(np.rint((v - off) / scale), 0, 7).astype(np.uint8)
            scales[c, n] = np.float16(scale)
            offsets[c, n] = np.float16(off)
    assert np.array_equal(got.codes.numpy(), q)
    assert np.array_equal(got.scales.numpy().view(np.uint16), scales.view(np.uint16))
    assert np.array_equal(got.offsets.numpy().view(np.uint16), offsets.view(np.uint16))


def test_serialized_group_formula_equals_dequantized_matrix_product():
    gen = torch.Generator().manual_seed(11)
    w = torch.randn(7, 128, generator=gen) * 0.12
    art = A.quantize_rtn(w)
    qx = torch.randint(-127, 128, (3, 128), generator=gen, dtype=torch.int32)
    xs = torch.rand(3, 2, generator=gen) * 0.02 + 1e-4
    xhat = (qx.reshape(3, 2, 64).float() * xs.unsqueeze(-1)).reshape(3, 128)
    dense = xhat @ art.dequantize().t()
    grouped = torch.zeros_like(dense)
    codes = art.codes.float().reshape(7, 2, 64)
    for m in range(3):
        for n in range(7):
            for c in range(2):
                dot = (qx[m, c * 64:(c + 1) * 64] * codes[n, c]).sum()
                asum = qx[m, c * 64:(c + 1) * 64].sum()
                grouped[m, n] += xs[m, c] * (art.scales[c, n].float() * dot +
                                               art.offsets[c, n].float() * asum)
    assert torch.allclose(grouped, dense, atol=2e-6, rtol=2e-6)


def test_hadamard_matches_independent_butterfly_and_is_involutory():
    x = torch.randn(9, 192, generator=torch.Generator().manual_seed(9))
    butterfly = x.reshape(9, 3, 64).clone()
    for h in (1, 2, 4, 8, 16, 32):
        old = butterfly.clone()
        for i in range(64):
            if not i & h:
                butterfly[:, :, i] = old[:, :, i] + old[:, :, i + h]
                butterfly[:, :, i + h] = old[:, :, i] - old[:, :, i + h]
    butterfly *= 0.125
    dense = Q.rotate(x).reshape_as(butterfly)
    assert torch.allclose(dense, butterfly, atol=2e-6, rtol=2e-6)
    assert torch.allclose(Q.rotate(Q.rotate(x)), x, atol=2e-6, rtol=2e-6)


def test_calibrated_grid_really_selects_argmin_for_every_group():
    gen = torch.Generator().manual_seed(22)
    w = torch.randn(4, 128, generator=gen) * 0.09
    ex2 = torch.rand(128, generator=gen) * 2 + 0.01
    got = calibrated_diag(w, ex2)
    wg = w.reshape(4, 2, 64)
    for n in range(4):
        for c in range(2):
            v, ew = wg[n, c], ex2[c * 64:(c + 1) * 64]
            lo, hi = v.min(), v.max()
            span, mid = (hi - lo).clamp_min(1e-8), (hi + lo) * 0.5
            candidates = []
            for shrink in SHRINK:
                for shift in SHIFT:
                    off = (mid + shift * span - 0.5 * shrink * span).half().float()
                    scale = (shrink * span / 7).clamp_min(1e-8).half().float().clamp_min(6e-8)
                    q = torch.round((v - off) / scale).clamp(0, 7).to(torch.uint8)
                    err = (((q.float() * scale + off) - v).square() * ew).sum().item()
                    candidates.append((err, q, scale.half(), off.half()))
            _, q, scale, off = min(candidates, key=lambda z: z[0])
            assert torch.equal(got.codes[n, c * 64:(c + 1) * 64], q)
            assert got.scales[c, n].view(torch.uint16) == scale.view(torch.uint16)
            assert got.offsets[c, n].view(torch.uint16) == off.view(torch.uint16)


def _numpy_local_gptq(w, h, base, damp):
    n, k = w.shape
    codes = np.empty((n, k), np.uint8)
    scales = base.scales.numpy().astype(np.float32)
    offsets = base.offsets.numpy().astype(np.float32)
    for c in range(k // 64):
        sl = slice(c * 64, (c + 1) * 64)
        hg = h[sl, sl].astype(np.float32).copy()
        diag_mean = max(float(np.diag(hg).mean()), 1e-8)
        hg[np.diag_indices(64)] += np.float32(damp * diag_mean)
        upper = np.linalg.cholesky(np.linalg.inv(hg)).T
        work = w[:, sl].astype(np.float32).copy()
        s, o = scales[c], offsets[c]
        for i in range(64):
            qi = np.clip(np.rint((work[:, i] - o) / s), 0, 7)
            codes[:, c * 64 + i] = qi.astype(np.uint8)
            deq = qi * s + o
            err = (work[:, i] - deq) / upper[i, i]
            work[:, i:] -= err[:, None] * upper[i, i:][None, :]
    return codes


def test_local_gptq_matches_independent_numpy_replay():
    rng = np.random.default_rng(33)
    w = (rng.standard_normal((3, 64)) * 0.08).astype(np.float32)
    a = rng.standard_normal((64, 64)).astype(np.float64)
    h = (a.T @ a / 64 + np.eye(64) * 0.2).astype(np.float64)
    base = A.quantize_rtn(torch.from_numpy(w))
    got = local_gptq(torch.from_numpy(w), torch.from_numpy(h), base, damp=0.01)
    ref = _numpy_local_gptq(w, h, base, 0.01)
    # LAPACK implementations can disagree only for values exactly on a rounding
    # boundary; this seeded known-answer has no such ties and should be exact.
    assert np.array_equal(got.codes.numpy(), ref)
    assert torch.equal(got.scales, base.scales)
    assert torch.equal(got.offsets, base.offsets)


def test_mixed_block_budget_and_topk_selection_are_exact():
    gen = torch.Generator().manual_seed(44)
    w = torch.randn(8, 128, generator=gen)
    w3 = w + torch.randn(w.shape, generator=gen) * 0.2
    w4 = w + torch.randn(w.shape, generator=gen) * 0.05
    ex2 = torch.rand(128, generator=gen) + 0.1
    out, meta = mixed_blocks(w, w3, w4, ex2, max_bpw=3.75)
    blocks = 8 * 2
    expected_bytes = blocks * 28 + (blocks + 7) // 8 + 64 + meta["w4_blocks"] * 8
    assert meta["serialized_bytes_calculated"] == expected_bytes
    assert meta["bpw"] == 8 * expected_bytes / w.numel()
    gain = (((w3 - w).square() - (w4 - w).square()) * ex2).reshape(8, 2, 64).sum(-1)
    chosen = torch.topk(gain.flatten(), meta["w4_blocks"]).indices
    expected = w3.reshape(8, 2, 64).clone()
    expected.reshape(-1, 64)[chosen] = w4.reshape(-1, 64)[chosen]
    assert torch.equal(out, expected.reshape_as(out))


def test_header_and_payload_accounting_equal_physical_file_size():
    art = A.quantize_rtn(torch.randn(3, 128, generator=torch.Generator().manual_seed(55)))
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "x.w3a")
        meta = A.write(path, art)
        assert os.path.getsize(path) == A.HEADER.size + art.payload_bytes()
        assert meta["serialized_bytes"] == os.path.getsize(path)
        assert meta["serialized_bpw"] == 8 * os.path.getsize(path) / art.codes.numel()
