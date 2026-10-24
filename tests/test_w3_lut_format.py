import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/w3/w3c"))
sys.path.insert(0, str(ROOT / "scripts"))
from lut_format import (  # noqa: E402
    fit_empirical_codebook,
    gaussian_codebook,
    gptq_affine_lut,
    quantize_affine_lut,
    read,
    write,
)


def test_gaussian_and_empirical_codebooks_are_deterministic_int8():
    gaussian = gaussian_codebook()
    assert gaussian.dtype == np.int8
    assert gaussian.tolist() == gaussian_codebook().tolist()
    assert gaussian[0] == -127 and gaussian[-1] == 127
    assert np.all(gaussian[1:] > gaussian[:-1])

    rng = np.random.default_rng(20261020)
    samples = rng.standard_normal(20000).astype(np.float32)
    first = fit_empirical_codebook(samples)
    second = fit_empirical_codebook(samples.copy())
    assert np.array_equal(first, second)
    assert np.all(first[1:] > first[:-1])


def test_lut_quantizer_serialized_roundtrip_is_exact_and_deterministic(tmp_path):
    gen = torch.Generator().manual_seed(17)
    W = torch.randn((11, 128), generator=gen) * 0.2
    hdiag = torch.rand((128,), generator=gen) + 0.01
    artifact = quantize_affine_lut(W, gaussian_codebook(), hdiag)
    p1, p2 = tmp_path / "one.w3lut", tmp_path / "two.w3lut"
    m1, m2 = write(p1, artifact), write(p2, artifact)
    assert p1.read_bytes() == p2.read_bytes()
    assert m1["sha256"] == m2["sha256"]
    loaded = read(p1)
    assert torch.equal(artifact.codes, loaded.codes)
    assert torch.equal(artifact.scales, loaded.scales)
    assert torch.equal(artifact.offsets, loaded.offsets)
    assert np.array_equal(artifact.codebook, loaded.codebook)
    assert torch.equal(artifact.dequantize(), loaded.dequantize())
    assert loaded.serialized_bpw() > 3.5  # fixed header is explicitly charged
    assert loaded.serialized_bpw() < 3.96  # tiny fixture; large tensors approach 3.5


def test_lut_quantizer_handles_constant_groups_and_validates_sums():
    W = torch.empty((4, 128))
    W[0].zero_()
    W[1].fill_(1e-7)
    W[2, :64].fill_(-2.0)
    W[2, 64:].fill_(3.0)
    W[3] = torch.linspace(-1, 1, 128)
    artifact = quantize_affine_lut(W, gaussian_codebook(), torch.ones(128))
    artifact.validate()
    assert torch.isfinite(artifact.dequantize()).all()
    assert torch.allclose(artifact.dequantize()[:3], W[:3], atol=2e-3, rtol=0)


def test_activation_diagonal_weighting_changes_a_sensitive_fit():
    W = torch.zeros((1, 64))
    W[0, :63] = torch.linspace(-1, 1, 63)
    W[0, 63] = 8.0
    uniform = quantize_affine_lut(W, gaussian_codebook(), torch.ones(64))
    weighted_h = torch.ones(64)
    weighted_h[:63] = 100.0
    weighted = quantize_affine_lut(W, gaussian_codebook(), weighted_h)
    err_uniform = ((uniform.dequantize() - W).square() * weighted_h).sum()
    err_weighted = ((weighted.dequantize() - W).square() * weighted_h).sum()
    assert err_weighted < err_uniform


def test_full_hessian_lut_gptq_is_deterministic_and_serializable(tmp_path):
    gen = torch.Generator().manual_seed(31)
    W = torch.randn((9, 128), generator=gen) * 0.1
    X = torch.randn((256, 128), generator=gen)
    H = X.t() @ X / X.shape[0]
    first = gptq_affine_lut(W, H, gaussian_codebook(), act_order=True, block=128, iterations=3)
    second = gptq_affine_lut(W, H, gaussian_codebook(), act_order=True, block=128, iterations=3)
    assert torch.equal(first.codes, second.codes)
    assert torch.equal(first.scales, second.scales)
    assert torch.equal(first.offsets, second.offsets)
    path = tmp_path / "gptq.w3lut"
    write(path, first)
    loaded = read(path)
    assert torch.equal(first.dequantize(), loaded.dequantize())
