import os
import tempfile

import torch

from w3c.asym_format import read, quantize_rtn, write


def test_roundtrip_is_deterministic_and_exact():
    g = torch.Generator().manual_seed(7)
    W = torch.randn(11, 128, generator=g) * 0.07
    a = quantize_rtn(W)
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = os.path.join(d, "a.w3a"), os.path.join(d, "b.w3a")
        m1, m2 = write(p1, a), write(p2, a)
        assert open(p1, "rb").read() == open(p2, "rb").read()
        assert m1["sha256"] == m2["sha256"]
        b = read(p1)
    assert torch.equal(a.codes, b.codes)
    assert torch.equal(a.scales, b.scales)
    assert torch.equal(a.offsets, b.offsets)
    assert torch.equal(a.dequantize(), b.dequantize())
    assert a.payload_bpw() == 3.5


def test_all_codes_pack_across_word_boundaries():
    codes = (torch.arange(5 * 64, dtype=torch.uint8).reshape(5, 64) % 8).contiguous()
    W = codes.float()  # RTN reproduces all integer levels for this construction
    a = quantize_rtn(W)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "codes.w3a")
        write(p, a)
        b = read(p)
    assert torch.equal(a.codes, b.codes)


def test_constant_and_fp16_boundary_groups_are_finite():
    W = torch.empty(3, 128)
    W[0].fill_(0.0)
    W[1].fill_(1.0e-7)
    W[2, :64].fill_(-2.0)
    W[2, 64:].fill_(3.0)
    a = quantize_rtn(W)
    a.validate()
    assert torch.isfinite(a.dequantize()).all()
    assert torch.allclose(a.dequantize(), W, atol=1e-6, rtol=0)
