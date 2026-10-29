"""ROADMAP A3 (GPT-NeoX): the shared exact-GELU and LayerNorm kernels (kernels/carthage_norm.cu), which the Python oracle
and the native runtime both run. GELU is checked on every finite fp16 value - the check A2 cannot make (exact vs tanh
GELU differ below the fp16 floor there). GPU: run under the measuring lock."""
import pytest
import torch
import torch.nn.functional as F

cq = pytest.importorskip("carthage_qlinear")


def ulp(a, b):
    return (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()


def all_fp16():
    assert torch.cuda.is_available(), "needs the GPU (ROADMAP rule 8: fail, never skip)"
    x = torch.arange(0, 65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    return x[torch.isfinite(x)].cuda().contiguous()


def test_gelu_is_the_exact_erf_gelu_within_3_ulp_everywhere():
    x = all_fp16()
    d = ulp(cq.gelu_erf(x), F.gelu(x.float()).half())
    assert int(d.max()) <= 3  # measured: 55 of 63,488 values differ, all in x in [-5.35, -2.82] where |gelu| < 0.007


def test_the_gelu_bound_separates_the_tanh_approximation():
    x = all_fp16()
    tanh = F.gelu(x.float(), approximate="tanh").half()
    assert int((ulp(tanh, F.gelu(x.float()).half()) > 3).sum()) > 1000  # measured 1,530 values (up to 918 ulp)


def test_layer_norm_matches_fp32_and_is_row_count_invariant():
    torch.manual_seed(0)
    w, b = torch.randn(1000, device="cuda").half(), torch.randn(1000, device="cuda").half()
    x = (torch.randn(64, 1000, device="cuda") * 3).half()
    y = cq.layer_norm(x, w, b, 1e-5)
    ref = F.layer_norm(x.float(), (1000,), w.float(), b.float(), 1e-5)
    assert float((y.float() - ref).abs().max()) <= 2 * 2 ** -10 * float(ref.abs().max())  # within fp16 rounding
    for i in (0, 17, 63):
        assert torch.equal(cq.layer_norm(x[i:i + 1].contiguous(), w, b, 1e-5)[0], y[i])
