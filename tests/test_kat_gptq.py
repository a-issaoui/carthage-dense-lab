"""kat_gptq (N5 G742): the Gram key, the Gram files and GPTQ's output in the kernel's stored format."""
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("kat_gptq", ROOT / "research/n5/results/n37/format/tools/kat_gptq.py")
assert _spec and _spec.loader
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
from runtime.qlinear import dequantize_weight, quantize_weight  # noqa: E402


def _problem(n=24, k=256, rows=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    # correlated inputs (a few shared directions plus noise), as a layer's activations are: what GPTQ exploits
    X = torch.randn(rows, 32, generator=g) @ torch.randn(32, k, generator=g) + 0.3 * torch.randn(rows, k, generator=g)
    return torch.randn(n, k, generator=g) * 0.05, X


def _err(W, Wq, X):
    return float(((X @ (W - Wq).t()) ** 2).sum())


def test_gram_key_shares_inputs():
    L = "model.layers.3."
    assert G.gram_key(L + "linear_attn.in_proj_z.weight") == L + "linear_attn.in_proj_qkv.weight"
    assert G.gram_key(L + "self_attn.k_proj.weight") == G.gram_key(L + "self_attn.v_proj.weight") == L + "self_attn.q_proj.weight"
    assert G.gram_key(L + "mlp.shared_expert.up_proj.weight") == L + "mlp.shared_expert.gate_proj.weight"
    for own in ("linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight",
                "mlp.experts.7.up_proj.weight"):
        assert G.gram_key(L + own) == L + own
    assert G.gram_key("lm_head.weight") == "lm_head.weight"


@pytest.mark.parametrize("group,method", [(128, "g"), (64, "g"), (64, "gm"), (64, "ga"), (64, "gam")])
def test_w4_beats_rounding_and_stays_on_the_grid(group, method):
    W, X = _problem()
    out = G.gptq_qdq(W, X.t() @ X, 4, group, method)
    qw, sc, off = quantize_weight(W, 4, group)
    rtn = dequantize_weight(qw, sc, off, 4, group).t()
    assert _err(W, out, X) < 0.7 * _err(W, rtn, X)
    for r in range(0, W.shape[0], 7):  # W4: at most 16 values per group, equally spaced by an fp16 scale
        for g0 in range(0, W.shape[1], group):
            v = out[r, g0:g0 + group].unique()
            assert len(v) <= 16
            if len(v) > 1:
                s = float((v[1:] - v[:-1]).min())
                steps = (v - v[0]) / s
                assert torch.allclose(steps, steps.round(), atol=1e-3) and steps.max() <= 15 + 1e-3


def test_w8_is_symmetric_and_no_worse_than_rounding():
    W, X = _problem(seed=1)
    out = G.gptq_qdq(W, X.t() @ X, 8, 128, "g")
    qw, sc, off = quantize_weight(W, 8, 128)
    assert off is None
    rtn = dequantize_weight(qw, sc, None, 8, 128).t()
    assert _err(W, out, X) < _err(W, rtn, X)
    with pytest.raises(ValueError):
        G.gptq_qdq(W, X.t() @ X, 8, 128, "gm")
    with pytest.raises(ValueError):
        G.gptq_qdq(W, X.t() @ X, 4, 128, "s")


def test_grams_reads_aliases_and_refuses_a_wrong_shape(tmp_path):
    k = 128
    H = torch.eye(k)
    torch.save({"gram": {"model.layers.5.self_attn.q_proj.weight": H}, "n": {"model.layers.5.self_attn.q_proj.weight": 9}},
               tmp_path / "layer_5.pt")
    torch.save({"gram": {"lm_head.weight": H * 2}, "n": {"lm_head.weight": 9}}, tmp_path / "head.pt")
    gr = G.Grams(str(tmp_path))
    a = gr.get("model.layers.5.self_attn.v_proj.weight", k)
    a += 1  # a copy: the stored Gram is untouched
    assert torch.equal(gr.get("model.layers.5.self_attn.k_proj.weight", k), H)
    assert torch.equal(gr.get("lm_head.weight", k), H * 2)
    with pytest.raises(ValueError):
        gr.get("model.layers.5.self_attn.o_proj.weight", k)
    with pytest.raises(ValueError):
        gr.get("model.layers.5.self_attn.q_proj.weight", 64)


def test_damping_suffix_is_parsed_and_bounded():
    W, X = _problem()
    H = X.T @ X
    a = G.gptq_qdq(W, H.clone(), 4, 64, "gm:0.1")
    assert a.shape == W.shape and torch.isfinite(a).all()
    for bad in ("gm:0", "gm:2", "gx:0.1"):
        with pytest.raises(ValueError):
            G.gptq_qdq(W, H.clone(), 4, 64, bad)
