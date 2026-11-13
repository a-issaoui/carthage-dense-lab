"""tools/cost_model.py (N5 D5, first slice): compulsory bytes per family come from the artifact's tensor table (exact),
achieved bandwidth = bytes / profiled time, and the leave-one-out fit predicts a held-out context. CPU only."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cost_model  # noqa: E402

M15 = ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"


def test_bytes_follow_the_tensor_table_and_the_kv_cache():
    assert M15.exists(), f"missing {M15}"  # fail, not skip (ROADMAP V7)
    a, b = cost_model.family_bytes(M15, 1024), cost_model.family_bytes(M15, 2048)
    # 28 layers x 2 (K, V) x 1024 positions x 2 KV heads x 128 x 2 bytes more at twice the context
    assert b["attn"] - a["attn"] == 28 * 2 * 1024 * 2 * 128 * 2
    weights = sum(v for k, v in a.items() if k != "attn")
    assert 850e6 < weights < 900e6  # ROADMAP's recorded ~895 MB per token at short context (weights dominate)
    assert a["gateup"] == 2 * a["down"]  # gate + up vs down: the same shape at the same format


def test_leave_one_out_on_a_linear_attention(monkeypatch):
    pts = [{"context": c, "wall_ms": 5.0 + 0.0002 * c, "gap_ms": 0.0, "bytes_per_token": 1, "token_of_ceiling": 0.8,
            "families": {"attn": {"ms": 0.0002 * c}}} for c in (8192, 16384, 32000)]
    monkeypatch.setattr(cost_model, "achieved", lambda cbin, p: pts[int(p)])
    _, loo = cost_model.fit("x", ["0", "1", "2"])
    assert all(abs(r["miss"]) < 1e-9 for r in loo)  # rest 5 ms + attention linear in ctx: exactly predicted


def _pt(c, attn, rest=5.0):
    return {"context": c, "wall_ms": rest + attn, "gap_ms": 0.0, "bytes_per_token": 1, "token_of_ceiling": 0.8,
            "families": {"attn": {"ms": attn}}}


def test_a_held_context_never_trains_its_own_prediction(monkeypatch):
    """Codex review 1 #3 / review 2 #4: both points at 1024 are outliers; each is predicted from 0 and 2048 only."""
    pts = [_pt(0, 0.0), _pt(1024, 0.2048 + 1.0), _pt(1024, 0.2048 + 1.0), _pt(2048, 0.4096)]
    monkeypatch.setattr(cost_model, "achieved", lambda cbin, p: pts[int(p)])
    _, loo = cost_model.fit("x", ["0", "1", "2", "3"])
    held = [r for r in loo if r["context"] == 1024]
    assert len(held) == 2 and all(abs(r["predicted_ms"] - (5.0 + 0.2048)) < 1e-12 for r in held)


def test_a_single_context_zero_point_is_the_intercept(monkeypatch):
    """Review 1 #4 / review 2 #5: one training point at context 0 with attention 0.3 ms predicts 0.3 ms at any context."""
    pts = [_pt(0, 0.3), _pt(2048, 0.9)]
    monkeypatch.setattr(cost_model, "achieved", lambda cbin, p: pts[int(p)])
    _, loo = cost_model.fit("x", ["0", "1"])
    assert abs(next(r for r in loo if r["context"] == 2048)["predicted_ms"] - (5.0 + 0.3)) < 1e-12


def test_no_other_context_gives_no_leave_one_out_row(monkeypatch):
    """Review 2 #8: profiles all at one context have nothing to be predicted from."""
    pts = [_pt(1024, 0.2), _pt(1024, 0.2)]
    monkeypatch.setattr(cost_model, "achieved", lambda cbin, p: pts[int(p)])
    assert cost_model.fit("x", ["0", "1"])[1] == []


def test_one_rope_row_per_token_is_counted(monkeypatch):
    """Review 1 #1 / review 2 #6: the exact qkv delta of adding the RoPE tables is one row of each per token."""
    cfg = {"layers": 1, "kv_heads": 2, "head_dim": 128, "vocab": 10}
    base = {"layers.0.q.qweight": {"nbytes": 1000}}
    rope = {"rope_cos": {"nbytes": 64 * 128 * 2, "shape": [64, 128]}, "rope_sin": {"nbytes": 64 * 128 * 2, "shape": [64, 128]}}
    monkeypatch.setattr(cost_model, "header", lambda cbin: {"config": cfg, "tensors": base})
    a = cost_model.family_bytes("x", 1024)["qkv"]
    monkeypatch.setattr(cost_model, "header", lambda cbin: {"config": cfg, "tensors": {**base, **rope}})
    assert cost_model.family_bytes("x", 1024)["qkv"] - a == 2 * 128 * 2


def test_a_separate_head_kernel_keeps_its_own_bytes(monkeypatch):
    """Review 1 #2 / review 2 #7: with qgemv2_kernel (o, down) and a head argmax kernel, the head is not in linear."""
    b = {"qkv": 1, "gateup": 2, "o": 30, "down": 40, "head": 500, "embed": 1, "norm": 1, "attn": 10}
    monkeypatch.setattr(cost_model, "family_bytes", lambda cbin, ctx: dict(b))
    monkeypatch.setattr(cost_model.token_split, "attention_kernels", lambda: set())
    monkeypatch.setattr(cost_model, "measured", lambda prefix, names: (1024, {"linear": 1.0, "head": 0.5, "attn": 0.2}, 2.0, 0.1))
    f = cost_model.achieved("x", "p")["families"]
    assert f["linear"]["bytes"] == 70 and f["head"]["bytes"] == 500


def test_a_moe_model_is_refused_not_counted_with_zero_mlp_bytes(monkeypatch):
    """N5 G356 f: the routed experts' bytes are tools/carthage_cost/moe.py's."""
    cfg = {"layers": 1, "kv_heads": 2, "head_dim": 128, "vocab": 10, "moe": {"slot_bytes": 256}}
    monkeypatch.setattr(cost_model, "header", lambda cbin: {"config": cfg, "tensors": {}})
    with pytest.raises(SystemExit, match="carthage_cost/moe.py"):
        cost_model.family_bytes("x", 1024)
