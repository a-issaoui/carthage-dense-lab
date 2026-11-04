"""tools/cost_model.py (N5 D5, first slice): compulsory bytes per family come from the artifact's tensor table (exact),
achieved bandwidth = bytes / profiled time, and the leave-one-out fit predicts a held-out context. CPU only."""
import sys
from pathlib import Path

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
