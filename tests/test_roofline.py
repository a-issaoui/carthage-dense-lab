"""tools/roofline.py: bytes per token (rows read once per token excluded, KV at the mean decode context) and the
ceiling arithmetic, on synthetic artifacts and runs (CPU only)."""
import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import roofline as R  # noqa: E402


def fake_cbin(path, tensors, layers=2, kv_heads=2, head_dim=4):
    h = json.dumps({"config": {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim},
                    "tensors": {k: {"nbytes": n} for k, n in tensors.items()}}).encode()
    path.write_bytes(b"CBIN0001" + struct.pack("<Q", len(h)) + h)


def test_cbin_bytes_leave_out_the_rows_read_once_per_token(tmp_path):
    f = tmp_path / "m.cbin"
    fake_cbin(f, {"layers.0.q.qweight": 1000, "lm_head.qweight": 500, "embed.qweight": 700, "embed.scales": 7,
                  "rope_cos": 64, "rope_sin": 64})
    assert R.cbin_bytes(f) == (1500, 2 * 2 * 4, 2)


def test_a_row_streams_weights_and_the_mean_context_kv(tmp_path, monkeypatch):
    f = tmp_path / "m.cbin"
    fake_cbin(f, {"layers.0.q.qweight": 1_000_000})
    run = tmp_path / "runs/eng/cell/w1/r1"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"rc": 0, "workload": "w1", "engine": "eng", "tag": "r1", "model": str(f),
                                              "kv_cache": "kv8v"}))
    (run / "driver.jsonl").write_text("\n".join(json.dumps({"kind": "w1", "tok": [0] * 128, "decode": d})
                                                for d in (90.0, 100.0, 110.0)) + "\n")
    monkeypatch.setattr(R, "RUNS", tmp_path / "runs")
    (r,) = R.rows()
    assert r["cell"] == "cell" and r["decode"] == 100.0 and r["weights_mb"] == 1.0
    assert r["kv_mb"] == pytest.approx(16 * (2 + 1 + 2 / 32) * (512 + 64) / 1e6)  # K fp16 + V int8 + its fp16 scale per 32 (G177)


def test_bandwidth_is_the_median_of_the_recorded_runs(tmp_path, monkeypatch):
    m = tmp_path / "membw.jsonl"
    m.write_text("\n".join(json.dumps({"device": "G", "buffer_mib": 1024, "read_gbs": g, "theoretical_gbs": 192.0})
                            for g in (180.0, 188.0, 186.0)) + "\n")
    monkeypatch.setattr(R, "MEMBW", m)
    assert R.bandwidth() == (186.0, 3, 192.0)
    monkeypatch.setattr(R, "MEMBW", tmp_path / "none.jsonl")
    with pytest.raises(SystemExit, match="no build/membw"):
        R.bandwidth()


def test_a_tied_head_stored_once_is_read_in_full(tmp_path):
    f = tmp_path / "t.cbin"
    fake_cbin(f, {"layers.0.q.qweight": 1000, "lm_head.qweight": 700, "rope_cos": 64})  # no embed.*: lookup = head
    assert R.cbin_bytes(f)[0] == 1700
    g = tmp_path / "u.cbin"
    fake_cbin(g, {"layers.0.q.qweight": 1000, "embed.qweight": 700})  # no head tensor: the table is not a lookup only
    assert R.cbin_bytes(g)[0] == 1700


def test_mixed_bandwidth_records_and_weightless_checkpoints_are_refused(tmp_path, monkeypatch):
    m = tmp_path / "membw.jsonl"
    m.write_text(json.dumps({"device": "A", "buffer_mib": 1024, "read_gbs": 188.0}) + "\n" +
                 json.dumps({"device": "B", "buffer_mib": 1024, "read_gbs": 900.0}) + "\n")
    monkeypatch.setattr(R, "MEMBW", m)
    with pytest.raises(SystemExit, match="different devices"):
        R.bandwidth()
    (tmp_path / "hf").mkdir()
    (tmp_path / "hf" / "config.json").write_text("{}")
    with pytest.raises(SystemExit, match="no .safetensors"):
        R.hf_bytes(tmp_path / "hf")


def test_kv_bytes_follow_the_format_each_run_used():
    """N5 G177: Carthage's KV8V (fp16 K, INT8 V + one fp16 scale per 32) and llama.cpp's -ctk / -ctv from its arguments."""
    from roofline import kv_bytes
    assert kv_bytes({"kv_cache": "kv8v"}) == (2.0, 1 + 2 / 32, "kv8v")
    assert kv_bytes({"argv": ["llama-server", "-m", "x.gguf"]})[:2] == (2.0, 2.0)
    assert kv_bytes({"argv": ["llama-server", "-ctk", "q8_0", "-ctv", "q4_0"]})[:2] == (34 / 32, 18 / 32)
    import pytest
    with pytest.raises(ValueError, match="no byte size"):
        kv_bytes({"argv": ["-ctk", "iq4_nl"]})
