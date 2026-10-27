"""tools/bpw.py: the ISO1 parameter count and byte accounting (CPU only)."""
import json
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bpw  # noqa: E402

GOLDEN = ROOT / "tests/golden/v1/qwen3-tiny.cbin"


def fake_hf(d: Path, tied: bool, tensors: dict):
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"tie_word_embeddings": tied}))
    meta = json.dumps({k: {"dtype": "F16", "shape": s, "data_offsets": [0, 0]} for k, s in tensors.items()}).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(meta)) + meta)
    return d


def test_a_tied_head_stored_in_the_checkpoint_is_counted_once(tmp_path):
    t = {"model.embed_tokens.weight": [10, 4], "lm_head.weight": [10, 4], "model.norm.weight": [4]}
    assert bpw.hf_params(fake_hf(tmp_path / "tied", True, t)) == 44
    assert bpw.hf_params(fake_hf(tmp_path / "untied", False, t)) == 84


def test_an_empty_checkpoint_is_refused(tmp_path):
    (tmp_path / "e").mkdir()
    (tmp_path / "e/config.json").write_text("{}")
    with pytest.raises(SystemExit, match="no safetensors"):
        bpw.hf_params(tmp_path / "e")


def test_cbin_matmul_bytes_are_every_linear_but_the_embedding():
    total, mm_bytes, mm_weights = bpw.cbin(GOLDEN)
    with open(GOLDEN, "rb") as f:
        f.read(8)
        h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    lin = {k: v for k, v in h["linears"].items() if k != "embed"}
    want = sum(t["nbytes"] for k, t in h["tensors"].items() if k.rsplit(".", 1)[0] in lin)
    assert mm_bytes == want and mm_weights == sum(v["n"] * v["k"] for v in lin.values())
    assert total == sum(t["nbytes"] for t in h["tensors"].values()) > mm_bytes
