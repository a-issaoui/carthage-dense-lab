"""ROADMAP M0 harness: the Qwen2.5 cells share the pinned GSM8K prompt id files, which holds only because Qwen2.5's
tokenizer encodes every set C / D prompt to exactly Qwen3's ids (CPU only)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench/baselines"))
import common  # noqa: E402
import gsm8k  # noqa: E402


@pytest.mark.parametrize("cell", ["qwen2.5-1.5b", "qwen2.5-3b"])
def test_qwen25_tokenizer_gives_the_pinned_gsm8k_ids(cell):
    path = Path(common.MODELS[cell][0])
    if not (path / "tokenizer.json").is_file():
        pytest.skip(f"{path.name} not on disk")
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    for s in ("C", "D"):
        its, _ = gsm8k.items(s)
        assert [t.encode(it["prompt"], add_special_tokens=True) for it in its] == json.loads(gsm8k.ids_path(s).read_text())


def test_qwen25_cells_use_the_frozen_texts():
    for m in ("1.5b", "3b"):
        assert common.text_of(f"qwen2.5-{m}") == common.text_of("qwen3-0.6b")
        assert common.text_of(f"qwen2.5-{m}-wt2val") == common.text_of("qwen3-0.6b-wt2val")
