"""N35 P11, the real KAT file: what is cheap to hold without loading it. The header of the file when it is on this
host (skipped when it is not: 18.8 GB, never in the repository), and the committed record of the run in the native
engine (research/n5/results/n35/p11/q35_real.json, written by q35_real.py beside it; the run itself takes the GPU,
16 GiB of pinned memory and several minutes, so it is not a test)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
MODEL = Path("/models/carthage-archive/cbin-kat-dev/kat-dev.cbin")
RECORD = ROOT / "research/n5/results/n35/p11/q35_real.json"


def test_the_real_file_has_the_header_the_run_was_made_on():
    if not MODEL.exists():
        pytest.skip(f"{MODEL} is not on this host")
    from q35_tiny import Cbin
    g = Cbin(MODEL, mapped=True).config  # the header and the index: the tensors are mapped, never read
    assert g["model_type"] == "qwen3_5_moe" and g["hidden"] == 2048 and g["vocab"] == 248320
    types = g["layer_types"]
    assert len(types) == 40 and types == ["deltanet", "deltanet", "deltanet", "attention"] * 10
    assert g["moe"]["slot_bytes"] == 1671168 and g["experts_per_tok"] == 8
    assert MODEL.stat().st_size == 18772584960


def test_the_record_holds_level_a_on_every_row_and_the_fitted_cache():
    d = json.loads(RECORD.read_text())
    a = d["level_a"]
    assert a["tokens"] == 64 and a["tokens_equal"] and a["logits_digest_equal"] and a["state_digest_equal"]
    assert all(v for k, v in a["wide"].items() if k.endswith("_equal") or k.endswith("_native"))
    assert d["dump"]["level_a"]["layers_bytes_equal"] == 40 and d["dump"]["level_a"]["logits_bytes_equal"]
    assert d["dump_wide"]["layers_bytes_equal"] == 40
    assert d["cache_fit"]["every_line_equal_cache0"] and d["cache_fit"]["kv_state"][2] == 1348
    # level B: every layer inside the local bound on the engine's own rows; the first token inside the margin rule
    assert max(d["local"]["stream_max"], *d["local_dump75"]["row_max"]) <= d["bounds"]["local_stream"]
    assert d["dump"]["level_b_first_token"]["top1_equal"] == 1
    assert d["level_b_tokens"]["margin_rule_broken_rows"] == []
