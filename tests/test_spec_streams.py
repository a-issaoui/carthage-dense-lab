"""tools/spec_streams.py (N5 A18): the prompt builder keeps the base prompts, wraps texts in SP1's template and
refuses a duplicate name. CPU only (a fake encoder)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import spec_streams  # noqa: E402


def test_prompts_keep_the_base_and_use_the_template():
    base = {"eos": [9], "prompts": [{"name": "quote", "ids": [1, 2]}]}
    seen = []
    out = spec_streams.build_prompts({"prompts": [{"name": "tool_call", "text": "hi"}]},
                                     lambda s: seen.append(s) or [len(s)], base)
    assert out["eos"] == [9] and [p["name"] for p in out["prompts"]] == ["quote", "tool_call"]
    assert seen == ["<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"]
    with pytest.raises(ValueError):
        spec_streams.build_prompts({"prompts": [{"name": "quote", "text": "x"}]}, lambda s: [0], base)
