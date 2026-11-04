"""Streaming GPTQ refuses a calibration length its mask reuse cannot keep exact (N5 G2): layer 0's mask serves every
layer only while the length does not exceed any layer's sliding window. CPU only."""
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import gptq_dense  # noqa: E402  (fail, not skip: ROADMAP V7)


@pytest.mark.parametrize("cfg,window", [
    (SimpleNamespace(), None),                                                          # no window
    (SimpleNamespace(sliding_window=131072, use_sliding_window=False), None),           # Qwen2: present, unused
    (SimpleNamespace(sliding_window=4096), 4096),                                        # Mistral v0.1
    (SimpleNamespace(sliding_window=512, layer_types=["sliding_attention", "full_attention"]), 512),  # Gemma 3
    (SimpleNamespace(sliding_window=512, layer_types=["full_attention"]), None),
])
def test_smallest_window(cfg, window):
    assert gptq_dense.smallest_window(cfg) == window


def test_a_length_beyond_the_window_is_refused():
    gemma3 = SimpleNamespace(sliding_window=512, layer_types=["sliding_attention", "full_attention"])
    gptq_dense.check_window(gemma3, 512)  # at the window: exact
    with pytest.raises(SystemExit, match="exceeds the model's sliding_window 512"):
        gptq_dense.check_window(gemma3, 513)
