"""N5 G173: the Python reference sampler applies the repetition penalty to every id of the history, as native/sampling.h
and HF's RepetitionPenaltyLogitsProcessor do (it used to cover the last 256 ids only). CPU only."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = pytest.importorskip("torch")
from runtime.engine import sample  # noqa: E402


def test_the_penalty_reaches_ids_older_than_256_tokens():
    logits = torch.zeros(8)
    logits[3], logits[5] = 2.0, 1.9  # id 3 wins unpenalised
    history = [3] + [7] * 300  # id 3 is 301 tokens back
    assert sample(logits, history, 0.0, 1.0, 0, 1.0) == 3
    assert sample(logits, history, 0.0, 1.0, 0, 2.0) == 5  # 2.0 / 2 = 1.0 < 1.9
