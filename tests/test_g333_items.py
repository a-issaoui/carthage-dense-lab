"""research/n5/results/g333/g333_items.py: the window rule of the reassociation gate's task text (FIXES G333)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "g333_items", Path(__file__).resolve().parents[1] / "research/n5/results/g333/g333_items.py")
assert spec and spec.loader
g333_items = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g333_items)


def test_every_token_after_the_first_stride_is_scored_once():
    ids = list(range(2000))
    ws = g333_items.windows(ids, w=512, stride=256, n=6)
    assert [w[0] for w in ws] == [0, 256, 512, 768, 1024, 1280] and all(len(w) == 512 for w in ws)
    scored = [x for w in ws for x in w[-256:]]
    assert scored == list(range(256, 256 + 6 * 256))


def test_a_short_stream_is_refused():
    with pytest.raises(SystemExit, match="5 windows"):
        g333_items.windows(list(range(1536)), w=512, stride=256, n=6)
