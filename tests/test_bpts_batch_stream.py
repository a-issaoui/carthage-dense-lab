"""X5 BT-PCIe: a batching handle with the PCIe tier (stream_layers set at creation) serves concurrent greedy requests
whose tokens equal a 1-slot engine's on the same configuration (LO 60, 14 streamed layers: its own numerics
reference, like the LO cache); a batching handle refuses a later stream-layer change. GPU: run under
tools/measuring_lock.py run --."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from runtime import native_bpts  # noqa: E402
from test_bpts_batch import cases, concurrent, run  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin")
N, MAX_LEN, LO, STREAM = 40, 512, 60, 14


@pytest.fixture(scope="module")
def refs():
    assert os.path.exists(CBIN) and os.path.exists(native_bpts.LIB)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
    e = native_bpts.NativeBpts(CBIN, max_len=MAX_LEN, lo_cache_mb=LO, stream_layers=STREAM)
    try:
        assert e.stream_layers == STREAM
        return [run(e, ids, n=N)[0] for ids in cases()[:5]]
    finally:
        e.close()


def test_streamed_batch_equals_solo(refs):
    e = native_bpts.NativeBpts(CBIN, max_len=MAX_LEN, lo_cache_mb=LO, stream_layers=STREAM, slots=3)
    try:
        assert e.stream_layers == STREAM
        out = concurrent(e, [(0.15 * i, ids, {"n": N}) for i, ids in enumerate(cases()[:5])])
        for i, (toks, _) in enumerate(out):
            assert toks == refs[i], f"request {i} differs from the 1-slot engine on the same configuration"
        with pytest.raises(RuntimeError):
            e.set_stream_layers(STREAM - 2)  # the scheduler owns a batching handle's engine
    finally:
        e.close()
