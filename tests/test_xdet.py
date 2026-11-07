"""N5 E52 (X-DET layer trace): Engine::xdet_begin / xdet_end through the C ABI (cdense_xdet_begin / cdense_xdet_read).
The trace hashes every forward stage point of an eager prefill pass on the GPU without changing the path: outputs are
byte-identical with it on, two runs of one request trace equally, and the first diverging mark of two requests that
differ in one token is the embedding of the prefill pass holding it. GPU: run under tools/measuring_lock.py."""
import hashlib
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-0.5b-rtn-w4g64.cbin")
IDS = list(range(1000, 1300))  # 300 tokens


@pytest.fixture(scope="module")
def eng():
    for p in (CBIN, native_dense.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    e = native_dense.NativeDense(CBIN, max_len=1024)
    e.set_reuse(0)
    yield e
    e.close()


def plain(eng, ids, steps=4):
    _, toks, lg = eng.debug_generate(ids, steps)
    return toks, hashlib.sha256(lg).hexdigest()


def run(eng, ids, steps=4):
    eng.xdet_begin(8192)
    out = plain(eng, ids, steps)
    return out[0], out[1], eng.xdet_read()


def test_the_trace_does_not_change_the_outputs(eng):
    assert run(eng, IDS)[:2] == plain(eng, IDS)


def test_one_request_traces_equally_and_covers_every_layer(eng):
    a, b = run(eng, IDS)[2], run(eng, IDS)[2]
    assert a and a == b
    layers = {layer for layer, _, _ in a}
    assert {-1} | set(range(24)) <= layers  # the embedding and every one of the 0.5B's 24 layers


def test_the_first_diverging_mark_is_the_changed_pass_embedding(eng):
    a = run(eng, IDS)[2]
    b = run(eng, IDS[:-1] + [IDS[-1] + 1])[2]
    assert len(a) == len(b)
    first = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
    assert a[first][:2] == (-1, "embedding") and a[:first] == b[:first]  # the pass holding the change, from its start
    assert all(x[2] != y[2] for x, y in zip(a[first:], b[first:], strict=True) if x[1] == "layer_input")  # it propagates


def test_decode_steps_record_nothing(eng):
    """Graph passes never record, and a replayed graph never adds into a slot: the whole trace is the prefill's."""
    assert run(eng, IDS, steps=0)[2] == run(eng, IDS, steps=6)[2]


def test_a_short_stage_buffer_can_retry(eng):
    """Codex xdet r1 #3: the buffers are checked before the trace is consumed."""
    import ctypes
    eng.xdet_begin(8192)
    eng.debug_generate(IDS, 0)
    hs, ls = (ctypes.c_ulonglong * 8192)(), (ctypes.c_int * 8192)()
    small, dropped, err = ctypes.create_string_buffer(8), ctypes.c_int(0), ctypes.create_string_buffer(512)
    assert eng._call("cdense_xdet_read", hs, ls, small, 8, 8192, ctypes.byref(dropped), err, 512) == -1
    assert b"too small" in err.value
    assert len(eng.xdet_read()) == len(run(eng, IDS, steps=0)[2])  # the trace survived the refusal
