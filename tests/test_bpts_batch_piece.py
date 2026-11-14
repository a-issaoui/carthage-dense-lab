"""X5 P3b: a joining request's prompt prefilled in pieces between the other users' rounds (CARTHAGE_BATCH_PIECE=64):
every request still equals the solo path's tokens - short prompts (one or two pieces) and long ones whose pieces cross
256-row chunk boundaries (the no-small-remnant rule) - with staggered arrivals, queueing and a cancelled request; the
other slots are unaffected. GPU: run under tools/measuring_lock.py run --."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from runtime import native_bpts  # noqa: E402
from test_bpts_batch import concurrent, run  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
N, MAX_LEN, SLOTS = 40, 1024, 3


def cases():
    with open(os.path.join(ROOT, "research/x5/results/batch_prompts.json")) as f:
        short = [c["prompt"] for c in json.load(f)["cases"]]
    with open(os.path.join(ROOT, "research/x5/results/l1_copy_cases.json")) as f:
        long_ = [c["prompt"] for c in json.load(f)["cases"] if 550 <= len(c["prompt"]) <= 900][:2]
    assert len(long_) == 2
    return [short[0], long_[0], short[10], long_[1], short[3]]


@pytest.fixture(scope="module")
def refs():
    assert os.path.exists(CBIN) and os.path.exists(native_bpts.LIB)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
    e = native_bpts.NativeBpts(CBIN, max_len=MAX_LEN, lo_cache_mb=120)  # the batch engine's LO: one numerics reference
    try:
        return [run(e, ids, n=N)[0] for ids in cases()]
    finally:
        e.close()


@pytest.fixture(scope="module")
def batch(refs):
    os.environ["CARTHAGE_BATCH_PIECE"] = "64"
    try:
        e = native_bpts.NativeBpts(CBIN, max_len=MAX_LEN, lo_cache_mb=120, slots=SLOTS)
    finally:
        os.environ.pop("CARTHAGE_BATCH_PIECE", None)
    yield e
    e.close()


def test_pieced_joins_equal_solo(refs, batch):
    ps = cases()
    out = concurrent(batch, [(0.25 * i, ids, {"n": N}) for i, ids in enumerate(ps)])
    for i, (toks, _) in enumerate(out):
        assert toks == refs[i], f"request {i} ({len(ps[i])} prompt tokens) differs from solo"


def test_cancel_while_others_join(refs, batch):
    ps = cases()
    out = concurrent(batch, [(0.0, ps[0], {"n": N, "stop_after": 3}), (0.1, ps[1], {"n": N}), (0.2, ps[3], {"n": N})])
    assert out[0][0] == refs[0][:3]
    assert out[1][0] == refs[1] and out[2][0] == refs[3]
