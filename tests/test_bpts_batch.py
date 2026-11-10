"""X5 P3: continuous batching on the 7B engine (cbpts_create_slots / cbpts_batch_stream). Requests from several threads
join free slots and decode in shared verification rounds, joining and leaving between rounds; greedy requests must
equal the solo path's tokens (a 1-slot engine's cbpts_stream: self-speculation with copy drafts), whatever the mix,
arrival times, queueing, cancellation and per-slot prompt reuse; a sampled request (run alone once the batch drains)
equals the solo path's sampled tokens for the same seed. GPU: run under tools/measuring_lock.py run --."""
import json
import os
import sys
import threading
import time
from typing import Any, List

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_bpts  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
PROMPTS = os.path.join(ROOT, "research/x5/results/batch_prompts.json")
N, MAX_LEN, SLOTS = 40, 512, 3
SAMPLED = (0.7, 0.9, 1234)  # temperature, top_p, seed of the one sampled request


def cases():
    with open(PROMPTS) as f:
        ps = [c["prompt"] for c in json.load(f)["cases"]]
    return ps[:3] + ps[10:13] + [ps[0][:60]]  # 7 greedy prompts (one a prefix of another: per-slot reuse)


def run(e, ids, n=N, stop_after=None, sample=None):
    out = []

    def on(t):
        out.append(t)
        return stop_after is None or len(out) < stop_after
    t, p, s = sample or (0.0, 1.0, 0)
    got, st = e.stream(ids, n, K=3, temperature=t, top_p=p, seed=s, on_token=on)
    assert got == len(out)
    return out, st


@pytest.fixture(scope="module")
def refs():
    for p in (CBIN, PROMPTS, native_bpts.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
    e = native_bpts.NativeBpts(CBIN, max_len=MAX_LEN, lo_cache_mb=240)
    try:
        greedy = [run(e, ids)[0] for ids in cases()]
        sampled = run(e, cases()[1], sample=SAMPLED)[0]
    finally:
        e.close()
    return greedy, sampled


@pytest.fixture(scope="module")
def batch(refs):
    e = native_bpts.NativeBpts(CBIN, max_len=MAX_LEN, lo_cache_mb=240, slots=SLOTS)
    yield e
    e.close()


def concurrent(e, jobs):
    """jobs: (delay_s, ids, kwargs); returns the outputs in order (each request in its own thread)."""
    res: List[Any] = [None] * len(jobs)
    errs: List[BaseException] = []

    def go(i, delay, ids, kw):
        time.sleep(delay)
        try:
            res[i] = run(e, ids, **kw)
        except BaseException as x:  # noqa: BLE001 - reported below
            errs.append(x)
    th = [threading.Thread(target=go, args=(i, *j)) for i, j in enumerate(jobs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert not errs, errs
    return res


def test_staggered_greedy_requests_equal_solo(refs, batch):
    """7 requests (more than the 3 slots: some queue), arriving 0-1.2 s apart so they join and leave mid-rounds."""
    greedy, _ = refs
    out = concurrent(batch, [(0.2 * i, ids, {}) for i, ids in enumerate(cases())])
    for i, (toks, _) in enumerate(out):
        assert toks == greedy[i], f"request {i} differs from solo"
    st = [s for _, s in out]  # per-request round statistics (drafted / accepted / copy passes)
    assert all(s["passes"] > 0 for s in st) and sum(s["drafted"] for s in st) > 0
    assert all(s["accepted"] <= s["drafted"] for s in st) and all(s["copy_accepted"] <= s["accepted"] for s in st)


def test_cancel_and_sampled_request(refs, batch):
    """A request stopped by its callback after 5 tokens gets exactly the solo prefix; the others are unaffected; a
    sampled request in the mix equals the solo sampled tokens for its seed."""
    greedy, sampled = refs
    ps = cases()
    out = concurrent(batch, [(0.0, ps[0], {"stop_after": 5}), (0.0, ps[2], {}), (0.1, ps[1], {"sample": SAMPLED}),
                             (0.3, ps[4], {})])
    assert out[0][0] == greedy[0][:5]
    assert out[1][0] == greedy[2] and out[3][0] == greedy[4]
    assert out[2][0] == sampled


def test_slot_reuse_keeps_tokens(refs, batch):
    """CR1 per slot: the same prompts again reuse their slot's rows and still equal solo."""
    greedy, _ = refs
    batch.set_reuse(2)
    try:
        ps = cases()
        first = concurrent(batch, [(0.0, ps[i], {}) for i in range(3)])
        again = concurrent(batch, [(0.0, ps[i], {}) for i in range(3)])
        for i in range(3):
            assert first[i][0] == greedy[i] and again[i][0] == greedy[i], f"request {i}"
        assert sum(st["reused"] for _, st in again) > 0
    finally:
        batch.set_reuse(False)
