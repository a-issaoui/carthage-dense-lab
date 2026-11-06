"""N5 G162: the verifier's launch statistics (NativeDense.verify_stats, cdense_verify_stats): the most rows one verify
pass submitted and how many passes ran as a CUDA graph or eager. GPU: run under tools/measuring_lock.py.

The speculation policies keep every pass at <= GRAPH_MAX_ROWS = 8 rows (lookup -7 plus the current token; a draft K of
3); the boundary test pins both sides of it deterministically (a fixed lookup K fed the model's own output as an X5
prediction drafts exactly K tokens): 8 rows run as graphs, 9 rows (the negative control) eager."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin")
PROMPTS = os.path.join(ROOT, "reports/speculation/s6/prompts_qwen3.json")
GRAPH_MAX_ROWS = 8  # native/engine_internal.h


@pytest.fixture(scope="module")
def data():
    for p in (CBIN, PROMPTS, native_dense.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    with open(PROMPTS) as f:
        return json.load(f)


@pytest.fixture
def fresh():
    e = native_dense.NativeDense(CBIN, max_len=1024)
    yield e
    e.close()


def gen(eng, ids, n, stops, **kw):
    out = []
    eng.stream(ids, n, stops, on_token=lambda t: out.append(t) or True, **kw)
    return out


def delta(after, before):
    return {k: after[k] - before[k] for k in ("graph_verify_passes", "eager_verify_passes")}


def test_creation_warm_up_and_plain_decoding_count_nothing(fresh, data):
    zero = {"max_verify_rows": 0, "graph_verify_passes": 0, "eager_verify_passes": 0}
    assert fresh.verify_stats() == zero  # creation captured the decode graph: capture is not a launch
    p = data["prompts"][0]
    gen(fresh, p["ids"], 32, data["eos"])
    assert fresh.verify_stats() == zero  # plain decoding runs no verify pass


def test_the_shipped_policies_stay_within_the_graphs(fresh, data):
    """Lookup -7:0 with the draft at K 3 (the 3B's policy), at stops, budgets and the context limit: graph passes only."""
    stops = data["eos"]
    code = next(p for p in data["prompts"] if p["name"] == "code_edit")
    quote = next(p for p in data["prompts"] if p["name"] == "quote")
    plain = gen(fresh, quote["ids"], 96, stops)
    fresh.set_draft(CBIN, 3)
    fresh.set_lookup(-7, 0)
    try:
        before = fresh.verify_stats()
        assert before["max_verify_rows"] <= GRAPH_MAX_ROWS, before
        for p in (code, quote):
            gen(fresh, p["ids"], 128, stops)
        assert gen(fresh, quote["ids"], 96, [plain[40]]) == gen(fresh, quote["ids"], 96, [plain[40]], lookup=0)
        for n in (1, 2, 5, 17):
            assert gen(fresh, quote["ids"], n, stops) == plain[:n]
        body = (code["ids"] * 8)[:fresh.max_len]
        for r in (1, 5, 9):  # requests that exactly fill the context
            gen(fresh, body[:fresh.max_len - r], r, [])
        after = fresh.verify_stats()
    finally:
        fresh.set_lookup(0)
        fresh.set_draft(None, 0)
    d = delta(after, before)
    assert d["eager_verify_passes"] == 0 and d["graph_verify_passes"] > 0, (before, after)
    assert after["max_verify_rows"] <= GRAPH_MAX_ROWS, after


def test_the_eight_row_boundary_runs_as_a_graph_and_nine_rows_eager(fresh, data):
    """The boundary from both sides, deterministic and one pass each (Codex G162 #1: exact deltas, so a counter that
    saturates or counts twice fails): fixed lookup K with the model's own output as the prediction drafts K tokens and
    accepts them all, so a budget of K + 2 (the prefill's token, K drafts, the bonus token) is exactly one verify pass:
    K = 7 submits GRAPH_MAX_ROWS = 8 rows (a graph), K = 8 submits 9 (the negative control: eager). Tokens = plain."""
    p = data["prompts"][0]
    plain = gen(fresh, p["ids"], 24, [])
    assert len(plain) == 24
    s = [fresh.verify_stats()]
    for k in (7, 8):
        assert gen(fresh, p["ids"], k + 2, [], lookup=k, prediction=plain) == plain[:k + 2], k
        s.append(fresh.verify_stats())
    assert s[1]["max_verify_rows"] == GRAPH_MAX_ROWS and delta(s[1], s[0]) == {"graph_verify_passes": 1,
                                                                               "eager_verify_passes": 0}, s
    assert s[2]["max_verify_rows"] == GRAPH_MAX_ROWS + 1 and delta(s[2], s[1]) == {"graph_verify_passes": 0,
                                                                                   "eager_verify_passes": 1}, s
