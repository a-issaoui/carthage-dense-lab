"""S6: exact prompt-lookup speculation through the C ABI (cdense_set_lookup): the tokens are plain greedy's, the drafts
run on copy-heavy prompts, the per-request switch restores the engine setting, and the guards hold. GPU: run under
tools/measuring_lock.py (make test does)."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin")
PROMPTS = os.path.join(ROOT, "reports/speculation/s6/prompts_qwen3.json")


@pytest.fixture(scope="module")
def eng():
    for p in (CBIN, PROMPTS, native_dense.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    e = native_dense.NativeDense(CBIN, max_len=1024)
    yield e
    e.close()


@pytest.fixture(scope="module")
def data():
    with open(PROMPTS) as f:
        return json.load(f)


def gen(eng, ids, n, stops, **kw):
    out = []
    eng.stream(ids, n, stops, on_token=lambda t: out.append(t) or True, **kw)
    return out


def test_lookup_tokens_equal_plain_greedy_on_every_prompt(eng, data):
    stops = data["eos"]
    for p in data["prompts"]:
        plain = gen(eng, p["ids"], 128, stops)
        for k in (-8, 3):
            assert gen(eng, p["ids"], 128, stops, lookup=k) == plain, (p["name"], k)


def test_longest_suffix_lookup_equals_plain_greedy_on_every_prompt(eng, data):
    # X5 B1 P1: ngram 0 (the longest earlier repeat of the suffix), drafts up to 16 (verify passes of 9 - 17 rows)
    stops = data["eos"]
    try:
        for k in (-16, 16, -4):
            eng.set_lookup(k, 0)
            for p in data["prompts"]:
                assert gen(eng, p["ids"], 128, stops) == gen(eng, p["ids"], 128, stops, lookup=0), (p["name"], k)
    finally:
        eng.set_lookup(0)
    code = next(p for p in data["prompts"] if p["name"] == "code_edit")
    eng.set_lookup(-16, 0)
    try:
        before = eng.lookup_counts()
        gen(eng, code["ids"], 128, stops)
        passes, drafted, accepted = (a - b for a, b in zip(eng.lookup_counts(), before, strict=True))
        assert passes > 0 and drafted >= accepted > passes
        hist = eng.lookup_hist()  # N5 G374: the same passes by (drafted, accepted); cumulative, as the counts
        assert all(1 <= d <= 15 and 0 <= a <= d for d, a in hist)
        assert (sum(hist.values()), sum(d * n for (d, _), n in hist.items()),
                sum(a * n for (_, a), n in hist.items())) == eng.lookup_counts()
    finally:
        eng.set_lookup(0)


def test_prediction_drafts_are_exact_and_used_once(eng, data):
    # X5 predicted output: whatever the prediction (the true output, an edited copy, unrelated ids), the tokens are
    # plain greedy's; a correct prediction is accepted in long runs; the ids serve one request only
    stops = data["eos"]
    eng.set_lookup(0)
    for p in data["prompts"]:
        plain = gen(eng, p["ids"], 96, stops)
        edited = plain[:20] + [plain[0]] * 3 + plain[30:]
        for pred in (plain, edited, list(range(1000, 1100)), plain[50:], []):
            before = eng.lookup_counts()
            assert gen(eng, p["ids"], 96, stops, prediction=pred) == plain, (p["name"], len(pred))
            passes, drafted, accepted = (a - b for a, b in zip(eng.lookup_counts(), before, strict=True))
            if pred is plain and len(plain) > 8:
                assert passes > 0 and accepted >= 2 * passes, (p["name"], passes, accepted)
            if not pred:
                assert passes == 0  # lookup off and no prediction: plain decoding
        before = eng.lookup_counts()
        assert gen(eng, p["ids"], 96, stops) == plain  # the previous request's prediction is gone
        assert eng.lookup_counts() == before
    with pytest.raises(ValueError, match="prediction"):
        gen(eng, data["prompts"][0]["ids"], 8, stops, prediction=[10**9])
    before = eng.lookup_counts()
    gen(eng, data["prompts"][0]["ids"], 16, stops)
    assert eng.lookup_counts() == before


def test_a_rejected_prediction_clears_the_pending_one(eng, data):
    # Codex r1 #1 (a6dfc58): through the C ABI, a valid prediction then a rejected replacement must leave none pending
    import ctypes
    p = data["prompts"][0]
    eng.set_lookup(0)
    ok = (ctypes.c_int32 * 3)(*p["ids"][:3])
    bad = (ctypes.c_int32 * 1)(eng.vocab)
    err = ctypes.create_string_buffer(256)
    with eng._session():
        assert eng._lib.cdense_set_prediction(eng._h, ok, 3, err, 256) == 0
        assert eng._lib.cdense_set_prediction(eng._h, bad, 1, err, 256) == -1
    before = eng.lookup_counts()
    gen(eng, p["ids"], 24, data["eos"])
    assert eng.lookup_counts() == before
    with eng._session():  # n = 0 clears, with or without a pointer
        assert eng._lib.cdense_set_prediction(eng._h, ok, 3, err, 256) == 0
        assert eng._lib.cdense_set_prediction(eng._h, None, 0, err, 256) == 0
    gen(eng, p["ids"], 24, data["eos"])
    assert eng.lookup_counts() == before


def test_prediction_is_ignored_by_sampled_requests(eng, data):
    p = data["prompts"][0]
    before = eng.lookup_counts()
    a = gen(eng, p["ids"], 32, data["eos"], temperature=0.7, top_p=0.9, seed=3, prediction=p["ids"][:40])
    assert a == gen(eng, p["ids"], 32, data["eos"], temperature=0.7, top_p=0.9, seed=3)
    assert eng.lookup_counts() == before


def test_lookup_drafts_and_accepts_on_a_copying_prompt(eng, data):
    code = next(p for p in data["prompts"] if p["name"] == "code_edit")
    before = eng.lookup_counts()
    gen(eng, code["ids"], 128, data["eos"], lookup=-8)
    passes, drafted, accepted = (a - b for a, b in zip(eng.lookup_counts(), before, strict=True))
    assert passes > 0 and drafted >= accepted > passes  # more than one accepted token per verify pass on average


def test_per_request_lookup_restores_the_engine_setting(eng, data):
    p = data["prompts"][0]
    gen(eng, p["ids"], 32, data["eos"], lookup=-8)
    before = eng.lookup_counts()
    gen(eng, p["ids"], 32, data["eos"])  # engine setting is off again: no lookup passes
    assert eng.lookup_counts() == before


def test_stops_and_short_budgets_match_plain(eng, data):
    p = next(p for p in data["prompts"] if p["name"] == "quote")
    plain = gen(eng, p["ids"], 96, data["eos"])
    stop = plain[40]  # a token the greedy text emits: both paths must stop at its first occurrence
    assert gen(eng, p["ids"], 96, [stop], lookup=-8) == gen(eng, p["ids"], 96, [stop])
    for n in (1, 2, 5, 17):
        assert gen(eng, p["ids"], n, data["eos"], lookup=-8) == plain[:n]


def test_sampled_requests_never_use_lookup(eng, data):
    p = data["prompts"][0]
    before = eng.lookup_counts()
    gen(eng, p["ids"], 32, data["eos"], temperature=0.7, top_p=0.9, seed=1, lookup=-8)
    assert eng.lookup_counts() == before


def test_bad_lookup_arguments_are_refused(eng, data):
    for k, ng in ((17, 3), (-17, 3), (2, -1), (2, 9), (1.9, 3), (2, 3.0), (True, 3), (2**40, 3)):
        with pytest.raises(ValueError, match="must be an int"):
            eng.set_lookup(k, ng)
    with pytest.raises(ValueError, match="must be an int"):
        eng.stream(data["prompts"][0]["ids"], 4, data["eos"], lookup=2.5)
    eng.set_lookup(0)


def test_a_callback_exception_still_restores_the_setting(eng, data):
    p = next(p for p in data["prompts"] if p["name"] == "code_edit")

    def boom(_t):
        raise KeyError("stop")
    with pytest.raises(KeyError):
        eng.stream(p["ids"], 64, data["eos"], on_token=boom, lookup=-8)
    before = eng.lookup_counts()
    gen(eng, p["ids"], 32, data["eos"])
    assert eng.lookup_counts() == before


def test_every_stop_position_matches_plain(eng, data):
    """A stop at each first occurrence in the greedy text: covers stops that fall inside accepted drafts."""
    p = next(p for p in data["prompts"] if p["name"] == "code_edit")
    plain = gen(eng, p["ids"], 80, data["eos"])
    seen = set()
    for i, t in enumerate(plain):
        if t in seen:
            continue
        seen.add(t)
        assert gen(eng, p["ids"], 80, [t], lookup=-8) == plain[:i], i


def test_the_context_limit_matches_plain(eng, data):
    """Requests that exactly fill the context (prompt max_len - r, max_new r, r = 1..9), copy-heavy so lookup drafts
    right up to the last slot (the C ABI refuses prompt + max_new > max_len)."""
    code = next(p for p in data["prompts"] if p["name"] == "code_edit")["ids"]
    body = (code * 8)[:eng.max_len]
    for r in range(1, 10):
        ids = body[:eng.max_len - r]
        assert gen(eng, ids, r, [], lookup=-8) == gen(eng, ids, r, []), r


def test_prompt_reuse_after_a_lookup_stream_matches_a_fresh_engine(eng, data):
    p = next(p for p in data["prompts"] if p["name"] == "quote")
    first = gen(eng, p["ids"], 96, data["eos"], lookup=-8)
    nxt = p["ids"] + first[:70]  # the next request extends what was just generated
    eng.set_reuse(64)
    try:
        reused = gen(eng, nxt, 48, data["eos"])
    finally:
        eng.set_reuse(0)
    fresh = native_dense.NativeDense(CBIN, max_len=1024)
    try:
        assert reused == gen(fresh, nxt, 48, data["eos"])
    finally:
        fresh.close()


def test_lookup_and_a_draft_model_together_equal_plain_greedy(eng):
    """N5 G157c: with both drafters set, lookup drafts first and the draft model when lookup finds no match; the tokens
    stay plain greedy's (repeats for lookup, fresh text for the draft), and both drafters run. The artifact serves as
    its own draft model: only the combination is under test, not the draft's quality."""
    with open(PROMPTS) as f:
        data = json.load(f)
    p = data["prompts"][0]
    plain = gen(eng, p["ids"], 96, data["eos"])
    eng.set_draft(CBIN, 4)
    eng.set_lookup(-7, 0)
    try:
        l0, d0 = eng.lookup_counts(), eng.draft_counts()
        assert gen(eng, p["ids"], 96, data["eos"]) == plain
        for n in (1, 2, 5, 17):  # budgets, as the lookup contract tests them
            assert gen(eng, p["ids"], n, data["eos"]) == plain[:n]
        lk = [a - b for a, b in zip(eng.lookup_counts(), l0, strict=True)]
        dr = [a - b for a, b in zip(eng.draft_counts(), d0, strict=True)]
        assert lk[0] > 0 and lk[2] > 0 and dr[0] > 0, (lk, dr)  # both drafters ran, lookup accepted tokens
        # Codex G157c #4: a wrong catch-up after lookup-accepted passes would still give plain greedy's tokens (the
        # target verifies), only fewer accepted drafts; the model drafting for itself is accepted (nearly) always
        assert dr[2] >= 0.9 * dr[1], (lk, dr)
    finally:
        eng.set_lookup(0)
        eng.set_draft(None, 0)


def test_a_prediction_alone_does_not_turn_lookup_on_beside_a_draft_model(eng):
    """N5 G157c (Codex #5): with lookup unset, an X5 prediction turns lookup on only when no draft model is set."""
    with open(PROMPTS) as f:
        data = json.load(f)
    p = data["prompts"][0]
    plain = gen(eng, p["ids"], 48, data["eos"])
    eng.set_draft(CBIN, 4)
    try:
        l0, d0 = eng.lookup_counts(), eng.draft_counts()
        assert gen(eng, p["ids"], 48, data["eos"], prediction=plain) == plain
        assert eng.lookup_counts() == l0 and eng.draft_counts()[0] > d0[0]
    finally:
        eng.set_draft(None, 0)
