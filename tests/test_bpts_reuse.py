"""X5 prompt reuse and H03 warming on the 7B engine (capi_bpts: cbpts_set_reuse / cbpts_warm; the AG1-PC "prompt"
rule, PREREG_AG1PC 36 / 36 bit-exact): every reused or warmed turn equals a fresh run - identical greedy tokens (K3
self-speculation) and bit-identical prefill logits - and the reused rows follow an independent statement of the rule
(the longest common prefix with the last prefilled ids, below the new prompt, rounded down to whole 256-row chunks).
Warming must reuse more rows than prompt reuse alone (the answer's rows, re-prefilled). GPU: run under
tools/measuring_lock.py run --."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_bpts  # noqa: E402

CBIN = os.path.join(ROOT, "models/cbin/qwen2.5-7b-bpts-gptq-had-ao-mse-gh.cbin")
MANIFEST = os.path.join(ROOT, "reports/baselines/reference/qwen2.5-7b/manifest.json")
VOCAB, CHUNK, N = 152064, 256, 48


def expected_keep(prev, ids):
    lcp = 0
    while lcp < min(len(prev), len(ids) - 1) and prev[lcp] == ids[lcp]:
        lcp += 1
    return lcp // CHUNK * CHUNK


@pytest.fixture(scope="module")
def eng():
    for p in (CBIN, MANIFEST, native_bpts.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")  # the served config (read when the engine is created)
    e = native_bpts.NativeBpts(CBIN, max_len=2048, lo_cache_mb=240)
    yield e
    e.close()


@pytest.fixture(scope="module")
def text():
    with open(MANIFEST) as f:
        w = json.load(f)["w1"]
    return w[0] + w[1] + w[2]


def gen(eng, ids):
    out = []
    _, st = eng.stream(ids, N, K=3, on_token=lambda t: out.append(t) or True)
    return out, eng.last_prefill_logits(VOCAB), int(st["reused"])


def fresh(eng, ids):
    eng.set_reuse(False)
    toks, lg, k = gen(eng, ids)
    assert k == 0
    return toks, lg


@pytest.mark.parametrize("warm", [False, True])
def test_turns_equal_fresh(eng, text, warm):
    """Three turns, each the previous prompt + its answer + new text; with reuse on (and warming after each turn when
    `warm`), every turn equals a fresh run; the reused rows follow the rule; warming adds the answer's rows."""
    prompt, turns = text[:740], []
    for i in range(3):  # fresh references and the growing history (the answers are the fresh greedy ones)
        toks, lg = fresh(eng, prompt)
        turns.append((prompt, toks, lg))
        prompt = prompt + toks + text[900 + 60 * i: 960 + 60 * i]
    eng.set_reuse(True)
    try:
        last, total = None, 0
        plain = sum(expected_keep(turns[i - 1][0], turns[i][0]) for i in range(1, len(turns)))  # prompt reuse alone
        for i, (ids, toks, lg) in enumerate(turns):
            got, glg, k = gen(eng, ids)
            assert got == toks and glg == lg, f"turn {i} (warm {warm}, reused {k}) differs from fresh"
            assert k == (expected_keep(last, ids) if last else 0), f"turn {i}: reused {k}"
            total += k
            last = ids
            if warm:
                last = ids + got
                assert eng.warm(last) == expected_keep(ids, last)
        if warm:  # turn 1: 740 prompt + 48 warmed answer rows -> 768 reused instead of prompt reuse's 512
            assert total > plain, (total, plain)
        else:
            assert total == plain, (total, plain)
    finally:
        eng.set_reuse(False)


def test_warm_guards_and_invalidation(eng, text):
    eng.set_reuse(False)
    with pytest.raises(RuntimeError, match="reuse"):
        eng.warm(text[:300])
    eng.set_reuse(True)
    try:
        with pytest.raises(RuntimeError):
            eng.warm([10**8])  # out of vocabulary
        _, _, k = gen(eng, text[:600])
        assert k == 0, "a failed warm must leave nothing reusable"
        _, _, k = gen(eng, text[:650])
        assert k == 512
        eng.set_stream_layers(0)  # any verify-path change invalidates
        _, _, k = gen(eng, text[:700])
        assert k == 0
    finally:
        eng.set_reuse(False)
