"""X5 CR1: class-preserving prompt reuse on the 7B engine (cbpts_set_reuse mode 2). A keep is allowed wherever every
re-prefilled row meets a fresh prefill's kernel class (prefill chunks end on absolute 256-row boundaries; the first
re-prefilled chunk has > 16 rows (GEMM) or starts on a boundary; only rows computed by a GEMM-class chunk are reused).
Gate: every reused run equals a fresh run - identical greedy tokens (K3 self-speculation) and bit-identical prefill
logits - at reuse points across the chunk phases and tail lengths, after a cached prefix with a GEMV tail, and over a
warmed conversation; the reused rows follow the independent statement of the rule below. GPU: run under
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
VOCAB, CHUNK, GEMV_ROWS, N = 152064, 256, 16, 24


def gemm_prefix(k, n):
    """First row of a <= 16-row (GEMV) chunk when rows [k, n) are prefilled in absolute 256-row chunks, else n."""
    pos = k
    while pos < n:
        s = min(CHUNK - pos % CHUNK, n - pos)
        if s <= GEMV_ROWS:
            return pos
        pos += s
    return n


def cr1_keep(prev, gemm_rows, ids):
    lcp, lim = 0, min(len(prev), len(ids) - 1, gemm_rows)
    while lcp < lim and prev[lcp] == ids[lcp]:
        lcp += 1
    j = lcp // CHUNK * CHUNK
    e = min(j + CHUNK, len(ids))
    return max(j, e - GEMV_ROWS - 1) if lcp != j and e - lcp <= GEMV_ROWS else lcp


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


def gen(eng, ids, n=N):
    out = []
    _, st = eng.stream(ids, n, K=3, on_token=lambda t: out.append(t) or True)
    return out, eng.last_prefill_logits(VOCAB), int(st["reused"])


def fresh(eng, ids, n=N):
    eng.set_reuse(False)
    toks, lg, k = gen(eng, ids, n)
    assert k == 0
    return toks, lg


# (cached prefix length, shared length L, new tail length): reuse points across the chunk phases (16 / 17 rows into a
# chunk, the last rows before a boundary, the boundary itself), short and long tails, and a cached prefix whose last
# chunk ran on GEMV (520 = 512 + 8: its last 8 rows must not be reused)
CASES = [(600, L, t) for L, t in [(1, 40), (16, 40), (17, 40), (40, 5), (40, 150), (130, 20), (239, 30), (240, 17),
                                  (241, 9), (250, 300), (255, 20), (256, 20), (257, 3), (300, 100), (495, 40),
                                  (497, 15), (511, 30), (512, 30), (513, 2), (590, 10)]] + \
        [(520, 520, 40), (520, 516, 60), (520, 510, 6)]


@pytest.mark.parametrize("a_len,L,t", CASES)
def test_reuse_point_equals_fresh(eng, text, a_len, L, t):
    a = text[:a_len]
    b = a[:L] + text[1200:1200 + t]
    ref_toks, ref_lg = fresh(eng, b)
    eng.set_reuse(2)
    try:
        _, _, k0 = gen(eng, a, 4)  # cold: the cached prefix with its chunk layout
        assert k0 == 0
        got, glg, k = gen(eng, b)
        assert k == cr1_keep(a, gemm_prefix(0, len(a)), b), f"reused {k}"
        assert got == ref_toks, f"tokens differ (reused {k})"
        assert glg == ref_lg, f"prefill logits differ (reused {k})"
    finally:
        eng.set_reuse(False)


def test_warmed_conversation_equals_fresh(eng, text):
    """Three turns (the previous prompt + its answer + new text), mode 2 with a warm after each turn: every turn equals
    a fresh run and reuses the rows the rule names, including the answer's re-prefilled rows."""
    prompt, turns = text[:150], []
    for i in range(3):
        toks, lg = fresh(eng, prompt, 32)
        turns.append((prompt, toks, lg))
        prompt = prompt + toks + text[900 + 45 * i: 945 + 45 * i]
    eng.set_reuse(2)
    try:
        prev, rows = None, 0
        for i, (ids, toks, lg) in enumerate(turns):
            got, glg, k = gen(eng, ids, 32)
            assert got == toks and glg == lg, f"turn {i} (reused {k}) differs from fresh"
            assert k == (cr1_keep(prev, rows, ids) if prev else 0), f"turn {i}: reused {k}"
            rows = gemm_prefix(k, len(ids))
            w = ids + got
            wk = eng.warm(w)
            assert wk == cr1_keep(ids, rows, w), f"turn {i}: warm reused {wk}"
            prev, rows = w, gemm_prefix(wk, len(w))
        assert any(cr1_keep(turns[i - 1][0], 10 ** 9, turns[i][0]) % CHUNK for i in (1, 2))  # an unaligned keep ran
    finally:
        eng.set_reuse(False)
