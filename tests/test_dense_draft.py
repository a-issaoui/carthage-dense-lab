"""DD1P: exact draft-model speculation through the C ABI (cdense_set_draft), the test native/capi_dense.cpp cites (N5
C1). Qwen2.5-1.5B verifies drafts of Qwen2.5-0.5B: at K = 2 / 4 / 8 the tokens are plain greedy's and the draft ran.
Past the stored RoPE rows the target and its draft share one CARTHAGE_ROPE_TABLE list, each engine taking its own file
(N5 B4). GPU: run under tools/measuring_lock.py (make test does)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402

M = os.path.join(ROOT, "models/cbin")
TARGET, DRAFT = os.path.join(M, "qwen2.5-1.5b-m0.cbin"), os.path.join(M, "qwen2.5-0.5b-rtn-w4g64.cbin")
TARGET_ROPE = os.path.join(M, "qwen2.5-1.5b-m0.rope32768.bin")
TOK = os.path.join(ROOT, "models/hf/Qwen2.5-1.5B-Instruct")


@pytest.fixture(scope="module")
def prompts():
    for p in (TARGET, DRAFT, TARGET_ROPE, native_dense.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    from runtime.native_tokenizer import NativeTokenizer
    tok = NativeTokenizer(TOK)
    code = tok.encode(open(os.path.join(ROOT, "data/carthage-source-eval.raw")).read()[:400000], add_special_tokens=False)
    wt2 = tok.encode(open(os.path.join(ROOT, "data/wikitext2-test.raw")).read()[:400000], add_special_tokens=False)
    return {"code": code, "wt2": wt2}


def gen(e, ids, n):
    out = []
    e.stream(ids, n, on_token=lambda t: out.append(t) or True)
    return out


def test_draft_speculation_equals_plain_greedy(prompts):
    e = native_dense.NativeDense(TARGET, max_len=2048)
    try:
        e.set_draft(DRAFT, 0)  # loaded once, plain decoding
        for name, ids in prompts.items():
            p = ids[:900]
            plain = gen(e, p, 96)
            for k in (2, 4, 8):
                e.set_draft(None, k)
                before = e.draft_counts()
                assert gen(e, p, 96) == plain, (name, k)
                passes, drafted, accepted = (a - b for a, b in zip(e.draft_counts(), before, strict=True))
                assert passes > 0 and drafted >= accepted > 0, (name, k, passes, drafted, accepted)
            e.set_draft(None, 0)
    finally:
        e.close()


def test_draft_speculation_past_the_stored_rows(prompts, tmp_path):
    rope = tmp_path / "draft.rope16640.bin"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools/rope_extend.py"), DRAFT, "16640", str(rope)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    os.environ["CARTHAGE_ROPE_TABLE"] = f"{TARGET_ROPE}:{rope}"
    try:
        e = native_dense.NativeDense(TARGET, max_len=16640)
        try:
            p = prompts["code"][:16000]
            plain = gen(e, p, 64)
            e.set_draft(DRAFT, 4)  # loads at the target's max_len under the same list
            assert gen(e, p, 64) == plain
            assert e.draft_counts()[2] > 0
        finally:
            e.close()
    finally:
        os.environ.pop("CARTHAGE_ROPE_TABLE", None)


def test_spec_detail_closes_the_token_identity(prompts):
    """N5 E68: cdense_spec_detail's plain steps, draft decode steps and merges account for every token and drafted token:
    tokens = 1 + sum over passes (accepted + 1) + plain steps, less at most the last pass's cut (max_new); each pass
    drafts K = its DC1 merge (one token) + its one-row decode steps."""
    e = native_dense.NativeDense(TARGET, max_len=2048)
    try:
        e.set_draft(DRAFT, 0)
        p = prompts["code"][:900]
        s0 = e.spec_detail()
        n = len(gen(e, p, 64))
        s1 = e.spec_detail()
        assert s1["plain_steps"] - s0["plain_steps"] == n - 1 and s1["draft_decode_steps"] == s0["draft_decode_steps"]
        k = 4
        e.set_draft(None, k)
        d0, s0 = e.draft_counts(), e.spec_detail()
        n = len(gen(e, p, 96))
        passes, drafted, accepted = (a - b for a, b in zip(e.draft_counts(), d0, strict=True))
        s1 = e.spec_detail()
        ds = {f: s1[f] - s0[f] for f in s1}
        cut = 1 + accepted + passes + ds["plain_steps"] - n
        assert 0 <= cut <= k, (n, passes, accepted, ds)
        assert drafted == ds["draft_decode_steps"] + ds["draft_merges"] and ds["draft_merges"] > 0, (drafted, ds)
        assert ds["draft_catchup_rows"] >= 0
    finally:
        e.close()
