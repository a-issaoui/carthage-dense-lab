"""EC1 v1 prompt reuse and X5 H03 idle-time re-prefill: a reused or warmed prompt vs a fresh prefill must give identical
tokens AND bit-identical vocab logits after the prefill and after every one of 64 decode steps, for alignments 64 and
512; the chosen boundary k is asserted against an independent statement of the rule; the tail-rule mutant fails on its
deterministic case; invalidation after a callback stop / an error. Rebuilt in this repository from the EC1 v1 suite
(PREREG_EC1V1 acceptance 1-3 + Amendment 1). Qwen2.5 1.5B and 3B. GPU: run under tools/measuring_lock.py run --."""
import hashlib
import json
import os
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from runtime import native_dense  # noqa: E402
from runtime.engine import resolve_model_path  # noqa: E402

MODELS = {"1.5b": ("models/cbin/qwen2.5-1.5b-m0.cbin", "Qwen/Qwen2.5-1.5B-Instruct"),
          "3b": ("models/cbin/qwen2.5-3b-m0.cbin", "Qwen/Qwen2.5-3B-Instruct")}
# pinned snapshots of docs/ROADMAP.md and docs/HWTUNE.md as of a3fc500 (N5 G37: a doc edit must not change test inputs)
TEXT_A, TEXT_B = "tests/data/prompt_text_a.md", "tests/data/prompt_text_b.md"
MAX_LEN, STEPS, EOS = 2048, 64, (151645, 151643)


def expected_k(prev, new, align):
    """The rule, stated independently: largest multiple of align <= LCP (and < len(new)) such that every re-prefilled
    row keeps its fresh kernel class (GEMM iff its fresh 512-chunk has > 16 rows) when [k, n) is cut at multiples of 512."""
    n = len(new)
    lcp = 0
    while lcp < min(len(prev), n - 1) and prev[lcp] == new[lcp]:
        lcp += 1

    def fresh_gemm(r):
        c0 = r // 512 * 512
        return min(n, c0 + 512) - c0 > 16
    for k in range(lcp // align * align, 0, -align):
        good, s = True, k
        while s < n and good:
            e = min(n, (s // 512 + 1) * 512)
            good = all(fresh_gemm(r) == (e - s > 16) for r in range(s, e))
            s = e
        if good:
            return k
    return 0


@pytest.fixture(scope="module", params=sorted(MODELS))
def model(request):
    cbin, hf = MODELS[request.param]
    for p in (os.path.join(ROOT, cbin), native_dense.LIB):
        assert os.path.exists(p), f"missing {p}"  # fail, not skip (ROADMAP V7)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(resolve_model_path(hf))
    e = native_dense.NativeDense(os.path.join(ROOT, cbin), max_len=MAX_LEN)
    yield e, tok
    e.close()


@pytest.fixture(scope="module")
def eng(model):
    return model[0]


@pytest.fixture(scope="module")
def stream_ids(model):
    tok = model[1]
    a, b = (tok(open(os.path.join(ROOT, p)).read())["input_ids"] for p in (TEXT_A, TEXT_B))
    assert len(a) >= 1900 and len(b) >= 1900
    return a[:1900] + b[:1900]  # [0, 1900): stream A; [1900, 3800): an unrelated stream that diverges at once


FORENSICS = os.path.join(ROOT, "research/x5/results/forensics")
_LAST = {}  # the logits bytes of the last reused() call, for forensics on a mismatch
XDET_CAP = 16384  # N5 E52's trace: the 3B's 36 layers x ~11 stage points x the prefill passes of a 2,048-row prompt


def traced(eng, ids, steps):
    """debug_generate with N5 E52's layer trace (the path unchanged: tests/test_xdet.py); the trace kept in _LAST, so a
    mismatching run carries its own record into forensic()."""
    eng.xdet_begin(XDET_CAP)
    try:
        out = eng.debug_generate(ids, steps)
    finally:
        _LAST["xdet"] = eng.xdet_read()
    return out


def first_mark(a, b):
    """The first (index, layer, stage) where two traces of the same rows differ, or None."""
    if a is None or b is None:
        return None
    i = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    if i is None:
        return None if len(a) == len(b) else {"index": min(len(a), len(b)), "layer": None, "stage": "length"}
    return {"index": i, "layer": a[i][0], "stage": a[i][1]}


def step_hashes(lg):
    n = len(lg) // (STEPS + 1)
    return [hashlib.sha256(lg[i * n:(i + 1) * n]).hexdigest()[:16] for i in range(STEPS + 1)]


def forensic(eng, label, ids, ref, toks, lg, k=None, replay=None):
    """On an exactness mismatch, before the assert fails: keep the evidence (open issue in research/x5/PLAN.md, a
    one-off 3B cold-prefill logit difference). Re-runs the cold reference twice to tell which side was the outlier,
    records the first diverging decode step, the ids, tokens, identities and the GPU state. replay() re-runs a reused
    request's own sequence and returns its (tokens, logits), its trace in _LAST: the same suffix rows, so its marks
    are the outlier's tensors (N5 E52's third occurrence, queue 48, had no comparable trace)."""
    got_trace = _LAST.get("xdet")
    reruns = []
    for _ in range(2):
        eng.set_reuse(0)
        _, t, rl = traced(eng, ids, STEPS)
        reruns.append({"tokens": t, "hash": hashlib.sha256(rl).hexdigest(), "steps": step_hashes(rl),
                       "xdet": _LAST["xdet"]})
    replays = []
    for _ in range(2):
        if replay:
            t, rl = replay()
            replays.append({"tokens": t, "hash": hashlib.sha256(rl).hexdigest(), "xdet": _LAST["xdet"]})
    got = step_hashes(lg) if lg is not None else None
    first = next((i for i, (a, b) in enumerate(zip(got, reruns[0]["steps"], strict=True)) if a != b), None) if got else None
    smi = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw,pstate",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    rec = {"label": label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "ids": list(ids),
           "ref": {"tokens": ref[0], "hash": ref[1]},
           "got": {"tokens": toks, "hash": hashlib.sha256(lg).hexdigest() if lg is not None else None, "steps": got},
           "reruns": reruns, "first_diverging_step_vs_rerun0": first,
           # N5 E52: where the outlier left the re-runs, mark by mark (the reuse path's trace covers only the rows it
           # prefilled, so a reused request is compared from its own first pass)
           # compared only when the request reused nothing: a reused request prefilled a suffix, its cold re-runs the
           # whole prompt, so their marks are other tensors (Codex xdet r1 #2)
           "xdet_got": got_trace, "rows_reused": k,
           "first_diverging_mark_vs_rerun0": first_mark(got_trace, reruns[0]["xdet"]) if k == 0 else None,
           "reruns_trace_equal": reruns[0]["xdet"] == reruns[1]["xdet"],
           "replays": replays,
           "first_diverging_mark_vs_replay0": first_mark(got_trace, replays[0]["xdet"]) if replays else None,
           "replays_trace_equal": replays[0]["xdet"] == replays[1]["xdet"] if replays else None,
           "outlier": ("got" if all(r["hash"] == ref[1] for r in reruns) else
                       "ref" if lg is not None and all(r["hash"] == hashlib.sha256(lg).hexdigest() for r in reruns)
                       else "unclear"),
           "identity": native_dense.current_identity(), "gpu": smi,
           "env": {k: v for k, v in os.environ.items() if k.startswith(("OMP_", "CARTHAGE_", "CUDA_"))}}
    os.makedirs(FORENSICS, exist_ok=True)
    path = os.path.join(FORENSICS, f"ec1v1_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(rec, f)
    return path


def check(eng, label, ids, ref, toks, lg, k=None, replay=None):
    h = hashlib.sha256(lg).hexdigest()
    if (toks, h) != ref:
        path = forensic(eng, label, ids, ref, toks, lg, k, replay)
        pytest.fail(f"{label} differs from fresh (forensics: {path})")


def fresh(eng, ids):
    eng.set_reuse(0)
    k, toks, lg = eng.debug_generate(ids, STEPS)
    assert k == 0
    return toks, hashlib.sha256(lg).hexdigest()


def reused(eng, prev, new, align, unsafe=False):
    eng.set_reuse(align, unsafe_tail=unsafe)
    eng.debug_generate(prev, 1)  # leaves prev's prompt reusable
    k, toks, lg = traced(eng, new, STEPS)
    eng.set_reuse(0)
    _LAST["lg"], _LAST["toks"] = lg, toks
    return k, toks, hashlib.sha256(lg).hexdigest()


def cases(s):
    """(name, prev, new): synthetic id prompts from real text; `other` diverges after the LCP."""
    a, other = s[:1900], s[1900:]
    out = [("exact prefix +40", a[:300], a[:340]), ("divergent first token", a[:300], other[:300]),
           ("shorter prompt", a[:600], a[:450]), ("long > 1024 (A 512 hit)", a[:1100], a[:1090] + other[:30]),
           ("max context", a[:MAX_LEN - STEPS - 10], a[:MAX_LEN - STEPS - 1])]
    for L in (63, 64, 65, 511, 512, 513):
        out.append((f"LCP {L}", a[:L] + other[:200], a[:L] + other[1000:1050]))
    for tail in (16, 17, 18):  # fresh last chunk of `tail` rows after 512
        out.append((f"n = 512 + {tail}", a[:700], a[:512] + other[:tail]))
    out.append(("n = 520, LCP 515 (fresh short last chunk)", a[:700], a[:515] + other[:5]))
    out.append(("n = 586, LCP 580 (tail rule chooses 512)", a[:700], a[:580] + other[:6]))
    return out


@pytest.mark.parametrize("align", [64, 512])
def test_boundary_cases_exact(eng, stream_ids, align):
    hits, rows = 0, []
    for name, prev, new in cases(stream_ids):
        ref = fresh(eng, new)
        k, toks, _ = reused(eng, prev, new, align)
        assert k == expected_k(prev, new, align), f"{name}: k {k} != rule {expected_k(prev, new, align)}"
        check(eng, f"{name} align {align} (k {k})", new, ref, toks, _LAST["lg"], k,
              lambda prev=prev, new=new: (reused(eng, prev, new, align)[1], _LAST["lg"]))
        hits += k > 0
        rows.append((name, k))
    assert hits >= (3 if align == 512 else 8), f"too few verified reuse hits: {rows}"
    if align == 512:
        assert dict(rows)["long > 1024 (A 512 hit)"] == 1024


def test_mutant_tail_rule_caught(eng, stream_ids):
    """Without the kernel-class rule, A 64 on n 586 / LCP 580 reuses k 576 -> a 10-row tail on the row-wise kernels where
    a fresh prefill ran them in a 74-row GEMM chunk: logits must differ."""
    a, other = stream_ids[:1900], stream_ids[1900:]
    prev, new = a[:700], a[:580] + other[:6]
    ref = fresh(eng, new)
    k, _, h = reused(eng, prev, new, 64, unsafe=True)
    assert k == 576 and len(new) - k <= 16
    assert h != ref[1], "mutant not caught: a <= 16-row tail gave identical logits"
    # the forensics path itself, on this known mismatch: the reused run is the outlier, from the prefill logits on
    with open(forensic(eng, "mutant self-test", new, ref, _LAST["toks"], _LAST["lg"])) as f:
        rec = json.load(f)
    os.remove(f.name)
    assert rec["outlier"] == "got" and rec["first_diverging_step_vs_rerun0"] == 0 and rec["identity"]["device_cc"] > 0


def test_invalidation(eng, stream_ids):
    a = stream_ids[:1200]
    eng.set_reuse(64)
    seen = []
    eng.stream(a[:600], 8, on_token=lambda t: seen.append(t) or len(seen) < 2)  # callback stop
    k, toks, lg = eng.debug_generate(a[:640], STEPS)
    h = hashlib.sha256(lg).hexdigest()
    # N5 G340: a callback stop keeps the prompt reusable (rows [0, n) are its prefill; decode rows sit above n)
    assert k == expected_k(a[:600], a[:640], 64) > 0
    with pytest.raises(RuntimeError):
        eng.stream([10**9], 4)  # bad token -> error
    k2, _, _ = eng.debug_generate(a[:680], 1)
    assert k2 == 0, "an error must invalidate the cached prompt"
    _, st = eng.stream(a[:700], 4)
    assert st["reused"] > 0 and st["finish"] == "length"
    eng.set_reuse(0)
    assert (toks, h) == fresh(eng, a[:640])


@pytest.mark.parametrize("stop_after", [1, 2])
def test_g340_callback_stop_after_some_tokens_reuses_exactly(eng, stream_ids, stop_after):
    """N5 G340 (Codex): a callback stop after 0, 1 or several tokens leaves only the prompt reusable, exactly."""
    a = stream_ids[:1200]
    for cut in (1, 3, 9):
        eng.set_reuse(64)
        seen = []
        _, st = eng.stream(a[:700], 16, on_token=lambda t, seen=seen, cut=cut: seen.append(t) or len(seen) < cut)
        assert st["finish"] == "callback" and st["emitted"] == cut
        k, toks, lg = eng.debug_generate(a[:700 + 64 * stop_after], STEPS)
        assert k == expected_k(a[:700], a[:700 + 64 * stop_after], 64) > 0
        eng.set_reuse(0)
        assert (toks, hashlib.sha256(lg).hexdigest()) == fresh(eng, a[:700 + 64 * stop_after])


@pytest.mark.parametrize("groups", [0, 1, 2])
def test_g410_a_stopped_prefill_keeps_its_whole_groups_exactly(eng, stream_ids, groups):
    """N5 G410: a prefill stopped before group `groups` returns no token (finish 'callback'), and the next request
    reuses only the rows done (whole 512-row pieces) with tokens and logits equal to a fresh prefill's."""
    a = stream_ids[:1700]
    eng.set_reuse(64)
    eng.stream(a[1000:1100], 1)  # a record with nothing in common: the stopped request starts from row 0
    eng.set_stop_after(groups)
    try:
        n, st = eng.stream(a, 8)
    finally:
        eng.set_stop_after(-1)
    assert n == 0 and st["finish"] == "callback" and st["emitted"] == 0
    k, toks, lg = eng.debug_generate(a, STEPS)
    assert k == 512 * groups, k  # the dense models run one piece per group (no G366 d sharing)
    eng.set_reuse(0)
    assert (toks, hashlib.sha256(lg).hexdigest()) == fresh(eng, a)


def test_off_is_v0(eng, stream_ids):
    """Reuse off: the stream path is unchanged (prompt reused 0 always)."""
    eng.set_reuse(0)
    for _ in range(2):
        _, st = eng.stream(stream_ids[:300], 4)
        assert st["reused"] == 0


def test_warm_guards(eng, stream_ids):
    eng.set_reuse(0)
    with pytest.raises(RuntimeError, match="reuse"):
        eng.warm(stream_ids[:100])
    eng.set_reuse(64)
    with pytest.raises(RuntimeError):
        eng.warm([10**9])
    k, _, _ = eng.debug_generate(stream_ids[:200], 1)
    assert k == 0, "a failed warm must leave no cached prompt"
    with pytest.raises(RuntimeError):
        eng.warm(stream_ids[:MAX_LEN + 1])
    eng.set_reuse(0)


@pytest.mark.parametrize("align", [64, 512])
def test_warm_boundary_cases_exact(eng, stream_ids, align):
    """H03: warm(prev) after a decode left prev's answer rows in the cache (row-wise kernels), then `new`: equal to fresh,
    and k follows the rule against the warmed ids. The decode rows must be replaced, not reused."""
    def warmed(prev, new):
        eng.set_reuse(align)
        eng.stream(prev[:-40] if len(prev) > 80 else prev, 40)  # the cache now holds decode-written rows
        eng.warm(prev)
        out = traced(eng, new, STEPS)
        eng.set_reuse(0)
        return out

    hits = 0
    for name, prev, new in cases(stream_ids):
        ref = fresh(eng, new)
        k, toks, lg = warmed(prev, new)
        assert k == expected_k(prev, new, align), f"{name}: k {k} != rule {expected_k(prev, new, align)}"
        check(eng, f"{name} warmed align {align} (k {k})", new, ref, toks, lg, k,
              lambda prev=prev, new=new: warmed(prev, new)[1:])
        hits += k > 0
    assert hits >= (3 if align == 512 else 8)


CONVS = [["What is a hash table?", "How does it handle collisions?", "Give a Python example.", "What is its complexity?",
          "When is a tree better?", "Summarise in one sentence."],
         ["Plan a 3-day trip to Rome.", "Add a museum on day 2.", "What should I eat?", "Any tips for the metro?",
          "How much will it cost?", "Make it shorter."],
         ["Explain photosynthesis.", "What role does chlorophyll play?", "Why are leaves green?", "What about at night?",
          "How do cacti differ?", "Give me a quiz question."],
         ["Write a haiku about rain.", "Now one about snow.", "Combine them.", "Translate to French.",
          "Explain the syllables.", "Write a limerick instead."],
         ["What is TCP?", "And UDP?", "Which is better for games?", "What is QUIC?", "Is HTTP/3 using it?",
          "List three differences."],
         ["Help me debug: list index out of range.", "The list is empty.", "How to check that?",
          "Show a try/except version.", "Is that pythonic?", "Rewrite it cleanly."]]


def test_conversations_36_turns(model):
    """6 conversations x 6 turns of growing ChatML history (assistant turns = the fresh greedy replies): every reused
    turn == fresh, tokens and all 65 logit vectors, for both alignments; then H03: after each turn, warm(prompt + its
    reply tokens) and the next turn must still equal fresh while reusing at least as many rows as without warming."""
    eng, tok = model
    prompts = []
    for conv in CONVS:
        hist, row = [], []
        for msg in conv:
            hist.append({"role": "user", "content": msg})
            ids = list(tok.apply_chat_template(hist, add_generation_prompt=True))
            toks, h = fresh(eng, ids)
            row.append((ids, toks, h))
            reply = tok.decode([t for t in toks if t not in EOS], skip_special_tokens=True)
            hist.append({"role": "assistant", "content": reply})
        prompts.append(row)
    summary = {}
    for align in (64, 512):
        for h03 in (False, True):
            hits = rows = 0
            for row in prompts:
                eng.set_reuse(align)
                prev = None
                for i, (ids, toks, h) in enumerate(row):
                    k, t2, lg = traced(eng, ids, STEPS)
                    check(eng, f"align {align} h03 {h03} turn {i} (k {k})", ids, (toks, h), t2, lg, k)
                    assert k == (expected_k(prev, ids, align) if prev else 0), f"align {align} h03 {h03} turn {i}: k {k}"
                    hits += k > 0
                    rows += k
                    prev = ids
                    if h03:
                        prev = ids + [t for t in toks if t not in EOS]
                        eng.warm(prev)
                eng.set_reuse(0)
            summary[f"{align}{'+h03' if h03 else ''}"] = {"hits": hits, "rows": rows}
    assert summary["64"]["hits"] >= 20, summary  # turns 3-6 always share >= 64 rows of history (turn 1 is ~35 tokens)
    assert summary["64+h03"]["rows"] > summary["64"]["rows"], summary  # warming must add the answers' rows
    print("reuse per alignment:", json.dumps(summary))


def test_first_mark_names_the_first_differing_mark():
    """N5 E52's forensics on synthetic traces (CPU): equal, a stage change, a length change."""
    a = [(-1, "embedding", "01"), (0, "layer_input", "02"), (0, "attention", "03")]
    assert first_mark(a, list(a)) is None
    assert first_mark(a, a[:2] + [(0, "attention", "ff")]) == {"index": 2, "layer": 0, "stage": "attention"}
    short = first_mark(a, a[:2])
    assert short is not None and short["stage"] == "length" and first_mark(None, a) is None


def test_forensic_compares_a_reused_outlier_with_its_own_replay(tmp_path, monkeypatch):
    """N5 E52 (CPU, a fake engine): a reused request's trace is compared with its replay's, mark by mark; the cold
    re-runs (other rows) are not compared with it."""
    lg = bytes(STEPS + 1)
    mark = [(0, "layer_input", "aa"), (0, "attention", "bb")]

    class Fake:
        def set_reuse(self, *_a, **_k):
            pass

        def xdet_begin(self, _cap):
            pass

        def debug_generate(self, _ids, _steps):
            return 0, [1], lg

        def xdet_read(self):
            return [(0, "layer_input", "cold")]

    def replay():
        _LAST["xdet"] = list(mark)
        return [1], lg

    monkeypatch.setattr(sys.modules[__name__], "FORENSICS", str(tmp_path))
    monkeypatch.setattr(native_dense, "current_identity", lambda: {})
    _LAST["xdet"] = mark[:1] + [(0, "attention", "ff")]  # the outlier left the replay at its attention
    rec = json.load(open(forensic(Fake(), "case", [1, 2], ([2], "h"), [1], lg, 512, replay)))
    assert rec["first_diverging_mark_vs_replay0"] == {"index": 1, "layer": 0, "stage": "attention"}
    assert rec["replays_trace_equal"] is True and len(rec["replays"]) == 2
    assert rec["first_diverging_mark_vs_rerun0"] is None and rec["outlier"] == "ref"  # the fake re-runs equal got
    no = json.load(open(forensic(Fake(), "case", [1, 2], ([2], "h"), [1], lg, 0)))
    assert no["replays"] == [] and no["first_diverging_mark_vs_replay0"] is None
