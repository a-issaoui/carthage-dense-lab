"""N1 gates at long context (declared 2026-11-03, before the run): with a CARTHAGE_ROPE_TABLE sidecar, at max_len =
the native length.
(1) Exactness: the served speculative modes give plain greedy's tokens past the stored RoPE rows: prompt lookup (-8,
    ngram 3), the longest-suffix lookup (-16, ngram 0) and predicted outputs (the true output; an edited copy), 128
    tokens after prompts of 16,000 and 32,000 tokens of source code (copy-heavy: the drafts run) and of WikiText-2.
    The lookup passes must be > 0 on the code prompts (the verify path ran at those positions). Any mismatch fails.
(2) Needle sanity: a pass key sentence at depths 10% / 50% / 90% of WikiText-2 haystacks of 16,000 and 32,000 tokens,
    then "What is the pass key? The pass key is"; 8 greedy tokens must contain the key. Passes at >= 5 of 6.
Exit 0 both pass, 1 exactness fails, 2 only the needle fails. Needs the GPU; run under tools/measuring_lock.py run --.
  python3 research/n1/long_gates.py CBIN SIDECAR NATIVE_LEN TOKENIZER_DIR OUT.txt
"""
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402
from runtime.native_tokenizer import NativeTokenizer  # noqa: E402

LENGTHS = (16000, 32000)
NEW = 128


def gen(e, ids, n, **kw):
    out = []
    e.stream(ids, n, on_token=lambda t: out.append(t) or True, **kw)
    return out


def counted(e, fn):
    before = e.lookup_counts()
    toks = fn()
    return toks, tuple(a - b for a, b in zip(e.lookup_counts(), before, strict=True))


def exactness(e, name, ids, log):
    t0 = time.time()
    plain = gen(e, ids, NEW, lookup=0)
    runs = {"lookup -8 ngram 3": lambda: gen(e, ids, NEW, lookup=-8)}

    def suffix():
        e.set_lookup(-16, 0)
        try:
            return gen(e, ids, NEW)
        finally:
            e.set_lookup(0)
    runs["lookup -16 ngram 0"] = suffix
    edited = plain[:20] + [plain[0]] * 3 + plain[30:]
    runs["prediction = output"] = lambda: gen(e, ids, NEW, lookup=0, prediction=plain)
    runs["prediction = edited"] = lambda: gen(e, ids, NEW, lookup=0, prediction=edited)
    ok, lookup_passes = True, 0
    for what, fn in runs.items():
        toks, (passes, drafted, accepted) = counted(e, fn)
        same = toks == plain
        ok &= same
        if what.startswith("lookup"):
            lookup_passes += passes
        log(f"  {name} {len(ids):>6}: {what:<20} {'==' if same else '!='} plain; passes {passes}, drafted {drafted}, "
            f"accepted {accepted}")
    log(f"  {name} {len(ids):>6}: 5 runs in {time.time() - t0:.0f} s")
    return ok, lookup_passes


def needle(e, tok, hay, n, depth, key, log):
    note = tok.encode(f" The pass key is {key}. Remember it. The pass key is {key}. ", add_special_tokens=False)
    ask = tok.encode("\n\nWhat is the pass key? The pass key is", add_special_tokens=False)
    body = n - len(note) - len(ask)
    at = int(body * depth)
    ids = hay[:at] + note + hay[at:body] + ask
    text = tok.decode(gen(e, ids, 8, lookup=0))
    found = str(key) in text
    # N5 G46: the gate stays strict (comparable with every earlier run); a digit-grouped answer ("70,000" for 70000)
    # is also reported, as a separate normalised score
    norm = str(key) in normalise_number(text)
    log(f"  needle {len(ids):>6} depth {depth:.0%}: {'found' if found else 'found (normalised)' if norm else 'MISSED'} "
        f"{text!r}")
    return found, norm


def normalise_number(text):
    """Thousands separators between digit groups removed: '70,000' and '70 000' -> '70000'."""
    return re.sub(r"(?<=\d)[,\s](?=\d{3}(?!\d))", "", text)


def main(cbin, sidecar, native, tok_dir, out_path):
    lines = []

    def log(s):
        lines.append(s)
        print(s, flush=True)
    os.environ["CARTHAGE_ROPE_TABLE"] = sidecar
    try:
        e = native_dense.NativeDense(cbin, max_len=int(native))
    finally:
        os.environ.pop("CARTHAGE_ROPE_TABLE", None)
    tok = NativeTokenizer(tok_dir)
    code = tok.encode(open(ROOT / "data/carthage-source-eval.raw").read(), add_special_tokens=False)
    wt2 = tok.encode(open(ROOT / "data/wikitext2-test.raw").read(), add_special_tokens=False)
    assert len(code) >= max(LENGTHS) and len(wt2) >= max(LENGTHS), (len(code), len(wt2))
    log(f"{cbin}: max_len {native}, sidecar {sidecar}")
    try:
        exact, code_passes = True, []
        for n in LENGTHS:
            for name, src in (("code", code), ("wt2", wt2)):
                ok, passes = exactness(e, name, src[:n], log)
                exact &= ok
                if name == "code":
                    code_passes.append(passes)
        ran = all(p > 0 for p in code_passes)
        log(f"(1) exactness: {'PASS' if exact and ran else 'FAIL'} (all speculative runs == plain: {exact}; lookup "
            f"passes on the code prompts {code_passes})")
        res = [needle(e, tok, wt2, n, d, 70000 + 1237 * i, log)
               for i, (n, d) in enumerate((n, d) for n in LENGTHS for d in (0.1, 0.5, 0.9))]
        found, norm = sum(f for f, _ in res), sum(n_ for _, n_ in res)
        log(f"(2) needle: {found} / 6 -> {'PASS' if found >= 5 else 'FAIL'} (normalised numbers: {norm} / 6)")
    finally:
        e.close()
    open(out_path, "w").write("\n".join(lines) + "\n")
    sys.exit(0 if exact and ran and found >= 5 else 1 if not (exact and ran) else 2)


if __name__ == "__main__":
    main(*sys.argv[1:6])
