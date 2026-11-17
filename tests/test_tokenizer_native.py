"""ROADMAP R1: the native tokenizer (native/tokenizer.h, driven through build/tokenize) against HF `tokenizers`, token for
token, on the evaluation corpora, source code, chat-formatted text, every code point in several contexts, random
adversarial strings and special-token edges; decoding of arbitrary id sequences (partial UTF-8 included). CPU only."""
import json
import os
import random
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/tokenize"
ARCHIVE = Path("/models/carthage-archive/models")
TOKENIZERS = {
    "qwen3": ROOT / "models/hf/Qwen3-0.6B/tokenizer.json",
    "qwen2.5": ARCHIVE / "Qwen2.5-1.5B-Instruct/tokenizer.json",
    "llama3": ARCHIVE / "Llama-3.2-1B-Instruct/tokenizer.json",
    "olmo2": ARCHIVE / "OLMo-2-0425-1B-Instruct/tokenizer.json",
    "qwen3.5": ARCHIVE / "KAT-Coder-V2.5-Dev/tokenizer.json",  # N5 G438: \\p{M} in the split pattern's letter classes
}
hf = pytest.importorskip("tokenizers")


@pytest.fixture(scope="module", autouse=True)
def built():
    subprocess.run(["make", "-s", "build/tokenize"], cwd=ROOT, check=True)


def native(path, mode, items, flag=None):
    argv = [str(BIN), str(path), mode] + ([flag] if flag else [])
    p = subprocess.run(argv, input=json.dumps(items, ensure_ascii=False), capture_output=True, text=True, timeout=1200)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def params():
    return [pytest.param(k, marks=pytest.mark.skipif(not v.exists(), reason=f"{v} not on this machine"))
            for k, v in TOKENIZERS.items()]


def texts():
    out = []
    for f in ("wikitext2-test.raw", "wikitext2-valid.raw", "carthage-source-eval.raw"):
        lines = (ROOT / "data" / f).read_text().split("\n")
        out += ["\n".join(lines[i:i + 40]) for i in range(0, len(lines), 40)]
    for f in sorted((ROOT / "native").glob("*.h"))[:6] + sorted((ROOT / "tools").glob("*.py"))[:20]:
        out.append(f.read_text())
    out += ["<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nWhat is 12 * 34?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n408<|im_end|>",
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>",
            "<|im_start|><|im_start|>x<|im_end", "<|im_sta", "a<|endoftext|>b", " <|endoftext|> ", "\n\n<|im_end|>\n\n"]
    # one very long piece each (the BPE merge must stay O(n log n)): letters, a repeated pair, accents, CJK
    out += ["a" * 100000, "ab" * 50000, "\u00e9" * 30000, "".join(chr(0x4E00 + i % 500) for i in range(60000))]
    return out


def adversarial():
    rnd = random.Random(1)
    pool = [" ", "  ", "   ", "\n", "\r\n", "\r", "\t", "\x0b", "\x0c", "\x85", "\xa0", "\u1680", "\u2003",
            "\u2028", "\u2029", "\u202f", "\u3000", "\x1c", "\u200b", "\ufeff", "'s", "'S", "'ll", "'LL", "'Re",
            "'ve", "'m", "'D", "'t", "'", "'\u017f", "'\u212a", "a", "Z\xe9", "\xdf", "\u0130", "\u01c5",
            "123456789", "\u0663\u0664", "\u216b", "\xbd", "x", ".", "...", "!?", "\u2014", "\xab\xbb",
            "\u4e2d\u6587", "\u65e5\u672c\u8a9e", "\ud55c\uad6d\uc5b4",
            "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac", "\U0001f600",
            "\U0001f468\u200d\U0001f469\u200d\U0001f467", "\U0001f1f9\U0001f1f3", "e\u0301", "\u0301",
            "\u1100\u1161", "\u0928\u093c", "\ufb01", "\u03a9", "\xc5", "\u212b", "<|im_start|>", "<|endoftext|>",
            "<", "|", "\x00", "\x7f", "\U0010fffd", "\U000105d2\u0307", "\u1c89", "\ua7cb"]
    out = ["".join(rnd.choice(pool) for _ in range(rnd.randint(1, 16))) for _ in range(6000)]
    for cp in range(0x110000):  # every code point in context, as the split pattern sees it
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        out.append(rnd.choice(("a{}b", " {}x", "{}\n", "'{}", "1{}2", "{}{}", " {} {}  y", "{}")).format(c, c, c))
    return out


@pytest.mark.parametrize("name", params())
def test_encode_matches_hf_token_for_token(name):
    path = TOKENIZERS[name]
    ref = hf.Tokenizer.from_file(str(path))
    items = texts() + adversarial()
    for flag, special in ((None, True), ("--no-special", False)):
        got = native(path, "encode", items, flag)
        want = [e.ids for e in ref.encode_batch(items, add_special_tokens=special)]
        bad = [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b]
        assert not bad, f"{name} {flag}: {len(bad)} / {len(items)} differ, first {items[bad[0]]!r}: {got[bad[0]]} vs {want[bad[0]]}"


@pytest.mark.parametrize("name", params())
def test_decode_matches_hf_on_arbitrary_ids(name):
    path = TOKENIZERS[name]
    ref = hf.Tokenizer.from_file(str(path))
    rnd = random.Random(2)
    V = ref.get_vocab_size()
    seqs = [[rnd.randrange(V) for _ in range(rnd.randint(1, 24))] for _ in range(4000)]
    seqs += [e.ids for e in ref.encode_batch(texts()[:200])]
    seqs += [[i] for i in range(0, V, 7)]  # single tokens: lone UTF-8 lead / continuation bytes included
    for flag, skip in ((None, False), ("--skip-special", True)):
        got = native(path, "decode", seqs, flag)
        want = ref.decode_batch(seqs, skip_special_tokens=skip)
        bad = [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b]
        assert not bad, f"{name} {flag}: {len(bad)} differ, first {seqs[bad[0]]}: {got[bad[0]]!r} vs {want[bad[0]]!r}"


def test_unicode_tables_are_the_measured_versions_and_regenerate_identically():
    """Categories from UnicodeData.txt 16.0.0, NFC from unicodedata 15.0.0 (tools/gen_unicode_tables.py says why)."""
    h = (ROOT / "native/unicode_tables.h").read_text()
    assert 'kCategoryVersion = "16.0.0"' in h and 'kNfcVersion = "15.0.0"' in h
    ucd = os.environ.get("CARTHAGE_UCD_16")  # the pinned UnicodeData.txt, if this machine has it
    if ucd and unicodedata.unidata_version == "15.0.0":
        assert subprocess.run([sys.executable, str(ROOT / "tools/gen_unicode_tables.py"), ucd, "--check"]).returncode == 0


def test_unsupported_configurations_are_refused(tmp_path):
    base = json.loads(TOKENIZERS["qwen3"].read_text())
    for mutate, msg in ((lambda t: t.__setitem__("normalizer", {"type": "NFKC"}), "unsupported normalizer"),
                        (lambda t: t["pre_tokenizer"]["pretokenizers"][0]["pattern"].__setitem__("Regex", "\\s+"),
                         "unsupported split pattern"),
                        (lambda t: t["model"].__setitem__("byte_fallback", True), "byte_fallback"),
                        (lambda t: t["added_tokens"][0].__setitem__("single_word", True), "single_word"),
                        (lambda t: t["decoder"].__setitem__("type", "WordPiece"), "unsupported decoder")):
        t = json.loads(json.dumps(base))
        mutate(t)
        p = tmp_path / "t.json"
        p.write_text(json.dumps(t))
        r = subprocess.run([str(BIN), str(p), "encode"], input="[]", capture_output=True, text=True)
        assert r.returncode == 1 and msg in r.stderr, (msg, r.stderr)


def _mutated(tmp_path, mutate):
    t = json.loads(TOKENIZERS["qwen3"].read_text())
    mutate(t)
    p = tmp_path / "t.json"
    p.write_text(json.dumps(t, ensure_ascii=False))
    return p


def test_added_token_flags_match_hf_on_mutated_files(tmp_path):
    """normalized / lstrip / rstrip added tokens (none of the shipped files uses them) through both implementations."""
    def add(t):
        n = max(x["id"] for x in t["added_tokens"]) + 1  # contiguous: HF renumbers a gap
        t["added_tokens"] += [
            {"id": n, "content": "e\u0301x", "single_word": False, "lstrip": False, "rstrip": False, "normalized": True,
             "special": False},
            {"id": n + 1, "content": "<L>", "single_word": False, "lstrip": True, "rstrip": False, "normalized": False,
             "special": True},
            {"id": n + 2, "content": "<R>", "single_word": False, "lstrip": False, "rstrip": True, "normalized": False,
             "special": True},
            {"id": n + 3, "content": "<LR>", "single_word": False, "lstrip": True, "rstrip": True, "normalized": False,
             "special": False}]
    p = _mutated(tmp_path, add)
    ref = hf.Tokenizer.from_file(str(p))
    items = ["caf\u00e9x", "cafe\u0301x", "a  <L>b", "a<R>   b", " \u3000<LR>\n x", "<L><R><LR>", "e\u0301", "\u00e9x\u00e9x",
             "x <L> <R> <LR> y", "\n<L>\n", "<R>"]
    rnd = random.Random(3)
    items += ["".join(rnd.choice(["<L>", "<R>", "<LR>", " ", "  ", "\n", "e", "\u0301", "x", "\u00e9", "a"])
                      for _ in range(rnd.randint(1, 10))) for _ in range(3000)]
    got = native(p, "encode", items)
    want = [e.ids for e in ref.encode_batch(items)]
    bad = [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b]
    assert not bad, f"{len(bad)} differ, first {items[bad[0]]!r}: {got[bad[0]]} vs {want[bad[0]]}"


def test_inconsistent_ids_and_nested_templates_are_refused(tmp_path):
    def dup(t):
        t["added_tokens"].append(dict(t["added_tokens"][0], content="<other>"))
    def over_vocab(t):
        t["added_tokens"].append(dict(t["added_tokens"][0], id=100, content="<other>"))
    def huge(t):
        t["model"]["vocab"]["\u0120zzzz"] = 2**31 - 1
    def nested(t):
        tp = {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}], "pair": [],
              "special_tokens": {}}
        t["post_processor"] = {"type": "Sequence", "processors": [tp, {"type": "Sequence", "processors": [tp]}]}
    def gap(t):
        t["added_tokens"].append(dict(t["added_tokens"][0], id=max(x["id"] for x in t["added_tokens"]) + 5,
                                      content="<gap>"))
    def nxt(t):
        return max(x["id"] for x in t["added_tokens"]) + 1

    def in_vocab(t):  # HF would give it the vocabulary's id 64
        t["added_tokens"].append(dict(t["added_tokens"][0], id=nxt(t), content="a"))

    def same_content(t):
        t["added_tokens"].append(dict(t["added_tokens"][0], id=nxt(t)))

    def hole(t):
        k = next(iter(t["model"]["vocab"]))
        t["model"]["vocab"][k] = len(t["model"]["vocab"]) + 3

    def template_id(t):
        t["post_processor"] = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "X", "type_id": 0}},
                               {"Sequence": {"id": "A", "type_id": 0}}], "pair": [],
                               "special_tokens": {"X": {"id": "X", "ids": [1 << 24], "tokens": ["X"]}}}

    def long_added(t):
        t["added_tokens"].append(dict(t["added_tokens"][0], id=nxt(t), content="<" + "a" * 300 + ">"))
    for mutate, msg in ((dup, "share an id"), (over_vocab, "differs from its vocabulary entry"),
                        (huge, "out of range"), (nested, "nested post_processor"), (gap, "not the next free id"),
                        (in_vocab, "is vocabulary entry 64"), (same_content, "share a content"),
                        (hole, "not 0 .. size - 1"), (template_id, "template id outside"),
                        (long_added, "added token length")):
        r = subprocess.run([str(BIN), str(_mutated(tmp_path, mutate)), "encode"], input="[]", capture_output=True, text=True)
        assert r.returncode == 1 and msg in r.stderr, (msg, r.stderr)
