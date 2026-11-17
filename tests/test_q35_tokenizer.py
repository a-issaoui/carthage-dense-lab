"""N35 KAT stage 3 (N5 G435, G437 a, G438): the tokenizer and chat template of the qwen3_5_moe family (KAT-Coder-V2.5-Dev)
through the native blocks every family shares (native/tokenizer.h, native/chat_template.h, native/anthropic_map.h),
against references transformers 5.x wrote once (tests/fixtures/q35_tokenizer, tools/make_q35_tok_fixtures.py):

  token ids      every fixture text (code, Unicode with combining marks, whitespace runs, every added token, tool-call
                 markup, thinking tags), the seven added tokens only tokenizer_config.json declares included
  rendered text  byte-equal prompts: system + user, multi-turn, tools, tool call + result turns, a later system message,
                 enable_thinking, preserve_thinking, add_generation_prompt both ways; the template's refusals refuse
  serving        chat_template.jinja wins over tokenizer_config.json's copy (transformers' rule; KAT's two differ), the
                 stop ids of generation_config.json, the thinking split of generated text

CPU only: host-built drivers, no CUDA library is loaded. The checkpoint's tokenizer files are read as data; its weights
are never opened. Tests that need the checkpoint skip without it."""
import ctypes
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures/q35_tokenizer"
MODEL = Path("/models/carthage-archive/models/KAT-Coder-V2.5-Dev")
TOKENS = json.loads((FIX / "tokens.json").read_text(encoding="utf-8"))
CHAT = json.loads((FIX / "chat.json").read_text(encoding="utf-8"))
needs_model = pytest.mark.skipif(not (MODEL / "tokenizer.json").exists(), reason=f"{MODEL} not on this machine")


@pytest.fixture(scope="module", autouse=True)
def built():
    subprocess.run(["make", "-s", "build/tokenize", "build/chat_template", "build/anthropic_map", "build/libctok_host.so"],
                   cwd=ROOT, check=True)


def run(binary, argv, payload):
    p = subprocess.run([str(ROOT / "build" / binary), *argv], input=json.dumps(payload, ensure_ascii=False),
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def tokenize(mode, items, *flags, config=True):
    cfg = [f"--config={MODEL / 'tokenizer_config.json'}"] if config else []
    return run("tokenize", [str(MODEL / "tokenizer.json"), mode, *flags, *cfg], items)


def differing(got, want, items):
    bad = [i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b]
    return f"{len(bad)} / {len(items)} differ, first {items[bad[0]]!r}: {got[bad[0]]!r} vs {want[bad[0]]!r}" if bad else ""


# ---- the fixtures themselves

def test_fixtures_carry_no_host_detail_and_cover_the_gate():
    for f in ("tokens.json", "chat.json"):
        raw = (FIX / f).read_text(encoding="utf-8")
        assert not re.search(r"/home/|/models/|/tmp/|@gmail|aimenshili|claude-1000|sk-[A-Za-z0-9]{8}|hf_[A-Za-z0-9]{8}", raw), f
    assert TOKENS["meta"] == CHAT["meta"] and TOKENS["meta"]["class"] == "Qwen3_5Tokenizer"
    added = dict(TOKENS["added"])
    assert len(added) == 33 and TOKENS["meta"]["vocab"] == 248077  # 26 in tokenizer.json + 7 from the config
    texts = [e["text"] for e in TOKENS["encode"]]
    assert all(any(t == c for t in texts) for c in added)  # every added token, alone
    assert any("́" in t for t in texts) and any("<think>" in t for t in texts) and any("<function=" in t for t in texts)
    names = {c["name"] for c in CHAT["cases"]}
    assert {"system_user", "multi_turn", "tools_declared", "tool_loop", "later_system", "multi_turn_reasoning"} <= names
    kws = {json.dumps(c["kwargs"], sort_keys=True) for c in CHAT["cases"]}
    assert {'{"enable_thinking": false}', '{"enable_thinking": true}', '{"preserve_thinking": true}', "{}"} <= kws
    assert {c["add_generation_prompt"] for c in CHAT["cases"]} == {True, False}


@needs_model
def test_fixtures_were_written_from_this_checkpoint():
    for f, want in TOKENS["meta"]["sha256"].items():
        assert hashlib.sha256((MODEL / f).read_bytes()).hexdigest() == want, f"{f} changed: regenerate the fixtures"


# ---- Unicode classes of the split pattern

def _header_ranges(name):
    h = (ROOT / "native/unicode_tables.h").read_text()
    body = h.split(f"constexpr Range {name}[] = {{")[1].split("};")[0]
    return {c for a, b in re.findall(r"\{0x([0-9A-F]+), 0x([0-9A-F]+)\}", body) for c in range(int(a, 16), int(b, 16) + 1)}


def test_category_tables_equal_the_reference_regex_engine_on_every_code_point():
    """\\p{L}, \\p{N} and (new with this family's pattern) \\p{M} as HF tokenizers' regex classifies each code point."""
    hf = pytest.importorskip("tokenizers")
    cps = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    for name, cls in (("kLetters", r"\p{L}"), ("kNumbers", r"\p{N}"), ("kMarks", r"\p{M}")):
        split = hf.pre_tokenizers.Split(hf.Regex(cls), "removed", invert=True)
        ref = set()
        for i in range(0, len(cps), 4096):
            blk = cps[i:i + 4096]
            ref |= {blk[a] for _, (a, _) in split.pre_tokenize_str("".join(map(chr, blk)))}
        got = _header_ranges(name)
        assert got == ref, f"{name}: {len(got - ref)} extra, {len(ref - got)} missing, e.g. {sorted(got ^ ref)[:5]}"
    assert len(_header_ranges("kMarks")) == 2501  # Mn + Mc + Me of Unicode 16.0.0


# ---- token ids

@needs_model
def test_encode_equals_transformers_on_the_fixture_corpus():
    items = [e["text"] for e in TOKENS["encode"]]
    want = [e["ids"] for e in TOKENS["encode"]]
    for flags in ((), ("--no-special",)):  # the family's post-processor adds nothing
        assert not differing(tokenize("encode", items, *flags), want, items)
    alone = {e["text"]: e["ids"] for e in TOKENS["encode"]}
    assert all(alone[content] == [i] for content, i in TOKENS["added"])  # each added token alone is its one id


@needs_model
def test_decode_equals_transformers():
    seqs = [d["ids"] for d in TOKENS["decode"]]
    assert not differing(tokenize("decode", seqs), [d["text"] for d in TOKENS["decode"]], seqs)
    assert not differing(tokenize("decode", seqs, "--skip-special"), [d["text_skip"] for d in TOKENS["decode"]], seqs)


@needs_model
def test_config_only_added_tokens_need_the_config_and_a_bad_config_is_refused(tmp_path):
    """transformers adds added_tokens_decoder entries tokenizer.json lacks (KAT: seven audio / TTS tokens, ids 248070-76)."""
    assert tokenize("encode", ["<tts_pad>"]) == [[248072]]
    assert len(tokenize("encode", ["<tts_pad>"], config=False)[0]) > 1  # tokenizer.json alone: plain text
    cfg = json.loads((MODEL / "tokenizer_config.json").read_text(encoding="utf-8"))

    def refused(mutate, msg):
        c = json.loads(json.dumps(cfg))
        mutate(c["added_tokens_decoder"])
        p = tmp_path / "tokenizer_config.json"
        p.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
        r = subprocess.run([str(ROOT / "build/tokenize"), str(MODEL / "tokenizer.json"), "encode", f"--config={p}"],
                           input="[]", capture_output=True, text=True)
        assert r.returncode == 1 and msg in r.stderr, (msg, r.stderr)
    refused(lambda d: d["248069"].__setitem__("content", "</thinking>"), "differs from tokenizer.json")
    refused(lambda d: d["248069"].__setitem__("special", True), "differs from tokenizer.json")
    refused(lambda d: d.__setitem__("248080", dict(d["248076"], content="<gap>")), "not the next free id")
    refused(lambda d: d.__setitem__("248077", dict(d["248076"])), "share a content")
    refused(lambda d: d.__setitem__("x", dict(d["248076"], content="<x>")), "added_tokens_decoder key")


def test_split_pattern_with_marks_matches_the_reference_on_adversarial_text(tmp_path):
    """The family's pattern ([\\p{L}\\p{M}]+ words, marks outside the punctuation class) on a tokenizer every machine
    has: Qwen3's file with KAT's pattern, both implementations (the checkpoint itself: tests/test_tokenizer_native.py)."""
    hf = pytest.importorskip("tokenizers")
    src = ROOT / "models/hf/Qwen3-0.6B/tokenizer.json"
    if not src.exists():
        pytest.skip(f"{src} not on this machine")
    t = json.loads(src.read_text(encoding="utf-8"))
    t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = (
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
        "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
    p = tmp_path / "tokenizer.json"
    p.write_text(json.dumps(t, ensure_ascii=False), encoding="utf-8")
    rnd = random.Random(35)
    pool = [" ", "  ", "\n", "\r\n", "\t", "a", "Zé", "é", "́", "̂̃", "़", "ी", "⃣",
            "️", "\U0001d165", "\U000e0100", "1", "23", "٣", ".", "!?", "'", "'s", "'́", "中", "\U0001f600",
            "‍", "<", "<|im_end|>", "ำ", "்", "᪰", "x"]
    items = ["".join(rnd.choice(pool) for _ in range(rnd.randint(1, 14))) for _ in range(20000)]
    items += [f.format(chr(c)) for c in sorted(_header_ranges("kMarks")) for f in ("a{}b", " {}", "{}\n", "1{}", ".{}x", "'{}")]
    got = run("tokenize", [str(p), "encode"], items)
    want = [e.ids for e in hf.Tokenizer.from_file(str(p)).encode_batch(items)]
    assert not differing(got, want, items)


# ---- the chat template

@needs_model
def test_rendered_prompts_are_byte_equal_to_transformers():
    template = (MODEL / "chat_template.jinja").read_text(encoding="utf-8")
    cases = CHAT["cases"]

    def context(c):
        ctx = dict(c["kwargs"], messages=c["messages"], add_generation_prompt=c["add_generation_prompt"])
        if c["tools"] is not None:
            ctx["tools"] = c["tools"]
        return ctx
    got = run("chat_template", [], [{"template": template, "context": context(c)} for c in cases])
    bad = [(c["name"], c["kwargs"], c["add_generation_prompt"], g) for c, g in zip(cases, got, strict=True)
           if ("text" in c) != ("text" in g) or ("text" in c and c["text"].encode() != g["text"].encode())]
    assert not bad, f"{len(bad)} / {len(cases)} differ, first {bad[0]}"
    assert sum("text" in c for c in cases) >= 90 and sum("error" in c for c in cases) >= 10
    # the template's own reasons reach the caller (a 400 with the reason, G418 b)
    reasons = {c["name"]: g["error"] for c, g in zip(cases, got, strict=True) if "error" in c}
    assert "No user query found in messages." in reasons["error_no_user_query"]
    assert "Unexpected message role." in reasons["error_role"]
    assert "System message cannot contain images." in reasons["error_system_image"]


# ---- the serving ABI (native/capi_tokenizer.cpp, host build)

class Ctok:
    def __init__(self, model_dir, must_open=True):
        self.lib = lib = ctypes.CDLL(str(ROOT / "build/libctok_host.so"))
        lib.ctok_open.restype = ctypes.c_void_p
        lib.ctok_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        lib.ctok_close.argtypes = [ctypes.c_void_p]
        lib.ctok_vocab.argtypes = [ctypes.c_void_p]
        lib.ctok_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                    ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.ctok_chat.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.ctok_chat_source.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        self.err = ctypes.create_string_buffer(1024)
        self.h = lib.ctok_open(str(Path(model_dir) / "tokenizer.json").encode(),
                               str(Path(model_dir) / "tokenizer_config.json").encode(), self.err, 1024)
        if must_open:
            assert self.h, self.err.value

    def chat(self, ctx):
        out = ctypes.create_string_buffer(1 << 16)
        n = self.lib.ctok_chat(self.h, json.dumps(ctx, ensure_ascii=False).encode(), out, 1 << 16, self.err, 1024)
        return out.raw[:n].decode() if n >= 0 else ValueError(self.err.value.decode())

    def encode(self, text):
        raw = text.encode()
        buf = (ctypes.c_int32 * (len(raw) + 8))()
        n = self.lib.ctok_encode(self.h, raw, len(raw), 0, buf, len(raw) + 8, self.err, 1024)
        assert n >= 0, self.err.value
        return list(buf[:n])

    def source(self):
        out = ctypes.create_string_buffer(1 << 16)
        n = self.lib.ctok_chat_source(self.h, out, 1 << 16)
        return out.raw[:n].decode()


@needs_model
def test_serving_abi_uses_the_jinja_file_the_config_tokens_and_the_stop_ids(tmp_path):
    tok = Ctok(MODEL)
    assert tok.lib.ctok_vocab(tok.h) == TOKENS["meta"]["vocab"]
    # transformers' rule: chat_template.jinja beside the config wins. KAT's config copy raises on a later system message
    assert tok.source() == (MODEL / "chat_template.jinja").read_text(encoding="utf-8")
    for name in ("later_system", "tool_loop", "multi_turn_reasoning"):
        for c in (c for c in CHAT["cases"] if c["name"] == name):
            ctx = dict(c["kwargs"], messages=c["messages"], add_generation_prompt=c["add_generation_prompt"])
            if c["tools"] is not None:
                ctx["tools"] = c["tools"]
            text = tok.chat(ctx)
            assert text == c["text"]
            assert len(tok.encode(text)) == c["ids"]  # the prompt's token count, as transformers encodes it
    assert tok.encode("<|audio_start|>x<tts_pad>") == [248070, 87, 248072]
    # generation_config.json: both stop ids are single control tokens of this tokenizer (G438)
    from tools.serve import model_settings
    stop, defaults = model_settings(MODEL)
    assert stop == [248046, 248044] and [tok.encode(s) for s in ("<|im_end|>", "<|endoftext|>")] == [[248046], [248044]]
    assert defaults == {"temperature": 1.0, "top_p": 0.95, "top_k": 20.0}  # the vendor's sampling; Carthage decodes greedily
    # without the file, the config's template is the template (every earlier family)
    for f in ("tokenizer.json", "tokenizer_config.json"):
        (tmp_path / f).symlink_to(MODEL / f)
    old = Ctok(tmp_path)
    later = next(c for c in CHAT["cases"] if c["name"] == "later_system")
    err = old.chat({"messages": later["messages"], "add_generation_prompt": True})
    assert isinstance(err, ValueError) and "System message must be at the beginning." in str(err)
    # a chat_template.jinja that is a regular file is the template ...
    (tmp_path / "chat_template.jinja").write_text("T:{{ messages[0].content }}", encoding="utf-8")
    assert Ctok(tmp_path).chat({"messages": [{"role": "user", "content": "x"}]}) == "T:x"
    # ... one that exists but cannot be read as a regular file is an error, never a silent fall back to the config
    (tmp_path / "chat_template.jinja").chmod(0)
    bad = Ctok(tmp_path, must_open=False)
    assert not bad.h and b"chat_template.jinja" in bad.err.value, bad.err.value
    (tmp_path / "chat_template.jinja").unlink()
    (tmp_path / "chat_template.jinja").mkdir()
    bad = Ctok(tmp_path, must_open=False)
    assert not bad.h and b"chat_template.jinja" in bad.err.value and b"regular file" in bad.err.value, bad.err.value


# ---- the thinking split of generated text (G437 a)

# the tags come from the template's text (anthropic_map.h format_of), never a second copy: a stand-in of each family
XML_THINK = "{{ '<think>' }}{{ '</think>' }}{{ '<tool_call>' }}{{ '<function=' }}{{ '<parameter=' }}enable_thinking"
HERMES_THINK = "{{ '<think>' }}{{ '</think>' }}{{ '<tool_call>' }}"
NO_THINK = "{{ '<tool_call>' }}{{ '<parameter=' }}"


def think(chunks, open_=True, template=XML_THINK, mode=None):
    return run("anthropic_map", [], [{"op": "think", "template": template, "mode": mode or ("open" if open_ else "off"),
                                      "chunks": chunks}])[0]


def test_thinking_split_inverts_the_template_on_every_chunking():
    """What the model writes after the generation prompt's `<think>\\n` splits back into the turn the template rendered:
    reasoning_content (trimmed, as the template trims it) and the answer; no chunk boundary changes the result."""
    rnd = random.Random(37)
    done = 0
    for c in CHAT["cases"]:
        last = c["messages"][-1] if c["messages"] else {}
        if "text" not in c or last.get("role") != "assistant" or c["add_generation_prompt"] or "reasoning_content" not in last:
            continue
        head = "<|im_start|>assistant\n<think>\n"
        gen = c["text"][c["text"].rindex(head) + len(head):]
        assert gen.endswith("<|im_end|>\n")
        gen = gen[:-len("<|im_end|>\n")]
        want_answer = gen[gen.index("</think>") + len("</think>"):].lstrip()
        cuts = sorted(rnd.sample(range(1, len(gen)), min(6, len(gen) - 1)))
        for chunks in ([gen], list(gen), [gen[a:b] for a, b in zip([0, *cuts], [*cuts, len(gen)], strict=True)]):
            r = think(chunks)
            assert r["thinking"] == last["reasoning_content"].strip() and r["answer"] == want_answer and r["closed"], (c["name"], r)
            assert "".join(r["thinking_deltas"]) == r["thinking"]
        done += 1
    assert done >= 8


def test_thinking_split_edges():
    def split(s, **kw):
        r = think([s], **kw)
        per_char = think(list(s), **kw)
        assert [per_char[k] for k in ("thinking", "answer", "closed")] == [r[k] for k in ("thinking", "answer", "closed")], s
        return r["thinking"], r["answer"], r["closed"]
    assert split("plan\n</think>\n\nanswer") == ("plan", "answer", True)
    assert split("\n\n</think>\n\nanswer") == ("", "answer", True)  # enable_thinking's empty block, written by the model
    assert split("never closed, the limit cut it \n") == ("never closed, the limit cut it", "", False)
    assert split("a < b and </thin then </think >\n</think>x") == ("a < b and </thin then </think >", "x", True)
    # a call written inside the reasoning ends it once its end tag is read (the tag plus the template's call line is
    # undecided until then); a close tag right after the call is dropped; without the end tag it stays reasoning
    xc = "<tool_call>\n<function=Bash>\n</function>\n</tool_call>"
    hc = "<tool_call>\n{\"name\": \"Bash\"}\n</tool_call>"
    assert split("I will list.\n" + xc) == ("I will list.", xc, False)
    assert split("I will list.\n" + xc + "\n</think>\n\n") == ("I will list.", xc, True)
    assert split("list\n" + hc, template=HERMES_THINK) == ("list", hc, False)
    assert split("I will list.\n<tool_call>\n<function=Bash>") == ("I will list.\n<tool_call>\n<function=Bash>", "", False)
    assert split("quoted " + xc[:-12] + "</think>x") == ("quoted " + xc[:-13], "x", True)
    assert split("quote <tool_call> x\n" + xc) == ("quote <tool_call> x", xc, False)
    # only the separator after the close tag is dropped: the answer's indentation is its own
    assert split("p</think>  \n  code") == ("p", "  \n  code", True)
    # the tag quoted in reasoning prose is reasoning (G521): only the close tag or a real call ends the block
    prose = "the <tool_call> tag, then <tool_call>\n<func is not one, nor <tool_call>\n"
    assert split(prose + "\n</think>\n\nanswer") == (prose.rstrip(), "answer", True)
    assert split(prose) == (prose.rstrip(), "", False)
    assert split("a <tool_call>\n<function=x>", template=HERMES_THINK) == ("a <tool_call>\n<function=x>", "", False)
    # a template without thinking has no split at all, whatever the mode asked
    assert split("a</think>b", template=NO_THINK) == ("", "a</think>b", False)
    # the model opens the block itself (Qwen3: the prompt ends at the assistant header)
    assert split("<think>\nplan\n</think>\n\nanswer", mode="maybe") == ("plan", "answer", True)
    assert split("\n <think>plan", mode="maybe") == ("plan", "", False)
    assert split("\n answer <think> x", mode="maybe") == ("", "\n answer <think> x", False)
    assert split("<thin", mode="maybe") == ("", "<thin", False)
    # a duplicate close is absorbed; a later one is the answer's text
    assert split("p</think>\n</think>\n\nanswer") == ("p", "answer", True)
    assert split("p</think>answer </think> more") == ("p", "answer </think> more", True)
    assert split("p</think>\n\n</thi") == ("p", "</thi", True)  # a partial tag at the end is text
    assert split("  spaced  \n\n reasoning \n</think>") == ("spaced  \n\n reasoning", "", True)
    # the block was closed by the prompt (enable_thinking false): everything is the answer, untouched
    assert split("\n answer </think> x", open_=False) == ("", "\n answer </think> x", False)
    assert think([], open_=True) == {"thinking": "", "answer": "", "closed": False, "thinking_deltas": [],
                                     "answer_deltas": [], "invalid_deltas": 0}


def test_thinking_split_never_cuts_a_character():
    """A chunk boundary inside a 2-, 3- or 4-byte character (around and inside the tags): every delta is valid UTF-8
    and the split is the whole string's."""
    texts = [("\u00e9 \u601d\U0001f600 plan \u00e9</think>\n\n\U0001f600answer \u601d\u00e9", True),
             ("\U0001f600</think>\u00e9", True), ("x\u601d</think>\u00e9</think>\U0001f600", True),
             ("\u00e9\U0001f600<tool_call>\n\u601d", True), ("\u00e9<tool_call>\n<function=\u601d>\U0001f600", True),
             ("never closed \u601d\U0001f600", True),
             ("\u00e9</thi\u601d</think\U0001f600 \u00e9", True), ("\u00e9 no block \U0001f600</think>\u601d", False)]
    cases, want = [], []
    for text, open_ in texts:
        n = len(text.encode())
        for cuts in [[k] for k in range(1, n)] + [[k, k + 1] for k in range(1, n - 1)] + [list(range(1, n))]:
            cases.append({"op": "think", "template": XML_THINK, "mode": "open" if open_ else "off", "chunks": [text],
                          "cuts": cuts})
            want.append((text, open_))
    whole = {t: think([t[0]], open_=t[1]) for t in texts}
    got = run("anthropic_map", [], cases)
    for c, g, w in zip(cases, got, want, strict=True):
        r = whole[w]
        assert g["invalid_deltas"] == 0, c
        assert (g["thinking"], g["answer"], g["closed"]) == (r["thinking"], r["answer"], r["closed"]), c
        assert "".join(g["thinking_deltas"]) == r["thinking"] and "".join(g["answer_deltas"]) == r["answer"], c
    assert len(cases) > 300


@needs_model
def test_tool_call_family_and_parse_after_the_split():
    template = (MODEL / "chat_template.jinja").read_text(encoding="utf-8")
    tools = [{"name": "Bash", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}]
    gen = "List it.\n</think>\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>"
    fam, r = run("anthropic_map", [], [{"op": "family", "template": template}, {"op": "think", "template": template, "mode": "open", "chunks": [gen]}])
    assert fam == {"family": "xml"} and r["thinking"] == "List it."
    out = run("anthropic_map", [], [{"op": "parse", "family": "xml", "tools": tools, "tool_choice": "auto",
                                     "chunks": [r["answer"]], "finish": "eos"}])[0]
    assert out["stop_reason"] == "tool_use" and out["rejected"] == []
    assert [(b["name"], b["input"]) for b in out["blocks"]] == [("Bash", {"command": "ls -la"})]
