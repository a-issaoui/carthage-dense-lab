"""ROADMAP R1: runtime/native_tokenizer.py (the ctok_* C ABI) against transformers' AutoTokenizer: encode, decode,
token bytes and apply_chat_template (text and ids) on the shipped models. CPU only (the library loads without a GPU
context)."""
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402

pytestmark = pytest.mark.skipif(not native_dense.available(), reason="needs build/libcarthage_dense.so")
transformers = pytest.importorskip("transformers")
ARCHIVE = Path("/models/carthage-archive/models")
MODELS = [ROOT / "models/hf/Qwen3-0.6B", ARCHIVE / "Qwen2.5-1.5B-Instruct", ARCHIVE / "Llama-3.2-1B-Instruct",
          ARCHIVE / "OLMo-2-0425-1B-Instruct"]


def params():
    return [pytest.param(m, id=m.name, marks=pytest.mark.skipif(not m.exists(), reason=f"{m} absent")) for m in MODELS]


@pytest.fixture(scope="module")
def native_tokenizer():
    from runtime.native_tokenizer import NativeTokenizer
    return NativeTokenizer


@pytest.mark.parametrize("model", params())
def test_matches_autotokenizer(model, native_tokenizer):
    ref = transformers.AutoTokenizer.from_pretrained(str(model))
    tok = native_tokenizer(str(model))
    text = (ROOT / "data/wikitext2-valid.raw").read_text()[:20000]
    samples = [text, "", "Hello <|im_start|> world \U0001f600", "naive caf\u00e9 \u4e2d\u6587 123456", "  \n\n x"]
    for s in samples:
        for special in (True, False):
            assert tok.encode(s, add_special_tokens=special) == ref.encode(s, add_special_tokens=special)
    rnd = random.Random(0)
    for _ in range(300):
        ids = [rnd.randrange(ref.vocab_size) for _ in range(rnd.randint(1, 12))]
        for skip in (False, True):
            assert tok.decode(ids, skip_special_tokens=skip) == ref.decode(ids, skip_special_tokens=skip)
    joined = b"".join(tok.token_bytes(i) for i in ref.encode(samples[3], add_special_tokens=False))
    assert joined.decode("utf-8") == samples[3]
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 12 * 34?"},
                {"role": "assistant", "content": "408"}, {"role": "user", "content": "And \u00e9 \U0001f600?"}]
    kw = {"date_string": "26 Jul 2024"} if "Llama" in model.name else {}
    for gen in (True, False):
        want = ref.apply_chat_template(messages, tokenize=False, add_generation_prompt=gen, **kw)
        assert tok.apply_chat_template(messages, add_generation_prompt=gen, **kw) == want
        assert tok.apply_chat_template(messages, add_generation_prompt=gen, tokenize=True, **kw) == \
            ref.apply_chat_template(messages, tokenize=True, add_generation_prompt=gen, **kw)


def test_refusals(native_tokenizer, tmp_path):
    with pytest.raises(ValueError, match="cannot open"):
        native_tokenizer(str(tmp_path))
    tok = native_tokenizer(str(MODELS[0]))
    with pytest.raises(ValueError, match="unknown token id"):
        tok.token_bytes(10**8)
    with pytest.raises(ValueError):
        tok.decode([10**8])
    with pytest.raises(UnicodeEncodeError):
        tok.encode("\ud800")
    with pytest.raises(ValueError, match="undefined value"):  # Qwen3's template reads messages[0].role
        tok.apply_chat_template([], add_generation_prompt=True)


def test_nul_in_text_is_not_an_end_of_string(native_tokenizer):
    ref = transformers.AutoTokenizer.from_pretrained(str(MODELS[0]))
    tok = native_tokenizer(str(MODELS[0]))
    for s in ("a\x00b\x00", "\x00", "x\x00\x00 y"):
        assert tok.encode(s) == ref.encode(s)
        assert tok.decode(tok.encode(s)) == s


def test_c_abi_buffer_contract_and_edges(native_tokenizer, tmp_path):
    import ctypes
    import json
    from runtime import native_tokenizer as nt
    lib = nt._lib()
    tok = native_tokenizer(str(MODELS[0]))
    ids = (ctypes.c_int32 * 3)(9707, 1879, 0)
    err = ctypes.create_string_buffer(256)
    n = lib.ctok_decode(tok._h, ids, 3, 0, None, 0, err, 256)
    assert n == len("Hello world!")
    for cap, written in ((n, False), (n + 1, True)):  # text fits only with room for its NUL
        out = ctypes.create_string_buffer(b"\xff" * (n + 1), n + 1)
        assert lib.ctok_decode(tok._h, ids, 3, 0, out, cap, err, 256) == n
        assert (out.raw[:n + 1] == b"Hello world!\x00") == written
    assert lib.ctok_decode(tok._h, None, 0, 0, ctypes.create_string_buffer(4), 4, err, 256) == 0  # empty, no UB
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([2**32])
    with pytest.raises(ValueError, match="unknown token id"):
        tok.token_bytes(-1)
    cfg = json.loads((MODELS[0] / "tokenizer_config.json").read_text())
    (tmp_path / "tokenizer.json").write_bytes((MODELS[0] / "tokenizer.json").read_bytes())
    for ct in ("", [{"name": "default", "template": ""}]):  # an empty template is still a template
        (tmp_path / "tokenizer_config.json").write_text(json.dumps(dict(cfg, chat_template=ct)))
        t = native_tokenizer(str(tmp_path))
        assert t.has_chat_template and t.apply_chat_template([{"role": "user", "content": "x"}]) == ""
