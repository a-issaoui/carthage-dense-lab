"""ctypes binding of the native tokenizer and chat templates (ROADMAP R1; the ctok_* C ABI of
build/libcarthage_dense.so, native/capi_tokenizer.cpp): what serving needs instead of transformers / tokenizers / jinja2.

    tok = NativeTokenizer("models/hf/Qwen3-0.6B")
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    text = tok.decode(ids)

Token for token with HF tokenizers and character for character with transformers' apply_chat_template on the supported
configurations (tests/test_tokenizer_native.py, tests/test_chat_template_native.py, tests/test_native_tokenizer.py);
an unsupported tokenizer or template is refused when it is opened or rendered, never approximated.
"""
import ctypes
import json
import os
import threading
from typing import Any, Dict, Iterable, List, Optional

from runtime import native_dense

_CONFIGURED = threading.Lock()
_done = False


def _lib():
    global _done
    lib = native_dense._load()
    with _CONFIGURED:
        if not _done:
            c_err = (ctypes.c_char_p, ctypes.c_int)
            lib.ctok_open.restype = ctypes.c_void_p
            lib.ctok_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, *c_err]
            lib.ctok_close.argtypes = [ctypes.c_void_p]
            for f in ("ctok_vocab", "ctok_has_chat_template"):
                getattr(lib, f).restype = ctypes.c_int
                getattr(lib, f).argtypes = [ctypes.c_void_p]
            lib.ctok_is_special.restype = ctypes.c_int
            lib.ctok_is_special.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            lib.ctok_encode.restype = ctypes.c_int
            lib.ctok_encode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_int32), ctypes.c_int, *c_err]
            lib.ctok_token_bytes.restype = ctypes.c_int
            lib.ctok_token_bytes.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int]
            lib.ctok_decode.restype = ctypes.c_int
            lib.ctok_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
                                        ctypes.c_char_p, ctypes.c_int, *c_err]
            lib.ctok_chat.restype = ctypes.c_int
            lib.ctok_chat.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, *c_err]
            _done = True
    return lib


def clean_up_tokenization(s: str) -> str:
    """transformers' PreTrainedTokenizerBase.clean_up_tokenization, rule for rule and in its order."""
    for a, b in ((" .", "."), (" ?", "?"), (" !", "!"), (" ,", ","), (" ' ", "'"), (" n't", "n't"), (" 'm", "'m"),
                 (" 's", "'s"), (" 've", "'ve"), (" 're", "'re")):
        s = s.replace(a, b)
    return s


class NativeTokenizer:
    def __init__(self, model_dir: str):
        """model_dir holds tokenizer.json and, optionally, tokenizer_config.json (chat template, special tokens)."""
        self._h = None  # set before anything can fail: close() / __del__ must work on a half-built object
        self._lib = lib = _lib()
        tj = os.path.join(model_dir, "tokenizer.json")
        tc = os.path.join(model_dir, "tokenizer_config.json")
        err = ctypes.create_string_buffer(1024)
        self._h = lib.ctok_open(tj.encode(), tc.encode() if os.path.exists(tc) else None, err, 1024)
        if not self._h:
            raise ValueError(f"native tokenizer {model_dir}: {err.value.decode(errors='replace')}")
        self.vocab_size = lib.ctok_vocab(self._h)
        self.has_chat_template = bool(lib.ctok_has_chat_template(self._h))
        # transformers' decode() default (e.g. Llama-3 sets it): a text clean-up after the tokenizer's decode
        self.clean_up_tokenization_spaces = False
        if os.path.exists(tc):
            with open(tc, encoding="utf-8") as f:
                self.clean_up_tokenization_spaces = bool(json.load(f).get("clean_up_tokenization_spaces", False))

    def close(self) -> None:
        if self._h:
            self._lib.ctok_close(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def _handle(self):
        if not self._h:
            raise RuntimeError("tokenizer closed")
        return self._h

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        raw = text.encode("utf-8")  # a str with lone surrogates cannot be UTF-8: refused here, as the reference does
        err = ctypes.create_string_buffer(512)
        cap = len(raw) + 8
        while True:
            buf = (ctypes.c_int32 * cap)()
            n = self._lib.ctok_encode(self._handle(), raw, len(raw), int(add_special_tokens), buf, cap, err, 512)
            if n < 0:
                raise ValueError(f"encode: {err.value.decode(errors='replace')}")
            if n <= cap:
                return list(buf[:n])
            cap = n

    def token_bytes(self, token_id: int) -> bytes:
        """The raw bytes of one id (partial UTF-8 possible): the input of a streaming UTF-8-safe detokenizer."""
        if not 0 <= int(token_id) < 2**31:
            raise ValueError(f"unknown token id {token_id}")
        buf = ctypes.create_string_buffer(256)
        n = self._lib.ctok_token_bytes(self._handle(), int(token_id), buf, 256)
        if n < 0:
            raise ValueError(f"unknown token id {token_id}")
        if n > 256:
            buf = ctypes.create_string_buffer(n)
            self._lib.ctok_token_bytes(self._handle(), int(token_id), buf, n)
        return buf.raw[:n]

    def is_special(self, token_id: int) -> bool:
        return bool(self._lib.ctok_is_special(self._handle(), int(token_id)))

    def _text_call(self, fn, *args) -> str:
        err = ctypes.create_string_buffer(1024)
        cap = 4096
        while True:
            out = ctypes.create_string_buffer(cap + 1)
            n = fn(self._handle(), *args, out, cap + 1, err, 1024)
            if n < 0:
                raise ValueError(err.value.decode(errors="replace"))
            if n <= cap:
                return out.raw[:n].decode("utf-8")
            cap = n

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = False,
               clean_up_tokenization_spaces: Optional[bool] = None) -> str:
        """As transformers' decode: the tokenizer's text, then its clean-up when the config (or the caller) asks."""
        vals = [int(i) for i in ids]
        bad = [i for i in vals if not 0 <= i < 2**31]  # ctypes would wrap 2**32 to 0: an in-vocabulary token
        if bad:
            raise ValueError(f"token id {bad[0]} out of range")
        arr = (ctypes.c_int32 * max(1, len(vals)))(*vals)
        text = self._text_call(self._lib.ctok_decode, arr, len(vals), int(skip_special_tokens))
        clean = self.clean_up_tokenization_spaces if clean_up_tokenization_spaces is None else clean_up_tokenization_spaces
        return clean_up_tokenization(text) if clean else text

    def apply_chat_template(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
                            add_generation_prompt: bool = False, tokenize: bool = False, **kwargs: Any):
        """As transformers' apply_chat_template for one conversation: the rendered text, or with tokenize=True its ids
        (encoded without the post-processor's special tokens, as transformers does)."""
        if not self.has_chat_template:
            raise ValueError("this tokenizer has no chat template")
        ctx: Dict[str, Any] = dict(kwargs, messages=messages, add_generation_prompt=add_generation_prompt)
        if tools is not None:
            ctx["tools"] = tools
        text = self._text_call(self._lib.ctok_chat, json.dumps(ctx, ensure_ascii=False).encode("utf-8"))
        return self.encode(text, add_special_tokens=False) if tokenize else text

    def chat_ids(self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]] = None,
                 add_generation_prompt: bool = True, **kwargs: Any) -> List[int]:
        """apply_chat_template(..., tokenize=True) with a list return type (what a server feeds the engine)."""
        ids = self.apply_chat_template(messages, tools, add_generation_prompt, True, **kwargs)
        assert isinstance(ids, list)
        return ids
