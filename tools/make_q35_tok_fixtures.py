#!/usr/bin/env python3
"""N35 KAT stage 3: reference fixtures of tests/test_q35_tokenizer.py, written once by transformers.

    <venv python> -I tools/make_q35_tok_fixtures.py MODEL_DIR OUT_DIR

MODEL_DIR is a qwen3_5_moe checkpoint (KAT-Coder-V2.5-Dev): downloaded data, so it is read as data only (this file runs
with -I, local_files_only, no remote code; transformers renders the template in its ImmutableSandboxedEnvironment). The
interpreter is the transformers >= 5.2 virtualenv of stage 1 (the repository's pin has no Qwen3_5Tokenizer). Writes

    OUT_DIR/tokens.json   texts -> ids (encode), id lists -> text (decode, with and without special tokens)
    OUT_DIR/chat.json     conversations -> the rendered prompt, or the template's error

Both carry the versions and the SHA-256 of the three source files, and no path. The weights are never opened.
"""
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="")
SOURCES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")

CODE = [
    "def merge(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n"
    "            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n",
    "#include <vector>\n\ntemplate <typename T>\nconst T& at(const std::vector<T>& v, size_t i) { return v.at(i); }  // bounds\n",
    "fn main() -> Result<(), Box<dyn std::error::Error>> {\n\tlet xs: Vec<u64> = (0..=1_000).filter(|x| x % 7 == 0).collect();\n"
    "\tprintln!(\"{:?}\", &xs[..3]);\n\tOk(())\n}\n",
    "SELECT u.id, COUNT(*) AS n FROM users u LEFT JOIN orders o ON o.user_id = u.id WHERE o.total >= 99.50 GROUP BY 1;",
    "const re = /^(?:\\d{1,3}\\.){3}\\d{1,3}$/u; export default async () => ({ ok: re.test('127.0.0.1'), n: 0x7fff_ffff });",
    "diff --git a/x.py b/x.py\n@@ -1,3 +1,3 @@\n-x = 1\n+x = 2\n \n # caf\u00e9\n",
    "{\"name\": \"Bash\", \"input\": {\"command\": \"grep -rn 'TODO' src/ | head -20\", \"timeout\": 120000}}",
    "<div class=\"a b\">\r\n  <p id='x'>1 &lt; 2</p>\r\n</div>\r\n",
]
UNICODE = [
    "na\u00efve caf\u00e9 r\u00e9sum\u00e9 \u00c5ngstr\u00f6m", "cafe\u0301 e\u0301 \u0301 a\u0323\u0302 x\u0301\u0302\u0303y",  # NFC, marks
    "\u0928\u093c \u0915\u094d\u0937\u093f \u0939\u093f\u0928\u094d\u0926\u0940 \u0ba4\u0bae\u0bbf\u0bb4\u0bcd",  # Devanagari, Tamil
    "\u0627\u0644\u0639\u064e\u0631\u064e\u0628\u0650\u064a\u0651\u0629 \u0663\u0664\u0665 \u05e2\u05b4\u05d1\u05b0\u05e8\u05b4\u05d9\u05ea",
    "\u4e2d\u6587\u6d4b\u8bd5\uff0c\u65e5\u672c\u8a9e\u306e\u30c6\u30b9\u30c8\u3002\ud55c\uad6d\uc5b4 \u1100\u1161\u11a8",
    "\U0001f600 \U0001f468\u200d\U0001f469\u200d\U0001f467 \U0001f1f9\U0001f1f3 \u2764\ufe0f \u20e3 1\ufe0f\u20e3",
    "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22 \u1019\u103c\u1014\u103a\u1019\u102c \u0f56\u0f7c\u0f51",  # Thai, Myanmar, Tibetan
    "\u212b \ufb01 \u00bd \u216b \u00b2 \u2460 123456789 3.14159e-10 0xDEADBEEF 1,000,000",
    "'s 'S 'll 'LL 'Re 've 'm 'D 't don't I'M it'\u017f '\u212a", "\u0301a 1\u0301 .\u0301 \u0301\n\u0301 '\u0301s \u0483\u0489",
    "\u200b\ufeff\u00ad\u2028\u2029\x00\x7f\U0010fffd \U000105d2\u0307 \u1c89 \ua7cb", "\u1ab0\u1dc0\u20d0\ufe20 \U0001d165\U0001d16d \U000e0100",
]
SPACE = ["", " ", "  ", "   x", "x   ", "\n", "\n\n", "\n\n\n\nx", " \n \n x", "\t\tif x:\n\t\t\treturn\n", "a \r\n\r\n b", "a\rb",
         "x" + " " * 17 + "y", " " * 64, "\n" * 33, "a\u00a0b\u3000c\u2003d\u1680e\u202ff\x0bg\x0ch\x85i", "  \n  ",
         "end with spaces    ", "    start", "a  b   c    d     e", ".\n\n", "...\r\n!?\n", "x \n", " \u0301 "]
MARKUP = [
    "<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>",
    "<tool_response>\n{\"ok\": true}\n</tool_response>", "<think>\nplan: read the file\n</think>\n\nDone.",
    "<think>\n\n</think>\n\n", "<think></think>", "a<think>b</think>c", "< think> <think > </think", "<tool_call", "tool_call>",
    "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n",
    "<|im_start|><|im_start|>x<|im_end", "<|im_sta", "a<|endoftext|>b", " <|endoftext|> ", "\n\n<|im_end|>\n\n",
    "<|fim_prefix|>def f():<|fim_suffix|>    return 1<|fim_middle|>", "<|repo_name|>carthage<|file_sep|>a.py",
    "<|vision_start|><|image_pad|><|vision_end|> <|video_pad|> <|vision_pad|>", "<|box_start|>(1,2),(3,4)<|box_end|>",
    "<|object_ref_start|>cat<|object_ref_end|><|quad_start|><|quad_end|>", "<|audio_start|><|audio_pad|><|audio_end|>",
    "<tts_pad><tts_text_bos><tts_text_eod><tts_text_bos_single>", "<tts_pad", "x<tts_text_bos_single>y <|audio_pad|>\n",
]

TOOLS = [
    {"type": "function", "function": {"name": "Bash", "description": "Run a shell command \u00e0 la carte.",
                                      "parameters": {"type": "object", "properties": {
                                          "command": {"type": "string"}, "timeout": {"type": "integer"}},
                                          "required": ["command"]}}},
    {"type": "function", "function": {"name": "add", "parameters": {"a": 1, "b": 2.5, "c": [True, None]}}},
]
CALL = {"role": "assistant", "content": "", "tool_calls": [
    {"type": "function", "function": {"name": "Bash", "arguments": {"command": "ls -la", "timeout": 5}}}]}
CALL2 = {"role": "assistant", "content": "Two calls.", "reasoning_content": "Both are needed.", "tool_calls": [
    {"type": "function", "function": {"name": "Bash", "arguments": {"command": "pwd"}}},
    {"type": "function", "function": {"name": "add", "arguments": {"a": 1, "b": [2, 3.5, "\u00e9"], "c": {"k": None}}}}]}
S, U, A = ({"role": "system", "content": "You are Carthage."}, {"role": "user", "content": "What is 12 * 34?"},
           {"role": "assistant", "content": "408"})
THOUGHT = {"role": "assistant", "content": "408", "reasoning_content": "12 * 34 = 408.\n"}
INLINE = {"role": "assistant", "content": "<think>\ninline plan\n</think>\n\nanswer"}
RESULT = {"role": "tool", "content": "total 0\n"}
U2 = {"role": "user", "content": "And \u00e9 \U0001f600?  "}
CONVERSATIONS = {  # name -> (messages, tools)
    "user": ([U], None),
    "system_user": ([S, U], None),
    "multi_turn": ([S, U, A, U2], None),
    "multi_turn_reasoning": ([S, U, THOUGHT, U2, THOUGHT], None),
    "inline_think": ([U, INLINE, U2], None),
    "tools_declared": ([S, U], TOOLS),
    "tools_no_system": ([U], TOOLS),
    "tool_loop": ([S, U, CALL, RESULT], TOOLS),
    "tool_loop_answered": ([S, U, CALL, RESULT, A, U2], TOOLS),
    "two_calls_two_results": ([U, CALL2, RESULT, {"role": "tool", "content": "3"}, THOUGHT], TOOLS),
    "later_system": ([S, U, A, {"role": "system", "content": "  Now answer in French.\n"}, U2], None),
    "later_system_tools": ([U, CALL, RESULT, {"role": "system", "content": "<system-reminder>be terse</system-reminder>"},
                            U2], TOOLS),
    "content_parts": ([{"role": "system", "content": [{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Two."}]},
                       {"role": "user", "content": [{"type": "text", "text": "Hi"}]}], None),
    "padded_and_empty": ([{"role": "user", "content": "  padded  "}, {"role": "assistant", "content": ""},
                          {"role": "user", "content": "line1\nline2\n"}], None),
    "user_tool_response_text": ([U, A, {"role": "user", "content": "<tool_response>\nx\n</tool_response>"}], None),
    # the template's refusals (arguments must be a mapping: `|items`)
    "error_arguments_as_string": ([U, {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "Bash", "arguments": "{\"command\": \"ls\"}"}}]}, RESULT], TOOLS),
    "error_no_messages": ([], None),
    "error_no_user_query": ([S, A], None),
    "error_only_tool_response": ([{"role": "user", "content": "<tool_response>\nx\n</tool_response>"}], None),
    "error_role": ([U, {"role": "function", "content": "x"}], None),
    "error_system_image": ([{"role": "system", "content": [{"type": "image"}]}, U], None),
}
KWARGS = [{}, {"enable_thinking": False}]
THINKING = [{"enable_thinking": True}, {"preserve_thinking": True}, {"preserve_thinking": True, "enable_thinking": False},
            {"preserve_thinking": False}]  # added where a turn carries reasoning
REASONED = ("multi_turn_reasoning", "inline_think", "tool_loop_answered", "two_calls_two_results")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    model, out = Path(sys.argv[1]), Path(sys.argv[2])
    import tokenizers
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(str(model), local_files_only=True, trust_remote_code=False)
    meta = {"transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "class": type(tok).__name__,
            "vocab": len(tok), "sha256": {f: sha(model / f) for f in SOURCES}}
    added = sorted(tok.get_added_vocab().items(), key=lambda kv: kv[1])
    rnd = random.Random(35)
    pool = [c for c, _ in added] + [" ", "  ", "\n", "x", "\u00e9", "e\u0301", "\u0301", "<", ">", "|", "think", "12", "'s", "."]
    texts = CODE + UNICODE + SPACE + MARKUP
    texts += [c for c, _ in added] + [f" {c} " for c, _ in added] + [f"a{c}\n{c}b" for c, _ in added]
    texts += ["".join(rnd.choice(pool) for _ in range(rnd.randint(2, 12))) for _ in range(120)]
    enc = [{"text": t, "ids": tok.encode(t, add_special_tokens=False)} for t in texts]
    assert all(tok.encode(t) == e["ids"] for t, e in zip(texts, enc, strict=True))  # this family adds no BOS / EOS
    seqs = [[i] for _, i in added] + [[i for _, i in added]] + [e["ids"] for e in enc[:len(CODE) + len(UNICODE)]]
    seqs += [[rnd.randrange(len(tok)) for _ in range(rnd.randint(1, 16))] for _ in range(60)]
    dec = [{"ids": s, "text": tok.decode(s), "text_skip": tok.decode(s, skip_special_tokens=True)} for s in seqs]
    (out / "tokens.json").write_text(json.dumps(
        {"meta": meta, "added": added, "encode": enc, "decode": dec}, ensure_ascii=False, separators=(",", ":")) + "\n")
    cases = []
    for name, (msgs, tools) in CONVERSATIONS.items():
        for kw in [{}] if name.startswith("error") else KWARGS + (THINKING if name in REASONED else []):
            for gen in (True, False):
                c = {"name": name, "messages": msgs, "tools": tools, "kwargs": kw, "add_generation_prompt": gen}
                try:
                    c["text"] = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=gen, **kw)
                    c["ids"] = len(tok.encode(c["text"], add_special_tokens=False))
                except Exception as e:  # noqa: BLE001 - the template's own refusal is the reference
                    c["error"] = str(e)
                cases.append(c)
    (out / "chat.json").write_text(json.dumps({"meta": meta, "cases": cases}, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"texts": len(enc), "tokens": sum(len(e["ids"]) for e in enc), "decode": len(dec),
                      "chat": len(cases), "errors": sum("error" in c for c in cases)}))


if __name__ == "__main__":
    main()
