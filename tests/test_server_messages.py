"""Carthage as a Claude Code backend: the native POST /v1/messages endpoint (research/n5/results/claude_backend/
design.md), tests written first (research/n5/results/claude_backend/tests_first.md).

Three layers, all CPU (no GPU, no model weights):
- the fixtures: Claude Code 2.1.322's own requests (tests/fixtures/claude_code, redacted), checked now, and the
  reference mapping of design 3.2 rendered through the models' official templates by transformers' jinja2: the token
  counts and the turn-2 prefix (prefix reuse's precondition) are pinned here;
- the host seam build/anthropic_map (native/anthropic_map.h's pure functions through a stdin/stdout driver, like
  build/chat_template): request mapping + rendering (T1, T2), the tool-call family (3.3) and the strict output parser
  (T3);
- build/carthage-server --fake-engine (tests/test_server_native.py's harness): routes, auth, aliases, limits, the SSE
  writer (T4) and the parser in the stream, prefix-reuse counters (T5).
Seam and server tests are pending (tests/messages_pending.py) until the stage marker is in.

The seam's protocol (fixed by these tests, design 3.2 leaves it open), stdin a JSON array of cases, stdout one result
per case:
  {"op": "render", "template": T, "body": B}   -> {"context": C, "text": S} | {"error": {"status", "type", "message"}}
  {"op": "family", "template": T}              -> {"family": "hermes" | "xml" | "none"}
  {"op": "parse", "family": F, "tools": [Anthropic tools], "tool_choice": "auto" | "none", "chunks": [str],
   "finish": "eos" | "length"}               -> {"blocks": [text | tool_use], "stop_reason", "rejected": [reason],
                                                 "text_deltas": [str, in emission order]}
"""
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from messages_pending import MessagesPending, pending, require_later, require_seam, require_server

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures/claude_code"
SERVER = Path(os.environ.get("CARTHAGE_SERVER_BIN", ROOT / "build/carthage-server"))
SEAM_BIN = ROOT / "build/anthropic_map"
QWEN25 = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"  # the Qwen2.5 tokenizer and template (the 3B / 7B share both)
QWEN3 = ROOT / "models/hf/Qwen3-0.6B"
KEY = "test-key-0123456789abcdef"
MODEL_ID = "qwen2.5"
ALIAS = "claude-opus-5-5"  # Claude Code's default model name (the fixtures carry it)
BILLING = "x-anthropic-billing-header:"
TOOLU = re.compile(r"toolu_[0-9a-f]{24}")
ALIGN = 512  # --reuse 512 (64 needs the EC1 v1 validation record, else the server falls back to 512)

# [measured 2026-11-12, this file's reference mapping on the redacted fixtures, Qwen2.5 tokenizer + template]. The
# design's 11,187 / 11,325 / 1,157 were measured on the unredacted captures with the billing block kept and system
# blocks joined with "" (render_template.py); redaction shortens the paths and 3.2 drops the billing line.
TOKENS = {("default", 1): 11010, ("bare", 1): 1079, ("tool", 1): 11010, ("tool", 2): 11142}


def capture(name: str, seq: int = 1) -> dict[str, Any]:
    for line in (FIX / f"capture_{name}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["seq"] == seq:
            return r
    raise KeyError((name, seq))


def body(name: str, seq: int = 1) -> dict[str, Any]:
    return capture(name, seq)["body"]


# ---------------------------------------------------------------- the reference mapping (design 3.2)

def _text(c: Any) -> str:
    """A str, or the text of a list of text blocks joined with "" (the server's OpenAI content-part rule)."""
    return c if isinstance(c, str) else "".join(x["text"] for x in c if x["type"] == "text")


def reference_context(b: dict[str, Any]) -> dict[str, Any]:
    """Design 3.2: the top-level system blocks (billing line dropped) joined with "\\n" -> the first system message; an
    in-message system -> a system message in place; user text runs -> user messages and each tool_result -> a tool
    message, in block order; assistant text + tool_use -> content + tool_calls (thinking dropped); tools without
    defer_loading -> OpenAI function tools (key order kept)."""
    msgs: list[dict[str, Any]] = []
    s = b.get("system")
    if s is not None:
        blocks = [{"type": "text", "text": s}] if isinstance(s, str) else s
        msgs.append({"role": "system", "content": "\n".join(x["text"] for x in blocks
                                                             if not x["text"].startswith(BILLING))})
    for m in b["messages"]:
        c = m["content"]
        if m["role"] == "system" or isinstance(c, str):
            msgs.append({"role": m["role"], "content": _text(c)})
        elif m["role"] == "assistant":
            calls = [{"type": "function", "function": {"name": x["name"], "arguments": x["input"]}}
                     for x in c if x["type"] == "tool_use"]
            msgs.append({"role": "assistant", "content": _text(c), **({"tool_calls": calls} if calls else {})})
        else:
            run: list[str] = []
            for x in c + [{"type": "end"}]:
                if x["type"] == "text":
                    run.append(x["text"])
                    continue
                if run:
                    msgs.append({"role": "user", "content": "".join(run)})
                    run = []
                if x["type"] == "tool_result":
                    t = _text(x.get("content", ""))
                    msgs.append({"role": "tool", "content": "Error: " + t if x.get("is_error") else t})
    tools = []
    for t in b.get("tools", []):
        if t.get("defer_loading"):
            continue
        f = {"name": t["name"], **({"description": t["description"]} if "description" in t else {}),
             "parameters": t["input_schema"]}
        tools.append({"type": "function", "function": f})
    ctx: dict[str, Any] = {"messages": msgs, "add_generation_prompt": True}
    if tools:
        ctx["tools"] = tools
    return ctx


def template(model: Path) -> str:
    return json.loads((model / "tokenizer_config.json").read_text())["chat_template"]


def reference_render(model: Path, ctx: dict[str, Any]) -> str:
    ctu = pytest.importorskip("transformers.utils.chat_template_utils")
    return ctu._compile_jinja_template(template(model)).render(**ctx)


_TOK: dict[Path, Any] = {}


def ids(model: Path, text: str) -> list[int]:
    tokenizers = pytest.importorskip("tokenizers")
    if model not in _TOK:
        _TOK[model] = tokenizers.Tokenizer.from_file(str(model / "tokenizer.json"))
    return _TOK[model].encode(text, add_special_tokens=False).ids


# ---------------------------------------------------------------- fixtures (run now)

PRIVATE = ("anarchy", "/home/", "claude-1000", "Dev/nvidia", "Dev-nvidia", "0b65eea4")


@pytest.mark.parametrize("name", ["default", "bare", "tool"])
def test_fixture_is_redacted(name):
    text = (FIX / f"capture_{name}.jsonl").read_text()
    for s in PRIVATE:
        assert s not in text, s
    assert not re.search(r"sk-ant-|Bearer [A-Za-z0-9]", text)
    for line in text.splitlines():
        r = json.loads(line)
        h = r["headers"]
        assert h["x-api-key"] == "<redacted>" and h.get("authorization", "<redacted>") == "<redacted>"
        uid = json.loads(r["body"]["metadata"]["user_id"])
        assert set(uid["device_id"]) == {"0"}


def test_fixtures_carry_what_the_tests_read():
    """Design section 1, as measured: the shape every later test relies on."""
    for name, seqs in (("default", [1]), ("bare", [1]), ("tool", [1, 2])):
        for seq in seqs:
            r = capture(name, seq)
            b = r["body"]
            assert r["method"] == "POST" and r["path"] == "/v1/messages?beta=true"
            assert b["model"] == ALIAS and b["max_tokens"] == 128000 and b["stream"] is True
            assert {"thinking", "context_management", "output_config", "metadata"} <= set(b)
            assert "claude-code-20250219" in r["headers"]["anthropic-beta"]
            assert [x.get("cache_control") for x in b["system"]][0] is None and b["system"][0]["text"].startswith(BILLING)
            assert all(x["cache_control"] == {"type": "ephemeral"} for x in b["system"][1:])
            assert b["messages"][1]["role"] == "system" and "output_config" in b["messages"][1]  # message-level key
    names = [t["name"] for t in body("default")["tools"]]
    assert len(names) == 12 and [t["name"] for t in body("default")["tools"] if t.get("defer_loading")] == \
        ["DeferredToolPlaceholder"]
    assert [t["name"] for t in body("bare")["tools"]] == ["Bash", "Edit", "Read"]
    assert body("bare")["messages"][1]["content"] == []  # an empty in-message system (kept, rendered empty)
    t2 = body("tool", 2)["messages"]
    assert [m["role"] for m in t2] == ["user", "system", "assistant", "user"]
    use, res = t2[2]["content"][1], t2[3]["content"][0]
    assert use["type"] == "tool_use" and use["name"] == "Bash" and use["input"] == {"command": "ls -la",
                                                                                     "description": "List files"}
    assert res["type"] == "tool_result" and res["tool_use_id"] == use["id"] and res["is_error"] is False
    assert isinstance(res["content"], str) and "cache_control" in res
    assert _text(t2[1]["content"]) == _text(body("tool", 1)["messages"][1]["content"])


@pytest.mark.parametrize("name,seq", list(TOKENS), ids=[f"{n}-{s}" for n, s in TOKENS])
def test_reference_token_counts(name, seq):
    """T1's numbers: the reference rendering (Qwen2.5 template) of each fixture, in tokens."""
    text = reference_render(QWEN25, reference_context(body(name, seq)))
    assert "x-anthropic-billing-header" not in text and "DeferredToolPlaceholder" not in text
    assert len(ids(QWEN25, text)) == TOKENS[(name, seq)]


def test_turn2_prompt_starts_with_turn1():
    """Design 3.5's precondition: turn 2's rendered prompt starts with every token of turn 1's (generation prompt
    included), so prefix reuse covers all of turn 1 with no new mechanism."""
    a = ids(QWEN25, reference_render(QWEN25, reference_context(body("tool", 1))))
    b = ids(QWEN25, reference_render(QWEN25, reference_context(body("tool", 2))))
    assert len(a) == TOKENS[("tool", 1)] and b[:len(a)] == a and len(b) > len(a)


# ---------------------------------------------------------------- the host seam (pending)

_BUILT: list[bool] = []


def seam(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    require_seam()
    if not _BUILT:
        subprocess.run(["make", "-s", "build/anthropic_map"], cwd=ROOT, check=True)
        _BUILT.append(True)
    p = subprocess.run([str(SEAM_BIN)], input=json.dumps(cases, ensure_ascii=False), capture_output=True, text=True,
                       timeout=120)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert len(out) == len(cases)
    return out


def render(model: Path, b: dict[str, Any]) -> dict[str, Any]:
    return seam([{"op": "render", "template": template(model), "body": b}])[0]


@pending
@pytest.mark.parametrize("model", [QWEN25, QWEN3], ids=["qwen2.5", "qwen3"])
@pytest.mark.parametrize("name,seq", list(TOKENS), ids=[f"{n}-{s}" for n, s in TOKENS])
def test_t1_render_matches_the_official_template(model, name, seq):
    """T1: each fixture mapped natively and rendered by native/chat_template.h == the reference mapping rendered by
    transformers' jinja2, byte for byte; the Qwen2.5 token counts are the pinned ones."""
    b = body(name, seq)
    got = render(model, b)
    assert "error" not in got, got
    want = reference_render(model, reference_context(b))
    assert got["text"] == want
    assert [m["role"] for m in got["context"]["messages"]] == [m["role"] for m in reference_context(b)["messages"]]
    if model == QWEN25:
        assert len(ids(model, got["text"])) == TOKENS[(name, seq)]


def _bare(**kw: Any) -> dict[str, Any]:
    b = json.loads(json.dumps(body("bare")))
    b.update(kw)
    return b


def _user(*content: Any) -> list[dict[str, Any]]:
    return [{"role": "user", "content": list(content)}]


THINK = "thinking-block-text-7f3a"  # must never reach the prompt
TOOL_TURN = [{"role": "user", "content": "list"},
             {"role": "assistant", "content": [{"type": "thinking", "thinking": THINK, "signature": "s"},
                                               {"type": "text", "text": "Listing."},
                                               {"type": "tool_use", "id": "toolu_a", "name": "Bash",
                                                "input": {"command": "ls"}}]}]
ACCEPTED = {  # name -> body: each must render exactly as the reference mapping does
    "mid_system": _bare(messages=[{"role": "user", "content": "a"}, {"role": "system", "content": "env"},
                                  {"role": "user", "content": "b"}]),
    "system_str": _bare(system="plain system"),
    "no_system": {k: v for k, v in _bare().items() if k != "system"},
    "result_str": _bare(messages=TOOL_TURN + _user({"type": "tool_result", "tool_use_id": "toolu_a", "content": "out"})),
    "result_blocks": _bare(messages=TOOL_TURN + _user({"type": "tool_result", "tool_use_id": "toolu_a", "content": [
        {"type": "text", "text": "o1"}, {"type": "text", "text": "o2", "cache_control": {"type": "ephemeral"}}]})),
    "result_error": _bare(messages=TOOL_TURN + _user({"type": "tool_result", "tool_use_id": "toolu_a",
                                                      "content": "boom", "is_error": True})),
    "result_then_text": _bare(messages=TOOL_TURN + _user(
        {"type": "tool_result", "tool_use_id": "toolu_a", "content": "out"}, {"type": "text", "text": "next"})),
    "cache_control_everywhere": _bare(messages=_user({"type": "text", "text": "x", "cache_control": {"type": "ephemeral",
                                                                                                    "ttl": "1h"}})),
    "tool_choice_auto": _bare(tool_choice={"type": "auto"}),
    "tool_choice_none": _bare(tool_choice={"type": "none"}),
    "sampling": _bare(temperature=0, top_p=0.9, stop_sequences=["END"]),
    "no_tools": {k: v for k, v in _bare().items() if k != "tools"},
}
REFUSED = {  # name -> (body, HTTP status, the field the message names)
    "unknown_top_level": (_bare(frobnicate=1), 400, "frobnicate"),
    "unknown_message_key": (_bare(messages=[{"role": "user", "content": "x", "frob": 1}]), 400, "frob"),
    "unknown_block_type": (_bare(messages=_user({"type": "server_tool_use", "id": "x"})), 400, "server_tool_use"),
    "image": (_bare(messages=_user({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                                 "data": "AA=="}})), 400, "text-only"),
    "document": (_bare(messages=_user({"type": "document", "source": {"type": "text", "media_type": "text/plain",
                                                                       "data": "x"}})), 400, "text-only"),
    "tool_choice_any": (_bare(tool_choice={"type": "any"}), 400, "tool_choice"),
    "tool_choice_tool": (_bare(tool_choice={"type": "tool", "name": "Bash"}), 400, "tool_choice"),
    "missing_max_tokens": ({k: v for k, v in _bare().items() if k != "max_tokens"}, 400, "max_tokens"),
    "max_tokens_zero": (_bare(max_tokens=0), 400, "max_tokens"),
    "missing_messages": ({k: v for k, v in _bare().items() if k != "messages"}, 400, "messages"),
    "empty_messages": (_bare(messages=[]), 400, "messages"),
    "bad_role": (_bare(messages=[{"role": "tool", "content": "x"}]), 400, "role"),
    "tool_without_schema": (_bare(tools=[{"name": "X", "description": "d"}]), 400, "input_schema"),
}


@pending
@pytest.mark.parametrize("name", list(ACCEPTED))
def test_t2_accepted_shapes(name):
    """T2: mid-messages system, tool_result as str / blocks / is_error, thinking dropped, cache_control ignored,
    billing dropped, defer_loading not rendered, known Claude Code fields ignored by name."""
    b = ACCEPTED[name]
    got = render(QWEN25, b)
    assert "error" not in got, got
    assert got["text"] == reference_render(QWEN25, reference_context(b))
    assert THINK not in got["text"]


@pending
@pytest.mark.parametrize("name", list(REFUSED))
def test_t2_refused_shapes(name):
    """T2: anything outside the mapping is refused with a 400 naming the field (fail closed), never dropped."""
    b, status, needle = REFUSED[name]
    got = render(QWEN25, b)
    assert "error" in got, got
    assert got["error"]["status"] == status and got["error"]["type"] == "invalid_request_error"
    assert needle in got["error"]["message"], got["error"]


@pending
def test_t2_known_claude_code_fields_are_ignored_by_name():
    """thinking, context_management, output_config (top level and on a message), metadata: no effect on the prompt."""
    full = body("bare")
    stripped = {k: v for k, v in full.items() if k not in ("thinking", "context_management", "output_config",
                                                           "metadata")}
    stripped["messages"] = [{k: v for k, v in m.items() if k != "output_config"} for m in full["messages"]]
    a, b = seam([{"op": "render", "template": template(QWEN25), "body": x} for x in (full, stripped)])
    assert "error" not in a and a["text"] == b["text"]


@pending
def test_family_is_chosen_from_the_template_text():
    """Design 3.3: Hermes for Qwen2.5 / Qwen3 (from the template, never the model name); a template without tools
    renders none (tools are then refused)."""
    plain = "{% for m in messages %}{{ m.content }}{% endfor %}"
    got = seam([{"op": "family", "template": t} for t in (template(QWEN25), template(QWEN3), plain)])
    assert [g["family"] for g in got] == ["hermes", "hermes", "none"]


# ---------------------------------------------------------------- the strict output parser (T3)

PTOOLS = [{"name": "Read", "description": "read", "input_schema": {
              "type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"},
                                               "pages": {"type": "array"}, "opts": {"type": "object"},
                                               "all": {"type": "boolean"}, "ratio": {"type": "number"}},
              "required": ["file_path"]}},
          {"name": "Bash", "description": "run", "input_schema": {
              "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
          {"name": "DeferredToolPlaceholder", "description": "never call", "defer_loading": True,
           "input_schema": {"type": "object", "properties": {}}}]


def call(name: str, args: Any, raw: str | None = None) -> str:
    inner = raw if raw is not None else json.dumps({"name": name, "arguments": args})
    return f"<tool_call>\n{inner}\n</tool_call>"


READ = call("Read", {"file_path": "a.txt"})
BASH = call("Bash", {"command": "ls -la"})
# name -> (model output, finish, expected tool_use inputs (name, input) in order, stop_reason, rejected reasons)
PARSE: dict[str, tuple[str, str, list[tuple[str, dict]], str, list[str]]] = {
    "plain_text": ("Hello world.", "eos", [], "end_turn", []),
    "plain_at_length": ("Hello wor", "length", [], "max_tokens", []),
    "one_call": (READ, "eos", [("Read", {"file_path": "a.txt"})], "tool_use", []),
    "one_call_full_types": (call("Read", {"file_path": "a", "limit": 3, "pages": [1], "opts": {"x": 1}, "all": True,
                                          "ratio": 0.5}), "eos",
                            [("Read", {"file_path": "a", "limit": 3, "pages": [1], "opts": {"x": 1}, "all": True,
                                       "ratio": 0.5})], "tool_use", []),
    "two_calls": (READ + "\n" + BASH, "eos", [("Read", {"file_path": "a.txt"}), ("Bash", {"command": "ls -la"})],
                  "tool_use", []),
    "call_after_text": ("Let me look.\n" + READ, "eos", [("Read", {"file_path": "a.txt"})], "tool_use", []),
    "trailing_whitespace": (READ + "\n\n", "eos", [("Read", {"file_path": "a.txt"})], "tool_use", []),
    "text_after_call": (READ + "\nDone.", "eos", [], "end_turn", ["text_after_call"]),
    "malformed_json": (call("Read", None, '{"name": "Read", "arguments": {"file_path": "a.txt"}'), "eos", [],
                       "end_turn", ["malformed_json"]),
    "two_objects": (call("Read", None, '{"name": "Read", "arguments": {}} {"name": "Bash", "arguments": {}}'), "eos",
                    [], "end_turn", ["malformed_json"]),
    "trailing_garbage": (call("Read", None, '{"name": "Read", "arguments": {"file_path": "a"}} x'), "eos", [],
                         "end_turn", ["malformed_json"]),
    "arguments_not_object": (call("Read", None, '{"name": "Read", "arguments": "a.txt"}'), "eos", [], "end_turn",
                             ["not_an_object"]),
    "unknown_tool": (call("Write", {"file_path": "a"}), "eos", [], "end_turn", ["unknown_tool"]),
    "deferred_placeholder": (call("DeferredToolPlaceholder", {}), "eos", [], "end_turn", ["unknown_tool"]),
    "missing_required": (call("Read", {"limit": 3}), "eos", [], "end_turn", ["missing_required"]),
    "wrong_type": (call("Read", {"file_path": "a", "limit": "10"}), "eos", [], "end_turn", ["wrong_type"]),
    "bool_is_not_integer": (call("Read", {"file_path": "a", "limit": True}), "eos", [], "end_turn", ["wrong_type"]),
    "unterminated_eos": ('<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.txt"}}', "eos", [], "end_turn",
                         ["unterminated"]),
    "unterminated_length": ('<tool_call>\n{"name": "Read", "argu', "length", [], "max_tokens", ["unterminated"]),
    "literal_in_code_block": ("Example:\n```\n" + READ + "\n```", "eos", [], "end_turn", ["text_after_call"]),
}


@pending
@pytest.mark.parametrize("name", list(PARSE))
def test_t3_hermes_parser(name):
    """T3: a valid call becomes a tool_use; anything else goes out as the raw text (exactly, all text blocks joined),
    with a rejection reason, never a guessed or repaired call."""
    text, finish, calls, stop, rejected = PARSE[name]
    got = seam([{"op": "parse", "family": "hermes", "tools": PTOOLS, "tool_choice": "auto", "chunks": [text],
                 "finish": finish}])[0]
    uses = [b for b in got["blocks"] if b["type"] == "tool_use"]
    assert [(u["name"], u["input"]) for u in uses] == calls
    assert [list(u["input"]) for u in uses] == [list(c[1]) for c in calls]  # key order as emitted
    assert all(TOOLU.fullmatch(u["id"]) for u in uses) and len({u["id"] for u in uses}) == len(uses)
    assert got["stop_reason"] == stop and got["rejected"] == rejected
    texts = "".join(b["text"] for b in got["blocks"] if b["type"] == "text")
    assert all(b["type"] != "text" or b["text"].strip() for b in got["blocks"])  # no whitespace-only text block
    if rejected or not calls:
        assert texts == text  # fail closed: the raw output, verbatim
    else:
        assert "<tool_call>" not in texts and texts.strip() == text[:text.find("<tool_call>")].strip()
    assert "".join(got["text_deltas"]) == texts


@pending
def test_t3_tool_choice_none_rejects_every_call():
    got = seam([{"op": "parse", "family": "hermes", "tools": PTOOLS, "tool_choice": "none", "chunks": [READ],
                 "finish": "eos"}])[0]
    assert [b["type"] for b in got["blocks"]] == ["text"] and got["blocks"][0]["text"] == READ
    assert got["stop_reason"] == "end_turn" and got["rejected"] == ["tool_choice_none"]


@pending
@pytest.mark.parametrize("chunks", [
    ["Sure.", "\n<tool", "_call>\n", '{"name": "Read", "arguments": {"file_path": "a.txt"}}', "\n</tool_call>"],
    ["Sure.\n<", "tool_call>", '\n{"name": "Read", "arguments": {"file_path": "a.txt"}}\n</tool', "_call>"],
], ids=["split_tag", "split_lt"])
def test_t3_holdback_never_streams_part_of_a_call(chunks):
    """A suffix that could start <tool_call> is held back (the StopMatcher rule): no text_delta carries any of it."""
    got = seam([{"op": "parse", "family": "hermes", "tools": PTOOLS, "tool_choice": "auto", "chunks": chunks,
                 "finish": "eos"}])[0]
    assert [b["type"] for b in got["blocks"]] == ["text", "tool_use"] and got["stop_reason"] == "tool_use"
    assert "<" not in "".join(got["text_deltas"]) and got["blocks"][0]["text"].strip() == "Sure."


@pending
def test_t3_holdback_is_released():
    """A held-back '<' that does not become a call is emitted (nothing is lost at a chunk boundary or at the end)."""
    got = seam([{"op": "parse", "family": "hermes", "tools": PTOOLS, "tool_choice": "auto",
                 "chunks": ["a <", "b <tool", "x> c <"], "finish": "eos"}])[0]
    assert got["blocks"] == [{"type": "text", "text": "a <b <toolx> c <"}] and got["rejected"] == []
    assert "".join(got["text_deltas"]) == "a <b <toolx> c <"


XML_PARSE = {  # the Qwen3-Coder family (design 3.3): values are strings, typed back from input_schema
    "one_call": ("<tool_call>\n<function=Read>\n<parameter=file_path>\na.txt\n</parameter>\n<parameter=limit>\n3\n"
                 "</parameter>\n</function>\n</tool_call>", [("Read", {"file_path": "a.txt", "limit": 3})], []),
    "bad_integer": ("<tool_call>\n<function=Read>\n<parameter=file_path>\na\n</parameter>\n<parameter=limit>\nten\n"
                    "</parameter>\n</function>\n</tool_call>", [], ["wrong_type"]),
    "unknown_tool": ("<tool_call>\n<function=Write>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>", [],
                     ["unknown_tool"]),
    "missing_required": ("<tool_call>\n<function=Read>\n</function>\n</tool_call>", [], ["missing_required"]),
}


@pending
@pytest.mark.parametrize("name", list(XML_PARSE))
def test_t3_xml_family(name):
    require_later()
    text, calls, rejected = XML_PARSE[name]
    got = seam([{"op": "parse", "family": "xml", "tools": PTOOLS, "tool_choice": "auto", "chunks": [text],
                 "finish": "eos"}])[0]
    assert [(b["name"], b["input"]) for b in got["blocks"] if b["type"] == "tool_use"] == calls
    assert got["rejected"] == rejected


# ---------------------------------------------------------------- the server with the fake engine (T4, T5)

def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Servers:
    """carthage-server --fake-engine processes, one per (reply, max_len, extra flags), started on first use from a
    test body (so a pending test never launches one) and stopped at the end of the module."""

    def __init__(self, keyfile: Path, logs: Path):
        self.keyfile, self.logs = keyfile, logs
        self.procs: dict[tuple, tuple[subprocess.Popen, str]] = {}

    def __call__(self, reply: str, max_len: int = 2048, *extra: str) -> str:
        require_server()
        assert SERVER.exists(), f"{SERVER} is not built (make build/carthage-server)"
        k = (reply, max_len, extra)
        if k not in self.procs:
            port = free_port()
            log = self.logs / f"server{len(self.procs)}.log"
            p = subprocess.Popen([str(SERVER), "--model-dir", str(QWEN25), "--fake-engine", reply, "--max-len",
                                  str(max_len), "--api-key-file", str(self.keyfile), "--port", str(port), "--model-id",
                                  MODEL_ID, "--model-alias", ALIAS, "--rate-per-minute", "0", *extra],
                                 stdout=subprocess.DEVNULL, stderr=log.open("w"))
            url = f"http://127.0.0.1:{port}"
            httpx = pytest.importorskip("httpx")
            for _ in range(100):
                try:
                    if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    if p.poll() is not None:
                        raise AssertionError(f"carthage-server exited: {log.read_text()}") from None
                    time.sleep(0.1)
            self.procs[k] = (p, url)
        return self.procs[k][1]

    def close(self) -> None:
        for p, _ in self.procs.values():
            p.terminate()
            p.wait(10)


@pytest.fixture(scope="module")
def serve(tmp_path_factory):
    key = tmp_path_factory.mktemp("k") / "key"
    key.write_text(KEY + "\n")
    os.chmod(key, 0o600)
    s = Servers(key, tmp_path_factory.mktemp("logs"))
    yield s
    s.close()


HELLO = "Hello world."
LONG = "word " * 3000
CALL = "Listing.\n" + call("Bash", {"command": "ls -la", "description": "List files"})
BAD = "Listing.\n" + call("Bash", None, '{"name": "Bash", "arguments": {"command": "ls"')
DEFERRED = call("DeferredToolPlaceholder", {})
PATH = "/v1/messages?beta=true"  # what Claude Code calls (the query is ignored)


def headers(name: str = "bare", seq: int = 1, auth: dict[str, str] | None = None) -> dict[str, str]:
    """The fixture's own headers (anthropic-version, anthropic-beta, ...) with the redacted auth replaced."""
    h = {k: v for k, v in capture(name, seq)["headers"].items() if v != "<redacted>"}
    if not auth:
        auth = {"x-api-key": KEY}
    return dict(h, **auth)


def post(url: str, b: dict[str, Any], h: dict[str, str] | None = None, path: str = PATH) -> Any:
    import httpx
    return httpx.post(url + path, json=b, headers=headers() if h is None else h, timeout=60)


def sse(url: str, b: dict[str, Any], h: dict[str, str] | None = None) -> tuple[int, list[tuple[str, dict]], str]:
    """(status, [(event, data)], raw): every event is 'event: NAME' + 'data: JSON' with data.type == NAME."""
    import httpx
    with httpx.stream("POST", url + PATH, json=b, headers=headers() if h is None else h, timeout=60) as r:
        raw = "".join(r.iter_text())
        status, ctype = r.status_code, r.headers.get("content-type", "")
    if status != 200:
        return status, [], raw
    assert ctype.startswith("text/event-stream"), ctype
    assert "[DONE]" not in raw  # the Anthropic stream has no OpenAI terminator
    ev = []
    for frame in raw.split("\n\n"):
        if not frame.strip():
            continue
        lines = frame.split("\n")
        assert len(lines) == 2 and lines[0].startswith("event: ") and lines[1].startswith("data: "), frame
        name, data = lines[0][7:], json.loads(lines[1][6:])
        assert data["type"] == name, frame
        ev.append((name, data))
    return status, ev, raw


def check_sequence(ev: list[tuple[str, dict]]) -> list[dict[str, Any]]:
    """Design 1's accepted sequence (ping anywhere); returns the blocks rebuilt from the deltas."""
    ev = [e for e in ev if e[0] != "ping"]
    assert ev[0][0] == "message_start" and ev[-2][0] == "message_delta" and ev[-1][0] == "message_stop"
    m = ev[0][1]["message"]
    assert m["type"] == "message" and m["role"] == "assistant" and m["content"] == [] and m["stop_reason"] is None
    assert m["id"].startswith("msg_") and m["model"] in (ALIAS, MODEL_ID) and "input_tokens" in m["usage"]
    blocks: list[dict[str, Any]] = []
    open_i = None
    for name, d in ev[1:-2]:
        if name == "content_block_start":
            assert open_i is None and d["index"] == len(blocks)
            cb = d["content_block"]
            if cb["type"] == "text":
                assert cb["text"] == ""
            else:
                assert cb["type"] == "tool_use" and cb["input"] == {} and TOOLU.fullmatch(cb["id"])
            blocks.append(dict(cb, _json=""))
            open_i = d["index"]
        elif name == "content_block_delta":
            assert open_i is not None and d["index"] == open_i
            b, delta = blocks[open_i], d["delta"]
            if b["type"] == "text":
                assert delta["type"] == "text_delta"
                b["text"] += delta["text"]
            else:
                assert delta["type"] == "input_json_delta"
                b["_json"] += delta["partial_json"]
        else:
            assert name == "content_block_stop" and d["index"] == open_i, (name, d)
            open_i = None
    assert open_i is None
    for b in blocks:
        if b["type"] == "tool_use":
            b["input"] = json.loads(b["_json"])
        del b["_json"]
    assert len({b["id"] for b in blocks if b["type"] == "tool_use"}) == sum(b["type"] == "tool_use" for b in blocks)
    md = ev[-2][1]
    assert set(md["delta"]) >= {"stop_reason", "stop_sequence"} and md["usage"]["output_tokens"] >= 0
    return blocks


def stop_of(ev: list[tuple[str, dict]]) -> str:
    return next(d for n, d in ev if n == "message_delta")["delta"]["stop_reason"]


def usage_of(ev: list[tuple[str, dict]]) -> dict[str, int]:
    u = dict(next(d for n, d in ev if n == "message_start")["message"]["usage"])
    u["output_tokens"] = next(d for n, d in ev if n == "message_delta")["usage"]["output_tokens"]
    return u


def metric(url: str, prefix: str) -> float:
    import httpx
    m = httpx.get(url + "/metrics", headers={"Authorization": f"Bearer {KEY}"}).text
    return sum(float(ln.split()[-1]) for ln in m.splitlines() if ln.startswith(prefix))


def error_of(r: Any) -> dict[str, Any]:
    j = r.json()
    assert j["type"] == "error" and set(j["error"]) >= {"type", "message"}, j
    return j["error"]


@pending
def test_t4_stream_text(serve):
    """POST /v1/messages?beta=true with stream true: one text block, end_turn, the pinned input_tokens."""
    url = serve(HELLO)
    status, ev, raw = sse(url, body("bare"))
    assert status == 200, raw
    blocks = check_sequence(ev)
    assert blocks == [{"type": "text", "text": HELLO}]
    assert stop_of(ev) == "end_turn"
    u = usage_of(ev)
    assert u["input_tokens"] == TOKENS[("bare", 1)] and u["output_tokens"] == len(ids(QWEN25, HELLO))


@pending
def test_t4_stream_tool_use(serve):
    """A Hermes call in the model's text -> a text block then a tool_use with one input_json_delta (compact JSON, key
    order kept), stop_reason tool_use."""
    url = serve(CALL, 16384, "--reuse", "512")
    status, ev, raw = sse(url, body("bare"))
    assert status == 200, raw
    blocks = check_sequence(ev)
    assert [b["type"] for b in blocks] == ["text", "tool_use"] and blocks[0]["text"].strip() == "Listing."
    assert blocks[1]["name"] == "Bash" and blocks[1]["input"] == {"command": "ls -la", "description": "List files"}
    deltas = [d["delta"]["partial_json"] for n, d in ev if n == "content_block_delta" and d["index"] == 1]
    assert deltas == [json.dumps({"command": "ls -la", "description": "List files"}, separators=(",", ":"))]
    assert stop_of(ev) == "tool_use"


@pending
def test_t4_non_streaming(serve):
    url = serve(CALL, 16384, "--reuse", "512")
    r = post(url, dict(body("bare"), stream=False))
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["type"] == "message" and m["role"] == "assistant" and m["stop_reason"] == "tool_use"
    assert [b["type"] for b in m["content"]] == ["text", "tool_use"] and TOOLU.fullmatch(m["content"][1]["id"])
    assert m["content"][1]["input"] == {"command": "ls -la", "description": "List files"}
    assert m["usage"]["input_tokens"] == TOKENS[("bare", 1)]


@pending
@pytest.mark.parametrize("reply,reason", [(BAD, "malformed_json"), (DEFERRED, "unknown_tool")],
                         ids=["malformed", "deferred_placeholder"])
def test_t4_a_bad_call_never_becomes_a_tool_use(serve, reply, reason):
    """Fail closed: the raw text as text, end_turn, carthage_tool_call_rejected_total{reason} + 1. The deferred
    placeholder is never rendered, so never callable."""
    url = serve(reply)
    name = f'carthage_tool_call_rejected_total{{reason="{reason}"}}'
    before = metric(url, name)
    status, ev, raw = sse(url, body("bare"))
    assert status == 200, raw
    blocks = check_sequence(ev)
    assert all(b["type"] == "text" for b in blocks) and "".join(b["text"] for b in blocks) == reply
    assert stop_of(ev) == "end_turn"
    assert metric(url, name) == before + 1


@pending
def test_t4_tool_choice_none(serve):
    url = serve(CALL, 16384, "--reuse", "512")
    status, ev, raw = sse(url, dict(body("bare"), tool_choice={"type": "none"}))
    assert status == 200, raw
    blocks = check_sequence(ev)
    assert all(b["type"] == "text" for b in blocks) and stop_of(ev) == "end_turn"


@pending
def test_t4_auth(serve):
    """x-api-key (ANTHROPIC_API_KEY) and Authorization: Bearer (ANTHROPIC_AUTH_TOKEN) both accepted; --bare sends
    both. A wrong or missing key: 401 authentication_error; with both headers, every one presented must match."""
    url = serve(HELLO)
    b = dict(body("bare"), stream=False)
    for auth in ({"x-api-key": KEY}, {"Authorization": f"Bearer {KEY}"},
                 {"x-api-key": KEY, "Authorization": f"Bearer {KEY}"}):
        r = post(url, b, headers(auth=auth))
        assert r.status_code == 200, (auth, r.text)
    for auth in ({"x-api-key": "wrong-key-0123456789"}, {"Authorization": "Bearer wrong-key-0123456789"},
                 {"x-api-key": KEY, "Authorization": "Bearer wrong-key-0123456789"}, {}):
        h = headers(auth=auth) if auth else {k: v for k, v in headers().items() if k != "x-api-key"}
        r = post(url, b, h)
        assert r.status_code == 401 and error_of(r)["type"] == "authentication_error", (auth, r.text)


@pending
def test_t4_model_alias(serve):
    """Claude Code sends its own model names: --model-id and every --model-alias are served; any other: 404."""
    url = serve(HELLO)
    for model in (ALIAS, MODEL_ID):
        assert post(url, dict(body("bare"), model=model, stream=False)).status_code == 200
    r = post(url, dict(body("bare"), model="claude-haiku-9", stream=False))
    assert r.status_code == 404 and error_of(r)["type"] == "not_found_error" and "claude-haiku-9" in error_of(r)["message"]


@pending
def test_t4_max_tokens_is_clamped_to_the_context(serve):
    """max_tokens 128000 is an upper bound: max_new = min(max_tokens, max_len - prompt, --max-tokens-cap)."""
    url = serve(LONG, 2048)
    status, ev, raw = sse(url, body("bare"))
    assert status == 200, raw
    check_sequence(ev)
    u = usage_of(ev)
    assert stop_of(ev) == "max_tokens" and u["output_tokens"] == min(2048 - u["input_tokens"], 4096)


@pending
def test_t4_prompt_longer_than_the_context_is_refused_with_the_numbers(serve):
    url = serve(HELLO, 2048)
    r = post(url, body("default"), headers("default"))
    assert r.status_code == 400
    e = error_of(r)
    assert e["type"] == "invalid_request_error"
    m = re.search(r"prompt is (\d+) tokens; (?:the )?context limit is (\d+)", e["message"])
    assert m and (int(m[1]), int(m[2])) == (TOKENS[("default", 1)], 2048), e


@pending
@pytest.mark.parametrize("field", ["frobnicate", "top_k_extra"])
def test_t4_unknown_field_is_refused_naming_it(serve, field):
    url = serve(HELLO)
    r = post(url, dict(body("bare"), **{field: 1}))
    assert r.status_code == 400 and error_of(r)["type"] == "invalid_request_error" and field in error_of(r)["message"]


@pending
@pytest.mark.parametrize("name,seq", [("default", 1), ("tool", 1), ("tool", 2)], ids=["default", "tool-1", "tool-2"])
def test_t4_every_captured_request_is_accepted(serve, name, seq):
    """The whole Claude Code request (thinking, context_management, output_config, metadata, the anthropic-beta
    header, the turn-2 tool_use / tool_result round trip) is accepted as sent."""
    url = serve(HELLO, 16384)
    status, ev, raw = sse(url, body(name, seq), headers(name, seq))
    assert status == 200, raw
    check_sequence(ev)
    assert usage_of(ev)["input_tokens"] == TOKENS[(name, seq)]


@pending
def test_t4_count_tokens(serve):
    """Design 3.1: /v1/messages/count_tokens from the same render + encode, no engine."""
    url = serve(HELLO, 16384)
    for name in ("bare", "default"):
        r = post(url, body(name), headers(name), path="/v1/messages/count_tokens?beta=true")
        assert r.status_code == 200 and r.json() == {"input_tokens": TOKENS[(name, 1)]}, r.text


@pending
def test_t5_prefix_reuse_turn2(serve):
    """Design 3.5: turn 2's prompt starts with all of turn 1's tokens, so with --reuse 512 turn 2 reuses every whole
    512-row block of them: cache_read_input_tokens == carthage_prompt_reused_tokens_total's increase ==
    (turn-1 tokens // 512) * 512. The fake engine accounts reuse as the dense engine does (LCP with the cached
    prompt, aligned down). [calc] turn 2 shares 11,010 tokens with turn 1's prompt and 11,041 with prompt + reply (the
    fake's reply renders back identically), both 21 whole blocks: 10,752 rows, with or without the reply cached."""
    url = serve(CALL, 16384, "--reuse", "512")
    sse(url, body("bare"))  # another prompt first: turn 1 must not reuse it
    before = metric(url, "carthage_prompt_reused_tokens_total")
    _, ev1, raw1 = sse(url, body("tool", 1), headers("tool", 1))
    assert ev1, raw1
    u1 = usage_of(ev1)
    _, ev2, raw2 = sse(url, body("tool", 2), headers("tool", 2))
    assert ev2, raw2
    u2 = usage_of(ev2)
    want = TOKENS[("tool", 1)] // ALIGN * ALIGN
    assert u1["input_tokens"] == TOKENS[("tool", 1)] and u2["input_tokens"] == TOKENS[("tool", 2)]
    assert u1.get("cache_read_input_tokens", 0) < ALIGN  # unrelated cached prompt: at most a shared header block
    assert u2["cache_read_input_tokens"] == want
    after = metric(url, "carthage_prompt_reused_tokens_total")
    assert after - before == u1.get("cache_read_input_tokens", 0) + want


def test_pending_marker_is_honest():
    """The marker module itself: before the stage, the gates raise MessagesPending (so the xfails above are the
    pending kind), the later gate stays pending, and the stage marker is not yet in server_main.cpp."""
    from messages_pending import stage_in
    if stage_in():
        pytest.skip("the stage is in: the gates are hard failures now")
    for gate in (require_server, require_seam, require_later):
        with pytest.raises(MessagesPending):
            gate()
