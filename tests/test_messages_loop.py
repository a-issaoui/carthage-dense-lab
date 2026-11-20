"""tools/messages_loop.py (FIXES G342): the scripted /v1/messages agent loop of G271's measurement. Pure functions on
synthetic streams, then the loop against the fake engine (CPU only)."""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import messages_loop as ml  # noqa: E402

SERVER = Path(os.environ.get("CARTHAGE_SERVER_BIN", ROOT / "build/carthage-server"))
PDEATH = ["setpriv", "--pdeathsig", "TERM"]  # FIXES G344: a killed pytest takes its servers with it
QWEN25 = ROOT / "models/hf/Qwen2.5-1.5B-Instruct"
FIX = ROOT / "tests/fixtures/claude_code/capture_bare.jsonl"
KEY = "test-key-0123456789abcdef"
CALL = 'Reading.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.txt"}}\n</tool_call>'


def stream(*events: dict) -> list[str]:
    return [x for e in events for x in (f"event: {e['type']}", "data: " + json.dumps(e), "")]


TOOL_STREAM = stream(
    {"type": "message_start", "message": {"usage": {"input_tokens": 30, "cache_read_input_tokens": 70}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Rea"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ding."}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1,
     "content_block": {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"file_'}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": 'path": "a"}'}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
    {"type": "message_stop"})


def test_assemble_rebuilds_the_assistant_turn():
    ticks = iter(range(100))
    events, t = ml.parse_sse(TOOL_STREAM, clock=lambda: next(ticks))
    a = ml.assemble(events)
    assert t == 0 and a["stop_reason"] == "tool_use"
    assert a["usage"] == {"input_tokens": 30, "cache_read_input_tokens": 70, "output_tokens": 9}
    assert a["content"] == [{"type": "text", "text": "Reading."},
                            {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "a"}}]


def test_reply_matches_tool_ids_and_cycles_the_canned_results():
    content = [{"type": "tool_use", "id": "x1", "name": "Read", "input": {}},
               {"type": "tool_use", "id": "x2", "name": "Read", "input": {}},
               {"type": "tool_use", "id": "x3", "name": "Bash", "input": {}}]
    used: dict[str, int] = {}
    r = ml.reply_to(content, {"Read": ["A", "B"], "*": ["ok"]}, used, ["later"])
    assert r is not None
    assert [(b["tool_use_id"], b["content"]) for b in r["content"]] == [("x1", "A"), ("x2", "B"), ("x3", "ok")]
    r = ml.reply_to(content[:1], {"Read": ["A", "B"]}, used, [])
    assert r is not None and r["content"][0]["content"] == "A"  # the third Read: cycled


def test_reply_falls_back_to_the_script_then_ends():
    texts = ["next"]
    text = [{"type": "text", "text": "done"}]
    assert ml.reply_to(text, {}, {}, texts) == {"role": "user", "content": "next"}
    assert ml.reply_to(text, {}, {}, texts) is None


def test_answer_hash_ignores_the_servers_tool_ids():
    a = [{"type": "tool_use", "id": "toolu_a", "name": "Read", "input": {"p": 1}}]
    b = [{"type": "tool_use", "id": "toolu_b", "name": "Read", "input": {"p": 1}}]
    c = [{"type": "tool_use", "id": "toolu_a", "name": "Read", "input": {"p": 2}}]
    assert ml.answer_hash(a) == ml.answer_hash(b) != ml.answer_hash(c)
    assert ml.answer_hash(a, "tool_use", 9) != ml.answer_hash(a, "end_turn", 9) != ml.answer_hash(a, "end_turn", 8)


def test_cost_model():
    # the plan's check: rows 1,140 -> 1,379 on the 7B = 1.146 s
    assert ml.predicted_ttft([0.32, 2.37, 0.432], 1379, 1140) == pytest.approx(1.146, abs=0.002)
    assert ml.predicted_ttft(None, 10, 0) is None


class Scripted:
    """A client whose answers are scripted: tool calls for the first turns of a task, then text."""

    def __init__(self, calls: int, flip_at: int = -1) -> None:
        self.calls, self.flip_at, self.bodies = calls, flip_at, []

    def turn(self, body: dict) -> dict:
        i = len(self.bodies)
        self.bodies.append(body)
        t = (len(body["messages"]) - 1) // 2
        text = "other" if i == self.flip_at else f"t{t}"
        content: list[dict] = [{"type": "text", "text": text}]
        if t < self.calls:
            content.append({"type": "tool_use", "id": f"toolu_{i}", "name": "Read", "input": {"n": t}})
        n = 100 + 10 * len(body["messages"])
        return {"content": content, "errors": [], "stop_reason": "tool_use" if t < self.calls else "end_turn",
                "usage": {"input_tokens": n - 64, "cache_read_input_tokens": 64, "output_tokens": 5},
                "ttft_client_s": 0.5, "ttft_server_s": 0.4, "wall_s": 1.0}


SCRIPT = {"base": {"model": "m", "max_tokens": 64}, "max_turns": 3, "gaps_ms": [50, 2000],
          "tool_results": {"Read": ["file one", "file two"]}, "cost_model": [0.3, 2.0, 0.5],
          "tasks": [{"name": "a", "user": ["do a"]}, {"name": "b", "user": ["do b", "and then"]}]}


def test_run_follows_the_script():
    c, slept = Scripted(calls=1), []
    res = ml.run(c, SCRIPT, sleep=slept.append)
    # task a: a tool call, its result, a text answer, nothing scripted -> 2 turns; task b: the same, then the
    # scripted follow-up -> 3 turns (max_turns)
    assert [(t["task"], t["turn"]) for t in res["turns"]] == [("a", 1), ("a", 2), ("b", 1), ("b", 2), ("b", 3)]
    assert slept == [0.05, 0.05, 2.0] and [t["gap_ms"] for t in res["turns"]] == [0, 50, 0, 50, 2000]
    second = c.bodies[1]["messages"]
    assert second[1]["role"] == "assistant" and second[2]["content"][0]["tool_use_id"] == "toolu_0"
    assert second[2]["content"][0]["content"] == "file one" and c.bodies[1]["stream"] is True
    assert c.bodies[4]["messages"][-1] == {"role": "user", "content": "and then"}
    t = res["turns"][0]
    assert (t["n"], t["k"], t["output_tokens"], t["tools"]) == (110, 64, 5, ["Read"])
    assert t["ttft_predicted_s"] == pytest.approx(0.3 + 2e-3 * 46 + 0.5e-6 * (110 ** 2 - 64 ** 2), abs=1e-4)
    assert res["total_ttft_server_s"] == pytest.approx(2.0) and res["total_wall_s"] == pytest.approx(5 + 2.1)


def test_a_task_can_carry_its_own_tool_results():
    """G271 queue review r1 #3: the counters restart per task, so a task's own results decide what its tools get."""
    c = Scripted(calls=1)
    s = dict(SCRIPT, tasks=[{"name": "a", "user": ["do a"]},
                            {"name": "b", "user": ["do b"], "tool_results": {"Read": ["tests passed"]}}])
    ml.run(c, s, sleep=lambda _s: None)
    got = [m["content"][0]["content"] for b in c.bodies for m in b["messages"][-1:] if isinstance(m["content"], list)]
    assert got == ["file one", "tests passed"]


def test_compare_reports_the_first_difference():
    ref = ml.run(Scripted(calls=1), SCRIPT, sleep=lambda _s: None)
    same = ml.run(Scripted(calls=1), SCRIPT, sleep=lambda _s: None)
    other = ml.run(Scripted(calls=1, flip_at=3), SCRIPT, sleep=lambda _s: None)
    res = ml.compare(ref, {"same": same, "other": other})
    assert res["exact"] is False and res["arms"]["same"]["first_difference"] is None
    assert res["arms"]["other"]["first_difference"] == {"index": 3, "task": "b", "turn": 2}
    assert res["arms"]["same"]["ttft_ratio"] == 1.0 and res["arms"]["same"]["reused_rows"] == 5 * 64


def test_compare_cli(tmp_path):
    ref = ml.run(Scripted(calls=1), SCRIPT, sleep=lambda _s: None)
    short = dict(ref, turns=ref["turns"][:-1])
    for name, r in (("off", ref), ("arm", ref), ("short", short)):
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    assert ml.main(["compare", str(tmp_path / "off.json"), str(tmp_path / "arm.json")]) == 0
    assert ml.main(["compare", str(tmp_path / "off.json"), str(tmp_path / "short.json")]) == 1
    assert ml.main(["compare", str(tmp_path / "off.json")]) == 2


def test_only_loopback():
    with pytest.raises(SystemExit):
        ml.Client("http://example.com:80", KEY)


def test_loop_on_the_fake_engine(tmp_path):
    """End to end on the fake engine: a bare Claude Code request, a tool call each turn, the canned results sent back
    with the server's ids, two runs equal."""
    if not SERVER.exists() or not QWEN25.exists():
        pytest.skip("build/carthage-server or the Qwen2.5 tokenizer is missing")
    key = tmp_path / "key"
    key.write_text(KEY + "\n")
    os.chmod(key, 0o600)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = {k: v for k, v in json.loads(FIX.read_text().splitlines()[0])["body"].items() if k != "messages"}
    base["max_tokens"] = 64
    script = {"base": base, "max_turns": 3, "gaps_ms": [10], "tool_results": {"Read": ["one", "two " * 40]},
              "cost_model": [0.0, 1.0, 0.0], "tasks": [{"name": "t", "user": ["Read a.txt"]}]}
    (tmp_path / "script.json").write_text(json.dumps(script))
    p = subprocess.Popen([*PDEATH, str(SERVER), "--model-dir", str(QWEN25), "--fake-engine", CALL, "--max-len", "4096",
                          "--api-key-file", str(key), "--port", str(port), "--model-id", "qwen2.5", "--model-alias",
                          base["model"], "--rate-per-minute", "0", "--reuse", "512",
                          # one canned call answers every turn: counted, not ended (the default since N5 G645)
                          "--repeat-turn", "count"],
                         stdout=subprocess.DEVNULL, stderr=(tmp_path / "server.log").open("w"))
    try:
        url = f"http://127.0.0.1:{port}"
        c = ml.Client(url, KEY)
        for _ in range(100):
            try:
                c.metric("carthage_ttft_seconds_sum")
                break
            except OSError:
                assert p.poll() is None, (tmp_path / "server.log").read_text()
                time.sleep(0.1)
        outs = []
        for i in range(2):
            out = tmp_path / f"run{i}.json"
            assert ml.main(["--url", url, "--key-file", str(key), "--script", str(tmp_path / "script.json"),
                            "--out", str(out)]) == 0
            outs.append(json.loads(out.read_text()))
    finally:
        p.terminate()
        p.wait(10)
    turns = outs[0]["turns"]
    assert len(turns) == 3 and all(t["tools"] == ["Read"] and t["stop_reason"] == "tool_use" for t in turns)
    assert turns[0]["n"] < turns[1]["n"] < turns[2]["n"] and turns[2]["n"] - turns[1]["n"] > 40  # the longer result
    assert all(t["ttft_client_s"] is not None and t["ttft_predicted_s"] is not None for t in turns)
    assert outs[1]["turns"][0]["k"] >= 512  # the second run reuses the first run's prompt (512-row blocks)
    assert ml.compare(outs[0], {"again": outs[1]})["exact"]
