"""N35 stage 6 P5 (research/n5/plans/2026-11-18_kat_stage6_snapshots_reuse_cancel.md D9, P5 and review round 2 item 9;
register G532): carthage-server's repeat-turn breaker, detection only. When a request's answer repeats the previous
answer the server gave exactly, compared by token ids (never by text: two spellings of the same text are different
turns), the server counts it (carthage_repeat_turn_total) and writes one stderr line; nothing else changes (the
answer, its finish and every other request are as before), until G532 records the breaker's action.

The native fake engine (no GPU) with --fake-reply-ids: its replies as token ids, one list per run in turn. Mutant:
CARTHAGE_TEST_FAULT=repeat_by_text (the answers compared by their text)."""
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import pytest

from test_server_native import BIN, MODEL, PDEATH, free_port

httpx = pytest.importorskip("httpx")
pytestmark = pytest.mark.skipif(not BIN.exists() or not (MODEL / "tokenizer.json").exists(),
                                reason="needs build/carthage-server and the Qwen3-0.6B tokenizer")
LINE = "carthage-server: repeat turn:"
METRIC = "carthage_repeat_turn_total"


@pytest.fixture(scope="module")
def spellings() -> Tuple[List[int], List[int], str]:
    """Two token spellings of one text (byte-level BPE: the pieces' bytes concatenate), and the text."""
    from runtime.native_tokenizer import NativeTokenizer
    tok = NativeTokenizer(str(MODEL))
    text = "Hello world, again"
    one = tok.encode(text, add_special_tokens=False)
    two = tok.encode("Hel", add_special_tokens=False) + tok.encode("lo world, again", add_special_tokens=False)
    assert one != two and tok.decode(one) == tok.decode(two) == text
    return one, two, text


Step = Union[str, Dict[str, Any]]


def unread_stream(port: int, body: Dict[str, Any], wait_s: float = 3.0) -> None:
    """A streaming chat request whose client never reads: the server's stream buffer overflows and the answer stops;
    the socket is closed after wait_s."""
    data = json.dumps(body).encode()
    s = socket.create_connection(("127.0.0.1", port))
    try:
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data)
        time.sleep(wait_s)
    finally:
        s.close()


def serve(tmp_path: Path, replies: List[List[int]], prompts: Sequence[Step], fault: str = "",
          args: Sequence[str] = ("--max-len", "256")) -> Tuple[List[Dict], str, str]:
    """The fake server over the steps in order: a prompt (/v1/completions, greedy, 32 tokens), or a dict of body
    fields over those ("unread": a streaming chat request whose client never reads, no answer recorded here):
    (the answers, /metrics, stderr)."""
    port = free_port()
    log = tmp_path / f"err{port}.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_")}
    if fault:
        env["CARTHAGE_TEST_FAULT"] = fault
    spec = ";".join(",".join(map(str, r)) for r in replies)
    with open(log, "w") as err:
        p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--fake-engine", "x", "--fake-reply-ids", spec,
                              *args, "--insecure-local", "--port", str(port), "--model-id", "qwen3",
                              "--rate-per-minute", "0"], stdout=subprocess.DEVNULL, stderr=err, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(150):
            try:
                if httpx.get(url + "/healthz", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.1)
        out = []
        for pr in prompts:
            if isinstance(pr, dict) and pr.get("unread"):
                unread_stream(port, {k: v for k, v in pr.items() if k != "unread"})
                continue
            body: Dict[str, Any] = {"model": "qwen3", "prompt": pr, "max_tokens": 32, "temperature": 0}
            if isinstance(pr, dict):
                body = {**body, **pr}
            r = httpx.post(url + "/v1/completions", json=body, timeout=60)
            assert r.status_code == 200, r.text
            out.append(r.json()["choices"][0])
        metrics = httpx.get(url + "/metrics", timeout=10).text
    finally:
        p.terminate()
        p.wait(10)
    return out, metrics, log.read_text()


def counted(metrics: str) -> float:
    return float(next(ln.split()[-1] for ln in metrics.splitlines() if ln.startswith(METRIC + " ")))


def test_a_repeated_answer_is_counted_once_per_repeat_and_logged(tmp_path, spellings):
    """Replies a, a, b, a (by ids): the second answer repeats the first (1), the fourth does not repeat the third (b),
    so the count is 1 and one line is written; the answers are the replies' text, finished as before."""
    one, _, text = spellings
    other = one[:2]
    out, metrics, err = serve(tmp_path, [one, one, other, one], ["Hi", "Hi again", "And", "Once more"])
    assert [c["text"] for c in out] == [text, text, out[2]["text"], text] and out[2]["text"] != text, out
    assert all(c["finish_reason"] == out[0]["finish_reason"] for c in out), out
    assert f"# TYPE {METRIC} counter" in metrics and counted(metrics) == 1, metrics
    lines = [x for x in err.splitlines() if x.startswith(LINE)]
    assert len(lines) == 1 and f"{len(one)} token ids" in lines[0] and "G532" in lines[0], err[-2000:]


def test_a_server_that_never_repeats_reports_zero(tmp_path, spellings):
    one, _, _ = spellings
    _, metrics, err = serve(tmp_path, [one, one[:2]], ["Hi", "Hi"])
    assert counted(metrics) == 0 and LINE not in err


@pytest.mark.parametrize("mutant", ["", "repeat_by_text"])
def test_b_the_comparison_is_on_token_ids_never_on_text(tmp_path, spellings, mutant):
    """Replies one, two, two: the same text in two spellings, then the second spelling again. By ids only the third
    answer repeats (1); compared by text (the mutant) the second does too (2)."""
    one, two, text = spellings
    out, metrics, _ = serve(tmp_path, [one, two, two], ["Hi", "Hi", "Hi"], fault=mutant)
    assert [c["text"] for c in out] == [text] * 3, out
    assert (counted(metrics) == 1) == (not mutant), metrics


def test_c_empty_answers_in_a_row_are_repeats(tmp_path):
    """An empty answer (the stop id first) is a completed answer too: three in a row are two repeats."""
    out, metrics, _ = serve(tmp_path, [[], [], []], ["Hi", "Hi", "Hi"])
    assert [c["text"] for c in out] == ["", "", ""], out
    assert counted(metrics) == 2, metrics


def test_d_a_textual_stop_ends_the_same_answer_as_the_stop_id(tmp_path, spellings):
    """The ids compared are the served answer's: the reply then " STOP here" cut by the stop string "STOP" repeats the
    reply ended by the stop id (the tokens of the stop string and after it are not the answer's)."""
    from runtime.native_tokenizer import NativeTokenizer
    one, _, text = spellings
    tail = NativeTokenizer(str(MODEL)).encode(" STOP here", add_special_tokens=False)
    out, metrics, _ = serve(tmp_path, [one, one + tail], [{"prompt": "Hi", "stop": ["STOP"]}] * 2)
    assert out[0]["text"] == text and out[1]["text"].rstrip() == text, out
    assert counted(metrics) == 1, metrics


def test_e_an_answer_cut_by_a_stream_overflow_is_not_a_completed_answer(tmp_path):
    """A full reply, then the same reply streamed to a client that never reads (the stream buffer overflows and the
    answer stops part way), then the full reply again: the third repeats the first (1); recorded as an answer, the
    overflowed part would hide it (0)."""
    reply = [15 + i % 10 for i in range(12000)]  # the digits, one token each
    big = {"prompt": "Hi", "max_tokens": 12000}
    stream = {"unread": True, "model": "qwen3", "messages": [{"role": "user", "content": "Hi"}], "stream": True,
              "max_tokens": 12000, "logprobs": True, "top_logprobs": 20}
    out, metrics, _ = serve(tmp_path, [reply] * 3, [big, stream, big],
                            args=("--max-len", "16384", "--max-tokens-cap", "16384", "--reply-repeat", "off"))  # the digits repeat (G640)
    assert len(out) == 2 and out[0]["text"] == out[1]["text"] and len(out[0]["text"]) == 12000, len(out)
    assert counted(metrics) == 1, metrics


def test_f_every_repeat_family_is_written_at_zero_under_off(tmp_path):
    """A stable scrape schema (N5 G719 adds two families): every repeat counter is present, a counter, and 0 on a
    server started with --repeat-turn off, whatever the answers."""
    _, metrics, err = serve(tmp_path, [[], []], ["Hi", "Hi"], args=("--max-len", "256", "--repeat-turn", "off"))
    for name in ("carthage_repeat_turn_total", "carthage_repeat_turn_ended_total", "carthage_repeat_nudge_total",
                 "carthage_repeat_turn_spared_total", "carthage_repeat_turn_reminded_total",
                 "carthage_repeat_turn_reminded_later_total", "carthage_repeat_turn_ended_unedited_total"):
        assert f"# TYPE {name} counter" in metrics, name
        assert [ln for ln in metrics.splitlines() if ln.startswith(name + " ")] == [name + " 0.0"], name
    assert LINE not in err
