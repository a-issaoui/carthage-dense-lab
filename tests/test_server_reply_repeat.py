"""N5 G640 (research/n5/plans/2026-11-20_g640_in_reply_repeat_stop.md, revision 1): carthage-server stops a reply that
repeats itself. When the reply's bytes end with at least K whole consecutive copies of their last p bytes (p up to P)
covering at least C bytes, generation stops and the reply is served exactly as one that reached max_tokens there:
nothing is cut, closed, dropped or added, and an unfinished tool call is never served as a call. --reply-repeat
off|stop (default stop), --reply-repeat-copies K, --reply-repeat-bytes C, --reply-repeat-period P;
carthage_reply_repeat_stopped_total and one stderr line per stop. The rule itself: tests/test_reply_repeat.py; the
startup line's "reply_repeat": tests/test_serve_gpu.py.

The native fake engine (no GPU). Mutant: CARTHAGE_TEST_FAULT=reply_repeat_ignored (the rule's verdict is not read)."""
import os
from typing import Any

import pytest

import test_server_repeat_turn as rt
from test_server_messages import (KEY, QWEN25, Servers, _run_server, body, check_sequence, ids, metric, post, sse,
                                  stop_of, usage_of)

STOP = ("--reply-repeat", "stop")


@pytest.fixture(scope="module")
def serve(tmp_path_factory):
    key = tmp_path_factory.mktemp("k") / "key"
    key.write_text(KEY + "\n")
    os.chmod(key, 0o600)
    s = Servers(key, tmp_path_factory.mktemp("logs"))
    yield s
    s.close()


METRIC = "carthage_reply_repeat_stopped_total"
LINE = "    assert weekdays_between(date(2026, 11, %d), date(2026, 12, %d)) == %d  # case\n"
BLOCK = "".join(LINE % (i, i + 1, 20 + i) for i in range(1, 6))  # about 400 bytes with no smaller period
INTRO = "Checking the function.\n"
CALL_HEAD = 'Running.\n<tool_call>\n{"name": "Bash", "arguments": {"command": "python3 -c \\"\\n'


def capped(serve, reply: str, n: int) -> list[dict[str, Any]]:
    """The blocks and stop reason of the same reply on a server without the rule, cut at n tokens by max_tokens."""
    status, ev, raw = sse(serve(reply, 16384), dict(body("bare"), max_tokens=n))
    assert status == 200, raw
    return check_sequence(ev) + [{"stop": stop_of(ev)}]


@pytest.mark.parametrize("reply", [INTRO + BLOCK * 9, CALL_HEAD + BLOCK * 9], ids=["text", "open_tool_call"])
def test_a_reply_that_repeats_is_served_as_one_that_reached_max_tokens_there(serve, reply):
    url = serve(reply, 16384, *STOP)
    before = metric(url, METRIC)
    status, ev, raw = sse(url, body("bare"))
    assert status == 200, raw
    blocks, n = check_sequence(ev), usage_of(ev)["output_tokens"]
    assert stop_of(ev) == "max_tokens" and all(b["type"] == "text" for b in blocks)
    four, five = len(ids(QWEN25, reply.split(BLOCK)[0] + BLOCK * 4)), len(ids(QWEN25, reply.split(BLOCK)[0] + BLOCK * 5))
    assert four - 2 <= n < five, (n, four, five)  # the fourth copy's last token, not one copy more
    assert blocks + [{"stop": "max_tokens"}] == capped(serve, reply, n)
    assert metric(url, METRIC) == before + 1
    r = post(url, dict(body("bare"), stream=False))  # the same without a stream
    assert r.status_code == 200 and r.json()["stop_reason"] == "max_tokens", r.text
    assert [b for b in r.json()["content"] if b["type"] != "text"] == [] and r.json()["usage"]["output_tokens"] == n
    assert metric(url, METRIC) == before + 2


@pytest.mark.parametrize("reply", [INTRO + BLOCK * 3 + "Done.", (INTRO + BLOCK) * 3, "x" * 200 + " end"],
                         ids=["three_copies", "a_call_written_three_times", "a_short_run"])
def test_a_reply_below_the_rule_is_the_reply_of_a_server_without_it(serve, reply):
    on, off = serve(reply, 16384, *STOP), serve(reply, 16384)
    got = [sse(u, body("bare")) for u in (on, off)]
    assert got[0][0] == got[1][0] == 200
    assert check_sequence(got[0][1]) == check_sequence(got[1][1]) and stop_of(got[0][1]) == stop_of(got[1][1]) == "end_turn"
    assert usage_of(got[0][1])["output_tokens"] == usage_of(got[1][1])["output_tokens"]
    assert metric(on, METRIC) == 0


def test_off_serves_the_whole_reply_and_keeps_the_metric_family_at_zero(serve):
    reply = INTRO + BLOCK * 9
    url = serve(reply, 16384)
    status, ev, raw = sse(url, body("bare"))
    assert status == 200 and stop_of(ev) == "end_turn" and check_sequence(ev) == [{"type": "text", "text": reply}], raw
    import httpx
    text = httpx.get(url + "/metrics", headers={"Authorization": f"Bearer {KEY}"}).text
    assert f"{METRIC} 0.0" in text.splitlines()


def test_the_three_bounds_are_the_flags(serve):
    reply = "abcdefgh" * 3 + "ABCDEFGHI" * 4  # period 8 three times, then period 9 four times
    cases = {("2", "10", "8"): "abcdefgh" * 2, ("4", "36", "9"): reply, ("4", "37", "9"): None, ("4", "36", "8"): None,
             ("5", "36", "9"): None}
    for (k, c, p), want in cases.items():
        url = serve(reply, 16384, *STOP, "--reply-repeat-copies", k, "--reply-repeat-bytes", c, "--reply-repeat-period", p)
        status, ev, raw = sse(url, body("bare"))
        assert status == 200, raw
        text = "".join(b["text"] for b in check_sequence(ev))
        if want is None:
            assert (text, stop_of(ev), metric(url, METRIC)) == (reply, "end_turn", 0), (k, c, p)
        else:  # the stop is taken at the token whose bytes complete the rule
            assert text.startswith(want) and len(text) < len(want) + 8 and stop_of(ev) == "max_tokens", (k, c, p, text)


def test_the_default_is_stop_on_every_endpoint_and_the_stop_is_logged(tmp_path):
    reply, short = ids(rt.MODEL, INTRO + BLOCK * 9), ids(rt.MODEL, INTRO + BLOCK * 3)
    out, metrics, err = rt.serve(tmp_path, [reply, short, reply], [{"prompt": "a", "max_tokens": 4000},
                                                                   {"prompt": "b", "max_tokens": 4000},
                                                                   {"prompt": "c", "max_tokens": 4000}],
                                 args=("--max-len", "8192"))
    assert [c["finish_reason"] for c in out] == ["length", "stop", "length"]
    # the intro ends with the block's last byte, so the fourth copy (of a rotation) is complete one byte sooner
    want = INTRO + BLOCK * 4
    assert out[0]["text"].startswith(want[:-8]) and len(want) - 1 <= len(out[0]["text"]) < len(want) + 16
    assert out[1]["text"] == INTRO + BLOCK * 3 and out[2]["text"] == out[0]["text"]  # the rule's state is per reply
    assert f"{METRIC} 2.0" in metrics.splitlines()
    lines = [ln for ln in err.splitlines() if ln.startswith("carthage-server: reply repeat:")]
    assert len(lines) == 2 and f"{len(BLOCK.encode())} bytes repeated 4 times" in lines[0], err
    assert BLOCK.splitlines()[0].strip() not in err  # the line carries no reply text


def test_bytes_a_stop_string_holds_back_are_served_when_the_rule_fires(tmp_path):
    """One-byte tokens, each a prefix of the stop string, so the matcher holds the last byte when the rule fires: the
    reply is the 256 bytes of a reply cut by max_tokens there, not 255 (Codex round 1 #3)."""
    zeros = [15] * 400  # "0", one token each
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    on, m, _ = rt.serve(tmp_path / "on", [zeros], [{"prompt": "a", "max_tokens": 4000, "stop": ["01"]}],
                        args=("--max-len", "8192"))
    off, _, _ = rt.serve(tmp_path / "off", [zeros], [{"prompt": "a", "max_tokens": 256, "stop": ["01"]}],
                         args=("--max-len", "8192", "--reply-repeat", "off"))
    assert on[0]["text"] == off[0]["text"] == "0" * 256 and on[0]["finish_reason"] == off[0]["finish_reason"] == "length"
    assert f"{METRIC} 1.0" in m.splitlines()


def test_the_mutant_that_ignores_the_rule_serves_the_whole_reply(tmp_path):
    reply = ids(rt.MODEL, INTRO + BLOCK * 9)
    out, metrics, _ = rt.serve(tmp_path, [reply], [{"prompt": "a", "max_tokens": 4000}], fault="reply_repeat_ignored",
                               args=("--max-len", "8192"))
    assert out[0]["finish_reason"] == "stop" and out[0]["text"] == INTRO + BLOCK * 9 and f"{METRIC} 0.0" in metrics


@pytest.mark.parametrize("args,names", [
    (("--reply-repeat", "end"), "off or stop"), (("--reply-repeat", ""), "off or stop"),
    (("--reply-repeat-copies", "1"), "--reply-repeat-copies"), (("--reply-repeat-period", "0"), "--reply-repeat-period"),
    (("--reply-repeat-period", "65537"), "--reply-repeat-period"),
    (("--reply-repeat-copies", "8", "--reply-repeat-bytes", "7"), "--reply-repeat-bytes"),
    (("--reply-repeat", "off", "--reply-repeat-bytes", "300"), "not for --reply-repeat off"),
    (("--reply-repeat", "off", "--reply-repeat-copies", "5"), "not for --reply-repeat off"),
    (("--reply-repeat", "off", "--reply-repeat-period", "5"), "not for --reply-repeat off")])
def test_flag_values_are_refused_by_name(args, names):
    r = _run_server(*args, "--model-dir", str(QWEN25), "--fake-engine", "x", "--insecure-local")
    assert r.returncode == 2 and names in r.stderr, (args, r.stderr)


def test_help_names_the_flags():
    out = _run_server("--help").stdout
    assert all(f in out for f in ("--reply-repeat ", "--reply-repeat-copies", "--reply-repeat-bytes", "--reply-repeat-period"))
