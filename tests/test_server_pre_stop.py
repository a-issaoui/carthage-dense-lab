"""N5 G723, --pre-stop-review on: an answer the model ends itself with no tool call, after a successful edit, is
continued once per conversation with one fixed sentence written as the model's own text; decoding goes on from it.
Plan: research/n5/plans/2026-11-20_g723_pre_stop_review.md. Fake engine: one reply per engine run, in turn."""

import json
import re
from typing import Any

import pytest
from test_server_messages import HELP_LINE, LOOP_CALL, LOOP_CMD, QWEN3, QWEN25, _Breaker, _plain, _run_server, edit_body, ids, loop_body

C = ("Before finishing, I check the change against the request itself, not only against my own tests: I reread the "
     "request, run the changed code on the inputs its wording is about (boundaries, empty input, ties, exact output "
     "format) and compare the raw output with that wording. If they differ I fix the code; if the request contradicts "
     "an existing test or comment I say so.")
SENT = "\n\n" + C + "\n"  # as the server feeds it
DONE, AGAIN = "The fix is in place.", "Checked: the outputs agree."
ON = ("--pre-stop-review", "on")
CALL_BLOCK = {"type": "tool_use", "name": "Bash", "input": LOOP_CMD}


def _counts(s: _Breaker) -> tuple[float, ...]:
    return tuple(s.metric(f'carthage_pre_stop_reviews_total{{then="{t}"}}') for t in ("any", "call", "stop"))


def _ask(s: _Breaker, b: dict[str, Any], streamed: bool) -> tuple[list[dict[str, Any]], str, int]:
    if streamed:
        content, stop, usage = s.stream(b)
        return content, stop, usage["output_tokens"]
    j = s.ask(b)
    return j["content"], j["stop_reason"], j["usage"]["output_tokens"]


def _said(b: dict[str, Any], text: str) -> dict[str, Any]:
    """The history after the client got `text` as the answer and its user wrote again."""
    c = json.loads(json.dumps(b))
    c["messages"] += [{"role": "assistant", "content": [{"type": "text", "text": text}]},
                      {"role": "user", "content": [{"type": "text", "text": "And the README?"}]}]
    return c


@pytest.mark.parametrize("streamed", [False, True])
def test_g723_a_stop_without_a_call_after_an_edit_is_continued_once(tmp_path, streamed):
    done, call = ids(QWEN25, DONE), ids(QWEN25, LOOP_CALL)
    with _Breaker(tmp_path, [done, call, done], *ON) as s:
        content, stop, out = _ask(s, edit_body(0), streamed)
        assert stop == "tool_use" and [b["type"] for b in content] == ["text", "tool_use"], content
        assert content[0]["text"].strip() == DONE + "\n\n" + C, content[0]
        assert _plain(content)[1] == CALL_BLOCK, content
        assert out == len(done) + len(ids(QWEN25, SENT)) + len(call), out
        assert _counts(s) == (1.0, 1.0, 0.0)
        # the client's next request carries the sentence: the next stop is served as it is (third reply, one run)
        content, stop, out = _ask(s, _said(edit_body(0), content[0]["text"]), streamed)
        assert (stop, [b["text"] for b in content], out) == ("end_turn", [DONE], len(done)), content
        assert _counts(s) == (1.0, 1.0, 0.0)
    assert "pre-stop review" in s.log.read_text() and "then a tool call" in s.log.read_text()


@pytest.mark.parametrize("streamed", [False, True])
def test_g723_a_second_stop_ends_the_answer(tmp_path, streamed):
    done, again = ids(QWEN25, DONE), ids(QWEN25, AGAIN)
    with _Breaker(tmp_path, [done, again], *ON) as s:
        content, stop, out = _ask(s, edit_body(0), streamed)
        assert stop == "end_turn" and len(content) == 1 and content[0]["text"] == DONE + SENT + AGAIN, content
        assert out == len(done) + len(ids(QWEN25, SENT)) + len(again)
        assert _counts(s) == (1.0, 0.0, 1.0)


@pytest.mark.parametrize("case", ["off", "no_edit", "failed_edit", "call", "in_history", "max_tokens", "no_room",
                                  "stop_sequence"])
def test_g723_every_other_answer_is_served_as_it_is(tmp_path, case):
    """One engine run each: the second request gets the second reply, which a continuation would have consumed."""
    done, mark = ids(QWEN25, DONE), ids(QWEN25, "second")
    b = edit_body(0)
    first, flags, want = done, ON, ("end_turn", DONE)
    if case == "off":
        flags = ()
    elif case == "no_edit":
        b = loop_body(1)
    elif case == "failed_edit":
        b = edit_body(0, is_error=True)
    elif case == "call":
        first, want = ids(QWEN25, LOOP_CALL), ("tool_use", None)
    elif case == "in_history":
        b = _said(b, "Earlier. " + C)
    elif case == "max_tokens":  # the limit, not the model, ends it
        b["max_tokens"], want = len(done) - 1, ("max_tokens", None)
    elif case == "no_room":  # the model ends it, but the sentence and one more token do not fit
        b["max_tokens"] = len(done) + len(ids(QWEN25, SENT))
    elif case == "stop_sequence":
        first, want = ids(QWEN25, DONE + " HALT now"), ("stop_sequence", DONE + " ")
        b["stop_sequences"] = ["HALT"]
    with _Breaker(tmp_path, [first, mark], *flags) as s:
        j = s.ask(b)
        assert j["stop_reason"] == want[0], j
        if want[1] is not None:
            assert [x["text"] for x in j["content"]] == [want[1]], j
        assert C not in json.dumps(j)
        assert s.ask(loop_body(0))["content"][0]["text"] == "second"
        assert _counts(s) == (0.0, 0.0, 0.0)


def test_g723_flag_values_refused_by_name():
    for bad in ("yes", "ON", ""):
        r = _run_server("--pre-stop-review", bad, "--model-dir", str(QWEN25), "--fake-engine", "x", "--insecure-local")
        assert r.returncode == 2 and "--pre-stop-review" in r.stderr and "must be off, on, call or contract" in r.stderr, (bad, r.stderr)
    assert re.search(HELP_LINE.format(re.escape("--pre-stop-review")), _run_server("--help").stdout, re.MULTILINE)


def test_g723_the_usage_is_the_first_runs_reuse_and_the_budget_is_exact(tmp_path):
    """Codex code review 1: cache_read is the request's own reuse, not the continuation run's (which reuses the whole
    prompt); at max_tokens = answer + sentence + 1 the continuation gets exactly one token and ends at the limit."""
    done, again, sent = ids(QWEN25, DONE), ids(QWEN25, AGAIN), ids(QWEN25, SENT)
    assert len(again) > 1
    b = dict(edit_body(1), max_tokens=len(done) + len(sent) + 1)
    with _Breaker(tmp_path, [done, done], "--reuse", "64") as s:
        s.ask(edit_body(0))
        want = s.ask(b)["usage"]["cache_read_input_tokens"]
    assert want > 0
    with _Breaker(tmp_path, [done, again, done, again], "--reuse", "64", *ON) as s:
        j = s.ask(edit_body(0))
        assert j["usage"]["cache_read_input_tokens"] == 0 and j["stop_reason"] == "end_turn", j
        j = s.ask(b)
        assert j["usage"]["cache_read_input_tokens"] == want, (j["usage"], want)
        assert (j["stop_reason"], j["usage"]["output_tokens"]) == ("max_tokens", b["max_tokens"]), j
        assert j["content"][0]["text"].startswith(DONE + "\n\n" + C) and AGAIN not in j["content"][0]["text"], j
        assert _counts(s) == (2.0, 0.0, 1.0)


def test_g723_a_stop_sequence_found_in_the_sentence_disarms_it(tmp_path):
    """Codex code review 3: the cut sentence would miss its marker in the next history and be fed again."""
    with _Breaker(tmp_path, [ids(QWEN25, DONE), ids(QWEN25, "second")], *ON) as s:
        j = s.ask(dict(edit_body(0), stop_sequences=["reread"]))
        assert (j["stop_reason"], j["content"][0]["text"]) == ("end_turn", DONE), j
        assert s.ask(loop_body(0))["content"][0]["text"] == "second" and _counts(s) == (0.0, 0.0, 0.0)


def test_g723_a_stop_sequence_across_the_answer_and_the_sentence_ends_it_there(tmp_path):
    """Codex code review 1: only the tokens fed are counted and no second run happens."""
    done, sent = ids(QWEN25, DONE), ids(QWEN25, SENT)
    with _Breaker(tmp_path, [done, ids(QWEN25, "second")], *ON) as s:
        j = s.ask(dict(edit_body(0), stop_sequences=["place.\n\nBefore"]))
        assert j["stop_reason"] == "stop_sequence" and j["content"][0]["text"] == DONE[:-len("place.")], j
        assert len(done) < j["usage"]["output_tokens"] < len(done) + len(sent), j
        assert s.ask(loop_body(0))["content"][0]["text"] == "second"
        assert _counts(s) == (1.0, 0.0, 0.0)


def test_g723_an_answer_that_already_holds_the_sentence_is_not_continued(tmp_path):
    """Codex code review 2: the model wrote the sentence itself (it has seen it in an earlier conversation's text)."""
    with _Breaker(tmp_path, [ids(QWEN25, DONE + " " + C), ids(QWEN25, "second")], *ON) as s:
        assert s.ask(edit_body(0))["content"][0]["text"] == DONE + " " + C
        assert s.ask(loop_body(0))["content"][0]["text"] == "second" and _counts(s) == (0.0, 0.0, 0.0)


def test_g723_a_reply_that_may_start_in_a_thinking_block_is_not_continued(tmp_path):
    """Codex code review 2: on a thinking template the reply is continued only when the prompt closed the block
    (--thinking off); when the model may still think, the sentence would land in its reasoning."""
    done, again = ids(QWEN3, DONE), ids(QWEN3, AGAIN)
    with _Breaker(tmp_path, [done, again], *ON, model=QWEN3) as s:
        assert s.ask(edit_body(0))["content"][-1]["text"] == DONE and _counts(s) == (0.0, 0.0, 0.0)
    with _Breaker(tmp_path, [done, again], *ON, "--thinking", "off", model=QWEN3) as s:
        text = s.ask(edit_body(0))["content"][-1]["text"]
        assert text.startswith(DONE + "\n\n" + C) and text.endswith(AGAIN) and _counts(s) == (1.0, 0.0, 1.0), text


# ---------------------------------------------------------------- --pre-stop-review call (N5 G734)
C2 = ("Before finishing, I run the changed code on the inputs the wording of the request is about (boundaries, empty input, "
      "ties, exact output format) and compare the raw output with that wording:")
OPEN = "<tool_call>\n{"  # the Qwen2.5 template's own call opening (call_open, a newline, call_line)
SENT2 = "\n\n" + C2 + "\n\n" + OPEN  # as the server feeds it
REST = LOOP_CALL[len(OPEN):]  # what the model writes to finish the call
CALLMODE = ("--pre-stop-review", "call")
# N5 G736, --pre-stop-review contract: the same machinery, the sentence that takes the inputs from what is written
C3 = ("Before finishing, I check the change against what is written, sentence by sentence (the request, and the "
      "documented behaviour of the code I changed and of the code that calls it): for each stated rule, each stated "
      "error and each stated limit on both of its sides, I run one safe input and print the expected value next to the "
      "actual one:")
SAID = {"call": C2, "contract": C3}
OPENS = pytest.mark.parametrize("mode", ["call", "contract"])
assert LOOP_CALL.startswith(OPEN)


@OPENS
@pytest.mark.parametrize("streamed", [False, True])
def test_g734_the_continuation_opens_the_call_and_the_model_fills_it(tmp_path, streamed, mode):
    C2, SENT2, CALLMODE = SAID[mode], "\n\n" + SAID[mode] + "\n\n" + OPEN, ("--pre-stop-review", mode)  # noqa: N806
    done, rest = ids(QWEN25, DONE), ids(QWEN25, REST)
    with _Breaker(tmp_path, [done, rest, done], *CALLMODE) as s:
        content, stop, out = _ask(s, edit_body(0), streamed)
        assert stop == "tool_use" and [b["type"] for b in content] == ["text", "tool_use"], content
        assert content[0]["text"].strip() == DONE + "\n\n" + C2, content[0]
        assert _plain(content)[1] == CALL_BLOCK, content
        assert out == len(done) + len(ids(QWEN25, SENT2)) + len(rest), out
        assert _counts(s) == (1.0, 1.0, 0.0)
        # the client's next request carries the sentence and the call's result: the next stop is served as it is
        b = edit_body(0)
        b["messages"] += [{"role": "assistant", "content": content},
                          {"role": "user", "content": [{"type": "tool_result", "tool_use_id": content[1]["id"], "content": "[]"}]}]
        content, stop, out = _ask(s, b, streamed)
        assert (stop, [x["text"] for x in content], out) == ("end_turn", [DONE], len(done)), content
        assert _counts(s) == (1.0, 1.0, 0.0)
    assert "then a tool call" in s.log.read_text()


@OPENS
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("tail", ["nothing to add", "not json}\n</tool_call>"])
def test_g734_a_call_the_model_does_not_finish_is_served_as_text_never_run(tmp_path, streamed, tail, mode):
    C2, SENT2, CALLMODE = SAID[mode], "\n\n" + SAID[mode] + "\n\n" + OPEN, ("--pre-stop-review", mode)  # noqa: N806
    """The second tail (Codex code review 2): closed, but no call: text, and counted as ended without one."""
    done, junk = ids(QWEN25, DONE), ids(QWEN25, tail)
    with _Breaker(tmp_path, [done, junk], *CALLMODE) as s:
        content, stop, out = _ask(s, edit_body(0), streamed)
        assert stop == "end_turn" and all(b["type"] == "text" for b in content), content
        assert C2 in "".join(b["text"] for b in content)
        assert out == len(done) + len(ids(QWEN25, SENT2)) + len(junk)
        assert _counts(s) == (1.0, 0.0, 1.0)
    assert "ended again without one" in s.log.read_text()


def test_g734_on_mode_treats_the_other_sentence_as_done_too(tmp_path):
    """Codex code review 1, declined and pinned: either sentence in the answer or the history means done under either
    mode (a conversation is continued once, whichever server mode it met first)."""
    with _Breaker(tmp_path, [ids(QWEN25, DONE + " " + C2), ids(QWEN25, "second")], *ON) as s:
        assert s.ask(edit_body(0))["content"][0]["text"] == DONE + " " + C2
        assert s.ask(_said(edit_body(0), "Earlier. " + C2))["content"][0]["text"] == "second"
        assert _counts(s) == (0.0, 0.0, 0.0)


@OPENS
@pytest.mark.parametrize("case", ["in_history", "other_mode_in_history", "stop_in_opening", "stop_across_opening", "no_room", "answer_has_it",
                                  "tool_choice_none", "no_tools"])
def test_g734_every_other_answer_is_served_as_it_is(tmp_path, case, mode):
    C2, SENT2, CALLMODE = SAID[mode], "\n\n" + SAID[mode] + "\n\n" + OPEN, ("--pre-stop-review", mode)  # noqa: N806
    done, mark = ids(QWEN25, DONE), ids(QWEN25, "second")
    b, first, text = edit_body(0), done, DONE
    if case == "in_history":
        b = _said(b, "Earlier. " + C2)
    elif case == "other_mode_in_history":  # a conversation already continued by `on` is not continued again by `call`
        b = _said(b, "Earlier. " + C)
    elif case == "stop_in_opening":
        b["stop_sequences"] = ["<tool_call>"]
    elif case == "stop_across_opening":  # Codex code review 2: it would cut the call the server opened
        b["stop_sequences"] = ['{"name"']
    elif case == "no_room":
        b["max_tokens"] = len(done) + len(ids(QWEN25, SENT2))
    elif case == "answer_has_it":
        first, text = ids(QWEN25, DONE + " " + C2), DONE + " " + C2
    elif case == "tool_choice_none":  # Codex plan review 2: no call is opened where the request allows none
        b["tool_choice"] = {"type": "none"}
    elif case == "no_tools":
        del b["tools"]
    with _Breaker(tmp_path, [first, mark], *CALLMODE) as s:
        j = s.ask(b)
        assert (j["stop_reason"], [x["text"] for x in j["content"]]) == ("end_turn", [text]), j
        assert s.ask(loop_body(0))["content"][0]["text"] == "second"
        assert _counts(s) == (0.0, 0.0, 0.0)


@OPENS
def test_g734_the_budget_is_exact_and_a_call_cut_at_the_limit_is_not_run(tmp_path, mode):
    SENT2, CALLMODE = "\n\n" + SAID[mode] + "\n\n" + OPEN, ("--pre-stop-review", mode)  # noqa: N806
    done, rest, sent = ids(QWEN25, DONE), ids(QWEN25, REST), ids(QWEN25, SENT2)
    b = dict(edit_body(0), max_tokens=len(done) + len(sent) + 3)
    with _Breaker(tmp_path, [done, rest], *CALLMODE) as s:
        j = s.ask(b)
        assert (j["stop_reason"], j["usage"]["output_tokens"]) == ("max_tokens", b["max_tokens"]), j
        assert all(x["type"] != "tool_use" for x in j["content"]), j
        assert _counts(s) == (1.0, 0.0, 0.0)



@pytest.mark.parametrize("mode", ["on", "call", "contract"])
@pytest.mark.parametrize("held", [C, C2, C3])
@pytest.mark.parametrize("where", ["history", "answer"])
def test_g736_any_of_the_sentences_means_done_under_every_mode(tmp_path, mode, held, where):
    """Codex plan review of G736, 1, declined as for G734 and pinned: the server keeps no state per conversation, so
    the sentence in what the client sends is the only record that the continuation happened."""
    text = DONE + " " + held if where == "answer" else DONE
    b = edit_body(0) if where == "answer" else _said(edit_body(0), "Earlier. " + held)
    with _Breaker(tmp_path, [ids(QWEN25, text), ids(QWEN25, "second")], "--pre-stop-review", mode) as s:
        j = s.ask(b)
        assert (j["stop_reason"], [x["text"] for x in j["content"]]) == ("end_turn", [text]), j
        assert _counts(s) == (0.0, 0.0, 0.0)
