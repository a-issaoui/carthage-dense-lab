"""N5 G677 / G684: the T0 replay (tools/t0_replay.py) over recorded Claude Code requests: rejection classes (R1) and
the no-progress cycle rule (R2). CPU only."""
import json
import sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t0_replay as t0  # noqa: E402


def _conv(*turns: tuple) -> list:
    """Messages of one conversation: each turn is (tool, input, result text, is_error)."""
    msgs: list = [{"role": "user", "content": "go"}]
    for i, (tool, inp, text, err) in enumerate(turns):
        msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": tool, "input": inp}]})
        msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": text,
                                                  "is_error": err}]})
    return msgs


def _bash(cmd: str, text: str = "ok", err: bool = False) -> tuple:
    return ("Bash", {"command": cmd}, text, err)


EDIT = ("Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"}, "The file a.py has been updated.", False)


def test_rejection_classes_are_the_clients_wordings_and_an_exit_code_is_not_one():
    assert t0.rejection_class("This command requires approval", True) == "approval"
    assert t0.rejection_class("Newline followed by # inside a quoted argument can hide arguments from path validation",
                              True) == "newline_in_quotes"
    assert t0.rejection_class("Contains brace with quote character (expansion obfuscation)", True) == "brace_quote"
    assert t0.rejection_class("Exit code 1\nboom", True) is None
    assert t0.rejection_class("<tool_use_error>String to replace not found in file.", True) is None
    assert t0.rejection_class("This command requires approval", False) is None  # a file's text, not a failure
    assert t0.rejection_class("something new the client said", True) is None  # counted apart, below
    assert t0.rejection_class("cat in 'x' was blocked. For security, Claude Code may only concatenate files from the "
                              "allowed working directories", True) == "blocked_path"
    assert t0.rejection_class("Remote request was blocked by a rate limiter", True) is None


def test_a_failure_in_an_unknown_wording_is_no_rejection_and_is_counted_apart():
    slow = _bash("pytest", "Command timed out after 120000ms", True)
    ts = t0.turns(_conv(slow, slow, slow, _bash("false", "Exit code 1", True)))
    assert (t0.r1(ts)["rejections"], t0.r1(ts)["unknown_errors"]) == (0, 3)
    assert [f["turn"] for f in t0.r2(ts, repeats=3, max_period=5)] == [2]  # repeated timeouts are a loop


def test_a_resent_rejected_call_is_counted_once_per_resend():
    rej = _bash("python3 -c 'a\n# b'", "This command requires approval", True)
    turns = t0.turns(_conv(rej, rej, _bash("ls"), rej))
    r1 = t0.r1(turns)
    assert (r1["rejections"], r1["resent"]) == (3, 2)


def test_a_cycle_fires_at_the_third_identical_call_and_not_before():
    turns = t0.turns(_conv(_bash("pytest"), _bash("pytest"), _bash("pytest")))
    assert t0.r2(turns, repeats=3, max_period=5) == [{"turn": 2, "period": 1, "edited": False}]
    assert t0.r2(turns[:2], repeats=3, max_period=5) == []


def test_period_two_alternation_fires():
    a, b = _bash("pytest"), _bash("cat a.py")
    turns = t0.turns(_conv(a, b, a, b, a, b))
    assert t0.r2(turns, repeats=3, max_period=5) == [{"turn": 5, "period": 2, "edited": False}]
    assert t0.r2(turns, repeats=3, max_period=1) == []


def test_an_edit_inside_the_window_is_progress_and_an_edit_before_it_is_recorded():
    a = _bash("pytest")
    assert t0.r2(t0.turns(_conv(a, a, EDIT, a, a)), repeats=3, max_period=5) == []
    assert t0.r2(t0.turns(_conv(EDIT, a, a, a)), repeats=3, max_period=5) == [{"turn": 3, "period": 1, "edited": True}]


def test_repeated_successful_edits_are_progress_not_a_loop():
    assert t0.r2(t0.turns(_conv(EDIT, EDIT, EDIT)), repeats=3, max_period=5) == []


def test_a_failed_edit_is_not_progress():
    bad = ("Edit", EDIT[1], "<tool_use_error>String to replace not found in file.", True)
    a = _bash("pytest")
    assert t0.r2(t0.turns(_conv(bad, a, a, a)), repeats=3, max_period=5)[0]["edited"] is False


def test_a_rejected_call_never_counts_as_a_repeat():
    rej = _bash("python3 -c 'x'", "This command requires approval", True)
    assert t0.r2(t0.turns(_conv(rej, rej, rej, rej)), repeats=3, max_period=5) == []


def test_one_loop_is_one_fire_however_long_it_runs():
    a = _bash("pytest")
    assert len(t0.r2(t0.turns(_conv(a, a, a, a, a, a)), repeats=3, max_period=5)) == 1
    again = t0.r2(t0.turns(_conv(a, a, a, _bash("ls"), a, a, a)), repeats=3, max_period=5)
    assert [f["turn"] for f in again] == [2, 6]  # a later loop fires again


def test_a_window_of_one_call_is_refused():
    ts = t0.turns(_conv(_bash("ls")))
    for repeats, period in ((1, 5), (0, 5), (3, 0)):
        with pytest.raises(ValueError):
            t0.r2(ts, repeats=repeats, max_period=period)


def test_load_keeps_each_tasks_longest_request(tmp_path):
    raw = tmp_path / "raw_turns.jsonl"
    short, full = _conv(_bash("ls")), _conv(_bash("ls"), _bash("pwd"))
    rows = [{"task": "a", "request": {"messages": short}}, {"task": "a", "request": {"messages": full}},
            {"task": "b", "request": {"messages": short}}]
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    convs = t0.load(raw)
    assert [len(t0.turns(convs[k])) for k in ("a", "b")] == [2, 1]
    other = _conv(_bash("ls"), _bash("date"))  # same length, sent later: the later one is the conversation
    raw.write_text("".join(json.dumps({"task": "a", "request": {"messages": m}}) + "\n" for m in (full, other)))
    assert "date" in t0.turns(t0.load(raw)["a"])[1]["key"]
