"""N5 G765 (research/n5/results/n37/t0_ledger/prediction.md), tests written first: the cycle note of POST /v1/messages.
When the last k answers of the conversation make the same calls as the k before them (k from 2 to 8, calls compared by
tool and input, results not compared) and no edit call succeeded among the last k, the last result of the answer that
completes the repeat gets one sentence more, once per epoch (an epoch ends at a successful edit call). The server
sees the conversation, never the files: the sentence says what was seen, nothing about the workspace. Never an end.

Two layers, both CPU, as tests/test_server_stagnation.py: the seam (op render with "stagnation_cycle") and
build/carthage-server --fake-engine (the flag, the counter, the prompt the engine receives)."""
import json
import re
from typing import Any

import pytest
from test_server_messages import HELP_LINE, QWEN25, _Breaker, _run_server, ids, prompt_of
from test_server_stagnation import GEN, Step, bash, convo, edit, note, read, renders

A, B, C = bash("python3 test_a.py", "a failed\n"), bash("python3 test_b.py", "b failed\n"), bash("python3 test_c.py", "c failed\n")
METRIC = "carthage_stagnation_cycle_notes_total"


def cycle_note(k: int, first: Step) -> str:
    """The sentence of a repeat of period k whose block starts with the call `first`."""
    call = first[0] + " " + json.dumps(first[1], separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return (f"[The last {k} answers made the same calls as the {k} before them, starting with {call}, and no edit call "
            "succeeded among them. The same calls give the same results. Do something different: change the code, run "
            "a different check, or say what blocks you.]")


def cycles(steps: list[Step], **opts: Any) -> list[list[int]]:
    """[[step, k]] of the cycle notes of a convo() (one call per answer; step s's result is message 2 + 2 * s)."""
    got = renders([convo(steps)], stagnation_cycle="on", **opts)[0]["cycles"]
    assert all(block == 0 and msg % 2 == 0 for msg, block, _ in got), got
    return [[msg // 2 - 1, k] for msg, _, k in got]


ORACLE: dict[str, tuple[list[Step], list[list[int]]]] = {
    "three answers of a period of two are no repeat yet": ([A, B, A], []),
    "A B A B: the fourth answer completes it": ([A, B, A, B], [[3, 2]]),
    "once per epoch: the cycle going on gets no second note": ([A, B, A, B, A, B, A, B], [[3, 2]]),
    "a new command inside the epoch does not rearm it (undo, call_b)": ([A, B, A, B, A, C, A, C, A], [[3, 2]]),
    "a period of three": ([A, B, C, A, B, C], [[5, 3]]),
    "the same answer four times is a period of two as well": ([A, A, A, A], [[3, 2]]),
    "a read in the block is part of the block": ([A, read("r.py"), A, read("r.py")], [[3, 2]]),
    "a successful edit among the last k: no note": ([A, edit("x"), A, edit("x")], []),
    "a successful edit in the first block only is outside the last k (the replay's rule)":
        ([edit("x"), A, edit("x", "String to replace not found", True), A], [[3, 2]]),
    "a failed edit is no edit": ([A, edit("x", "no", True), A, edit("x", "no", True)], [[3, 2]]),
    "a successful edit opens a new epoch": ([A, B, A, B, edit("y"), A, B, A, B], [[3, 2], [8, 2]]),
    "different results do not matter: the calls repeat": ([A, B, bash("python3 test_a.py", "other\n"), B], [[3, 2]]),
    "no repeat": ([A, B, C, A, C, B, A], []),
}


def test_g765_the_oracle_sequences_have_zero_mismatches():
    wrong = {name: got for name, (steps, want) in ORACLE.items() if (got := cycles(steps)) != want}
    assert not wrong, wrong


def test_g765_the_period_six_of_undo_needs_twelve_answers():
    """The undo runs that opened G761: a period of six fires at the twelfth answer of the cycle, not before."""
    six = [bash(f"python3 t{i}.py", f"{i}\n") for i in range(6)]
    assert cycles(six + six[:5]) == [] and cycles(six + six) == [[11, 6]]
    nine = [bash(f"python3 t{i}.py", f"{i}\n") for i in range(9)]
    assert cycles(nine + nine) == []  # k stops at 8


def test_g765_the_golden_text_after_the_call_level_note():
    """The sentence is the last text of the result; a result that also repeats an earlier call keeps that note first."""
    got = renders([convo([A, B, A, B])], stagnation_cycle="on")[0]
    assert got["cycles"] == [[8, 0, 2]] and got["stagnant"] == [[8, 0, 2]]
    assert got["context"]["messages"][-1] == {"role": "tool", "content": "b failed\n\n" + note(2) + " " + cycle_note(2, A)}
    assert got["text"].endswith(cycle_note(2, A) + "\n</tool_response><|im_end|>\n" + GEN)
    alone = renders([convo([A, B, bash("python3 test_a.py", "x\n"), bash("python3 test_b.py", "y\n")])], stagnation_cycle="on")[0]
    assert alone["stagnant"] == [] and alone["context"]["messages"][-1] == {"role": "tool", "content": "y\n\n" + cycle_note(2, A)}
    assert "file" not in cycle_note(2, A).split("starting with")[0] + cycle_note(2, A).split("and no edit")[1]


def test_g765_a_long_call_is_quoted_capped_on_a_character_boundary():
    long = bash("python3 -c 'print(1)' # " + "é" * 300, "x\n")
    got = renders([convo([long, B, long, B])], stagnation_cycle="on")[0]
    text = got["context"]["messages"][-1]["content"]
    quoted = text.split("starting with ", 1)[1].split(", and no edit call", 1)[0]
    assert quoted.startswith('Bash {"command":"python3 -c') and quoted.endswith("...") and len(quoted.encode()) <= 124
    text.encode("utf-8")  # no split character


def test_g765_off_and_absent_render_as_before():
    """Off is the server without the rule on every sequence: byte_identical."""
    bodies = [convo(s) for s, _ in ORACLE.values()]
    base, off = renders(bodies), renders(bodies, stagnation_cycle="off")
    for (name, _), p, f in zip(ORACLE.items(), base, off, strict=True):
        assert "cycles" not in p and f == dict(p, cycles=[]), name


def test_g765_the_prompt_of_request_k_is_a_byte_prefix_of_request_k_plus_1():
    steps = [A, B, A, B, A, C, A, C, edit("z"), A, B, A, B, A]
    got = renders([convo(steps[:k]) for k in range(1, len(steps) + 1)], stagnation_cycle="on")
    assert [[m // 2 - 1, k] for m, _, k in got[-1]["cycles"]] == [[3, 2], [12, 2]]
    for k in range(len(got) - 1):
        assert got[k + 1]["text"].startswith(got[k]["text"][:-len(GEN)]), k
        assert got[k + 1]["cycles"][:len(got[k]["cycles"])] == got[k]["cycles"], k


def test_g765_answers_with_several_calls_and_a_text_only_answer():
    """An answer is all its calls in order; the note goes to the last result that carries text; an answer with no
    call breaks the window."""
    def use(i: int, cmd: str) -> dict[str, Any]:
        return {"type": "tool_use", "id": f"toolu_{i:024x}", "name": "Bash", "input": {"command": cmd}}

    def res(i: int, out: str) -> dict[str, Any]:
        return {"type": "tool_result", "tool_use_id": f"toolu_{i:024x}", "content": out}

    ms: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": "Fix it."}]}]
    for r in range(4):
        ms.append({"role": "assistant", "content": [use(2 * r, "ls"), use(2 * r + 1, f"python3 t{r % 2}.py")]})
        ms.append({"role": "user", "content": [res(2 * r, "a\n"), res(2 * r + 1, f"{r}\n")]})
    body = dict(convo([A]), messages=ms)
    assert renders([body], stagnation_cycle="on")[0]["cycles"] == [[8, 1, 2]]
    talk = json.loads(json.dumps(ms))
    talk[5:5] = [{"role": "assistant", "content": [{"type": "text", "text": "Thinking."}]},
                 {"role": "user", "content": [{"type": "text", "text": "Go on."}]}]
    assert renders([dict(body, messages=talk)], stagnation_cycle="on")[0]["cycles"] == []


def test_g765_shapes_the_pairing_meets():
    """A system message between an answer and its results changes nothing; a successful edit ends the epoch (a
    history ending with an unanswered call is refused by the mapping before any note); a result the mapping refuses and a body with no
    messages give no note and no fault (review 2026-11-22)."""
    from test_server_messages import seam, template
    b = convo([A, B, A, B])
    b["messages"][8:8] = [{"role": "system", "content": ""}]
    assert renders([b], stagnation_cycle="on")[0]["cycles"] == [[9, 0, 2]]
    tail = convo([A, B, A, B, edit("y"), A, B, A, B])
    assert renders([tail], stagnation_cycle="on")[0]["cycles"] == [[8, 0, 2], [18, 0, 2]]
    odd = convo([A, B, A, B])
    odd["messages"][8]["content"][0]["is_error"] = "no"
    case = {"op": "render", "template": template(QWEN25), "stagnation_note": "on", "stagnation_cycle": "on"}
    got = seam([dict(case, body=odd), dict(case, body={"max_tokens": 4})])
    assert all("error" in g and "cycles" not in g for g in got), got


@pytest.mark.parametrize("pad", [0, 1])
def test_g765_the_cut_never_splits_a_character(pad):
    long = bash("x" * pad + "é" * 300, "x\n")
    text = renders([convo([long, B, long, B])], stagnation_cycle="on")[0]["context"]["messages"][-1]["content"]
    quoted = text.split("starting with ", 1)[1].split(", and no edit call", 1)[0]
    assert quoted.endswith("é...") and "\ufffd" not in quoted and 119 <= len(quoted.encode()) - 3 <= 120, quoted


def test_g765_a_malformed_seam_option_is_the_error_of_its_case():
    from test_server_messages import seam, template
    case = {"op": "render", "template": template(QWEN25), "body": convo([A]), "stagnation_note": "on"}
    got = seam([dict(case, stagnation_cycle="yes"), dict(case, stagnation_cycle="on")])
    assert "stagnation_cycle" in got[0]["error"]["message"] and got[1]["cycles"] == []


def test_g765_the_engine_receives_the_note_and_the_counter_counts_it_once(tmp_path):
    done = ids(QWEN25, "Done.")
    with _Breaker(tmp_path, [done], "--repeat-turn", "off", "--stagnation-note", "on", "--stagnation-cycle", "on") as s:
        assert s.metric(METRIC) == 0
        for steps, want in (([A, B, A], 0), ([A, B, A, B], 1), ([A, B, A, B, A], 1)):
            b = convo(steps)
            noted = json.loads(json.dumps(b))
            if len(steps) >= 4:
                noted["messages"][8]["content"][0]["content"] = [
                    {"type": "text", "text": "b failed\n"}, {"type": "text", "text": note(2) + " " + cycle_note(2, A)}]
            if len(steps) == 5:
                noted["messages"][10]["content"][0]["content"] = [
                    {"type": "text", "text": "a failed\n"}, {"type": "text", "text": note(2)}]
            assert prompt_of(s.ask(b)["usage"]) == s.tokens(noted), steps
            assert s.metric(METRIC) == want, steps
    assert s.log.read_text().count("stagnation cycle note") == 1


def test_g765_off_is_the_default(tmp_path):
    done, seen = ids(QWEN25, "Done."), []
    for flags in ((), ("--stagnation-cycle", "off")):
        d = tmp_path / ("default" if not flags else "off")
        d.mkdir()
        with _Breaker(d, [done], "--repeat-turn", "off", "--stagnation-note", "on", *flags) as s:
            seen.append((prompt_of(s.ask(convo([A, B, A, B]))["usage"]), s.metric(METRIC)))
            assert "stagnation cycle note" not in s.log.read_text()
    assert seen[0] == seen[1] and seen[0][1] == 0, seen


@pytest.mark.parametrize("bad", ["yes", "ON", ""])
def test_g765_flag_values_refused_by_name(bad):
    r = _run_server("--stagnation-cycle", bad, "--model-dir", str(QWEN25), "--fake-engine", "x", "--insecure-local")
    assert r.returncode == 2 and "--stagnation-cycle" in r.stderr and "must be off or on" in r.stderr, r.stderr


def test_g765_the_flag_needs_the_note_and_is_in_the_help():
    r = _run_server("--stagnation-cycle", "on", "--stagnation-note", "off", "--model-dir", str(QWEN25), "--fake-engine",
                    "x", "--insecure-local")
    assert r.returncode == 2 and "--stagnation-cycle on needs --stagnation-note on" in r.stderr, r.stderr
    assert re.search(HELP_LINE.format(re.escape("--stagnation-cycle")), _run_server("--help").stdout, re.MULTILINE)
