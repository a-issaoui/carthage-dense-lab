"""N5 G707 (research/n5/plans/2026-11-20_g707_stagnation_note.md), tests written first: the stagnation note of
POST /v1/messages. A tool call that an earlier call of the conversation already made with the same input and the same
result, with no successful edit and no new command between the two (rule D2, native/stagnation.h), gets one sentence
as the last text of its result in the rendered prompt; the client's history is never changed.

Two layers, both CPU:
- the seam (build/anthropic_map, op render with "stagnation_note"): the rule as a table of hand-labelled sequences
  (zero tolerated mismatches: the correctness gate), the pairing of results with calls, the result forms, the rendered
  text and its prefix stability;
- build/carthage-server --fake-engine: the prompt the engine receives, the counter (per request: the notes of its last
  user message), the note with G695's reminder, the flags.
The replay's 192 calls (research/n5/results/n37/stagnation_t0) are not checked here: the row records hold no requests
(the plan's T0 section)."""
import json
import re
from collections.abc import Sequence
from typing import Any

import pytest
from test_server_messages import (HELP_LINE, IMAGE, LATER_TEXT, LOOP_CALL, QWEN25, UNEDITED_TEXT, _bare, _Breaker, _run_server, ids,
                                  loop_body, post, prompt_of, seam, template, with_text)

NOTE = "[Same call and same result as before; no file was edited and no new command was run between them.]"
DIRECTIVE = " Do something different: edit, run another check, or say what blocks you."
METRIC = "carthage_stagnation_notes_total"
GEN = "<|im_start|>assistant\n"  # Qwen2.5's generation prefix: the one part of a prompt the next request replaces


def note(n: int) -> str:
    """The text of occurrence n (n = 2: the first repeat)."""
    assert n >= 2
    return NOTE + (DIRECTIVE if n >= 3 else "") + (f" This is repeat {n - 1}." if n >= 4 else "")


# ---------------------------------------------------------------- sequences: one call and its result per step

Step = tuple[str, dict[str, Any], Any, bool]  # tool, input, result content, is_error


def bash(cmd: str, out: Any = "1 failed\n", err: bool = False) -> Step:
    return ("Bash", {"command": cmd}, out, err)


def read(path: str, out: Any = "def f():\n    return 1\n") -> Step:
    return ("Read", {"file_path": path}, out, False)


def edit(new: str = "b", out: Any = "done", err: bool = False, tool: str = "Edit") -> Step:
    return (tool, {"file_path": "/tmp/w/ring.py", "old_string": "a", "new_string": new}, out, err)


TEST = bash("python3 -m pytest -q")
LS = bash("ls", "ring.py\n")


def convo(steps: list[Step]) -> dict[str, Any]:
    """A task, then per step one assistant message with the call and one user message with its result (fresh ids, as
    Claude Code sends them). Step s's result is block 0 of message 2 + 2 * s."""
    ms: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": "Fix ring.py."}]}]
    for s, (tool, args, out, err) in enumerate(steps):
        tid = f"toolu_{s:024x}"
        res: dict[str, Any] = {"type": "tool_result", "tool_use_id": tid, "content": out}
        ms.append({"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": tool, "input": args}]})
        ms.append({"role": "user", "content": [dict(res, is_error=True) if err else res]})
    return _bare(messages=ms, max_tokens=64)


def renders(bodies: list[dict[str, Any]], mode: str | None = "on", **opts: Any) -> list[dict[str, Any]]:
    """Each body through the seam's render; mode None: the case as before G707 (no option at all)."""
    extra = dict(opts, **({"stagnation_note": mode} if mode else {}))
    got = seam([dict({"op": "render", "template": template(QWEN25), "body": b}, **extra) for b in bodies])
    for g in got:
        assert "error" not in g, g
    return got


def stagnant(b: dict[str, Any], **opts: Any) -> list[list[int]]:
    """[[message index, block index, n]] of the noted results, indices as the client sent them."""
    return renders([b], **opts)[0]["stagnant"]


def per_step(found: list[list[int]], steps: int) -> list[int]:
    """n of each step of a convo(): 1 where the result carries no note."""
    ns = [1] * steps
    for msg, block, n in found:
        assert block == 0 and msg % 2 == 0 and ns[msg // 2 - 1] == 1, found
        ns[msg // 2 - 1] = n
    return ns


def noted(b: dict[str, Any], found: list[list[int]]) -> dict[str, Any]:
    """The request the noted prompt is the plain render of: each note as a final text block of its result."""
    c = json.loads(json.dumps(b))
    for msg, block, n in found:
        r = c["messages"][msg]["content"][block]
        if isinstance(r["content"], str):
            r["content"] = [{"type": "text", "text": r["content"]}]
        r["content"].append({"type": "text", "text": note(n)})
    return c


# The oracle: hand-labelled sequences, n per step (1 = no note). The first block is the plan's transition table, one
# line each; every row is decided by the rule's text, never by running the code. Zero mismatches tolerated.
ORACLE: dict[str, tuple[list[Step], list[int]]] = {
    "nothing between": ([TEST, TEST], [1, 2]),
    "a readonly call between, new key": ([TEST, read("ring.py"), TEST], [1, 1, 2]),
    "a readonly call between, old key": ([read("ring.py"), TEST, TEST, read("ring.py"), TEST], [1, 1, 2, 1, 3]),
    "an old command between": ([LS, TEST, LS, TEST], [1, 1, 1, 2]),
    "an old command between, another result": ([LS, TEST, bash("ls", "ring.py\nt.py\n"), TEST], [1, 1, 1, 2]),
    "the same call with another result between": (
        [TEST, bash("python3 -m pytest -q", "2 failed\n"), TEST], [1, 1, 2]),
    "a new command between": ([TEST, LS, TEST], [1, 1, 1]),
    "a new command between, then a repeat": ([TEST, LS, TEST, TEST], [1, 1, 1, 2]),
    "a new command that failed between": ([TEST, bash("lz", "command not found", True), TEST], [1, 1, 1]),
    "a successful edit between": ([TEST, edit(), TEST], [1, 1, 1]),
    "a successful Write between": ([TEST, edit(tool="Write"), TEST], [1, 1, 1]),
    "a no-op edit between": ([TEST, edit("a"), TEST], [1, 1, 1]),
    "repeated edits": ([edit(), TEST, edit(), TEST], [1, 1, 1, 1]),
    "the same successful edit twice in a row": ([edit(), edit()], [1, 2]),
    "a failed edit between": ([TEST, edit(err=True), TEST], [1, 1, 2]),
    "a failed edit between, key already seen": ([edit(err=True), TEST, edit(err=True), TEST], [1, 1, 1, 2]),
    # the plan's cases 4 and 5
    "r1, r2, r2": ([TEST, bash("python3 -m pytest -q", "2 failed\n"), bash("python3 -m pytest -q", "2 failed\n")],
                   [1, 1, 2]),
    "five times": ([TEST] * 5, [1, 2, 3, 4, 5]),
    # the review's A, B, C three times: the second C is the first stagnant call, the third round is all stagnant
    "A B C three times": ([TEST, LS, bash("cat ring.py", "x\n")] * 3, [1, 1, 1, 1, 1, 2, 2, 2, 3]),
    "A B twice": ([TEST, LS] * 2, [1, 1, 1, 2]),
    # around an edit
    "an edit, then a loop": ([edit(), TEST, TEST, TEST], [1, 1, 2, 3]),
    "a loop, an edit, a loop": ([TEST, TEST, edit(), TEST, TEST], [1, 2, 1, 1, 2]),
    "a failed edit sent again": ([edit(err=True), edit(err=True), edit(err=True)], [1, 2, 3]),
    "a successful edit then the same one failing": ([edit(), edit(out="not found", err=True)], [1, 1]),
    # the result decides
    "an error and the same text without the flag": ([bash("x", "boom", True), bash("x", "boom")], [1, 1]),
    "the same error twice": ([bash("x", "boom", True), bash("x", "boom", True)], [1, 2]),
    "another input": ([bash("ls a", "f\n"), bash("ls b", "f\n")], [1, 1]),
    "another tool, same input": ([("Read", {"file_path": "a"}, "x", False), ("View", {"file_path": "a"}, "x", False)],
                                 [1, 1]),
    # readonly tools alone
    "a read loop": ([read("ring.py")] * 3, [1, 2, 3]),
    "read, edit, read": ([read("ring.py"), edit(), read("ring.py")], [1, 1, 1]),
    "greps between reads": ([read("a"), ("Grep", {"pattern": "f"}, "a:1\n", False), read("a"),
                             ("Glob", {"pattern": "*.py"}, "a\n", False), read("a")], [1, 1, 2, 1, 3]),
}


def test_g707_the_oracle_sequences_have_zero_mismatches():
    """The correctness gate (plan, review item 10): every hand-labelled sequence, exactly."""
    names = list(ORACLE)
    got = renders([convo(ORACLE[k][0]) for k in names])
    wrong = {k: (per_step(g["stagnant"], len(ORACLE[k][0])), ORACLE[k][1]) for k, g in zip(names, got, strict=True)
             if per_step(g["stagnant"], len(ORACLE[k][0])) != ORACLE[k][1]}
    assert not wrong, wrong


def test_g707_every_oracle_prompt_is_the_request_with_the_notes_as_final_text_blocks():
    """The rendering rule on every sequence: the noted prompt is, byte for byte, the plain render of the request with
    each note appended to its result as a text block. A sequence with no stagnant call renders as before."""
    names = list(ORACLE)
    bodies = [convo(ORACLE[k][0]) for k in names]
    got = renders(bodies)
    want = renders([noted(b, g["stagnant"]) for b, g in zip(bodies, got, strict=True)], None)
    for k, g, w in zip(names, got, want, strict=True):
        assert g["text"] == w["text"] and g["context"] == w["context"], k


def test_g707_the_golden_prompt_of_one_noted_result():
    """One noted result as the model reads it (Qwen2.5's template): the result, a newline, the sentence."""
    got = renders([convo([TEST, TEST])])[0]
    assert got["stagnant"] == [[4, 0, 2]]
    assert got["context"]["messages"][-1] == {"role": "tool", "content": "1 failed\n\n" + NOTE}
    tail = ("<|im_start|>user\n<tool_response>\n1 failed\n\n[Same call and same result as before; no file was edited "
            "and no new command was run between them.]\n</tool_response><|im_end|>\n" + GEN)
    assert got["text"].endswith(tail), got["text"][-400:]
    assert got["text"].count(NOTE) == 1
    failed = renders([convo([bash("x", "boom", True)] * 2)])[0]
    assert failed["context"]["messages"][-1] == {"role": "tool", "content": "Error: boom\n" + NOTE}


def test_g707_the_three_levels_and_the_count():
    """n = 2 the fact, n = 3 the directive, n >= 4 the count (N = n - 1); each result keeps the note of its own n."""
    got = renders([convo([TEST] * 6)])[0]
    assert got["stagnant"] == [[4, 0, 2], [6, 0, 3], [8, 0, 4], [10, 0, 5], [12, 0, 6]]
    tools = [m["content"] for m in got["context"]["messages"] if m["role"] == "tool"]
    assert tools == ["1 failed\n"] + ["1 failed\n\n" + note(n) for n in range(2, 7)]
    assert note(2) == NOTE and note(3) == NOTE + DIRECTIVE
    assert note(4) == NOTE + DIRECTIVE + " This is repeat 3." and note(6).endswith(" This is repeat 5.")


def test_g707_off_and_a_history_without_stagnation_render_as_before():
    """Off (the default) is the server without the rule: the same output as a case with no option, on every sequence;
    on changes nothing where no call is stagnant. Numerics tier byte_identical."""
    bodies = [convo(s) for s, _ in ORACLE.values()]
    plain, off, on = renders(bodies, None), renders(bodies, "off"), renders(bodies)
    for (name, (_, ns)), p, f, o in zip(ORACLE.items(), plain, off, on, strict=True):
        assert not {"stagnant", "compared", "steps"} & set(p) and f == dict(p, stagnant=[], compared=0, steps=0), name
        if set(ns) == {1}:
            assert dict(o, compared=0, steps=0) == f, name  # the cost counters are the detector's, not the prompt's
        else:
            assert o["text"] != p["text"], name


def test_g707_the_prompt_of_request_k_is_a_byte_prefix_of_request_k_plus_1():
    """A note is a function of the history up to its result: growing the conversation never rewrites an earlier
    result, so prefix reuse holds with notes present (levels 1 to 3, an edit and a new command on the way)."""
    steps = [TEST, TEST, TEST, read("ring.py"), TEST, TEST, edit(), TEST, LS, TEST, TEST, read("ring.py"), TEST]
    got = renders([convo(steps[:k]) for k in range(1, len(steps) + 1)])
    assert per_step(got[-1]["stagnant"], len(steps)) == [1, 2, 3, 1, 4, 5, 1, 1, 1, 1, 2, 1, 3]
    for k in range(len(got) - 1):
        assert got[k]["text"].endswith(GEN)
        assert got[k + 1]["text"].startswith(got[k]["text"][:-len(GEN)]), k
        assert got[k + 1]["stagnant"][:len(got[k]["stagnant"])] == got[k]["stagnant"], k


def test_g707_results_equal_in_the_first_300_bytes_and_different_after_are_not_equal():
    """The complete payload is compared (the replay's records keep 300 characters; the server never truncates)."""
    head = "F" * 300
    assert stagnant(convo([bash("t", head + "a"), bash("t", head + "b")])) == []
    assert stagnant(convo([bash("t", head + "a" * 5000 + "x"), bash("t", head + "a" * 5000 + "y")])) == []
    assert stagnant(convo([bash("t", head + "a" * 5000), bash("t", head + "a" * 5000)])) == [[4, 0, 2]]


def test_g707_the_key_is_the_input_with_sorted_keys_at_every_depth():
    """The same input in another key order, nested objects included, is the same call; any other value is not (a
    reworded Bash description included: the key is the whole input)."""
    a = {"command": "ls", "description": "list", "opts": {"x": 1, "y": [{"p": 1, "q": 2}]}}
    b = {"opts": {"y": [{"q": 2, "p": 1}], "x": 1}, "description": "list", "command": "ls"}
    assert stagnant(convo([("Bash", a, "f\n", False), ("Bash", b, "f\n", False)])) == [[4, 0, 2]]
    for other in (dict(a, description="show"), dict(a, opts={"x": 1, "y": [{"p": 1, "q": 3}]}),
                  dict(a, opts={"x": 1.5, "y": [{"p": 1, "q": 2}]}), {"command": "ls", "description": "list"}):
        assert stagnant(convo([("Bash", a, "f\n", False), ("Bash", other, "f\n", False)])) == [], other


def test_g707_the_detector_compares_each_payload_once():
    """One walk (Codex code review 2, finding 1): an occurrence is compared byte for byte with the one equal payload
    kept for its key since the last barrier, never with every earlier occurrence. Deterministic, no clock: the seam's
    "compared" is the payload bytes handed to a byte comparison. n identical calls with a p-byte result cost
    (n - 1) * p, not n * (n - 1) / 2 * p; results that differ are told apart by their hash and cost nothing; a
    barrier empties the table."""
    out = "F" * 32768
    sizes = (32, 64, 128)
    got = renders([convo([bash("t", out)] * n) for n in sizes])
    cost = {}
    for n, g in zip(sizes, got, strict=True):
        assert per_step(g["stagnant"], n) == list(range(1, n + 1)), n
        cost[n] = g["compared"]
        assert (n - 1) * len(out) <= cost[n] <= (n - 1) * (len(out) + 64), (n, cost[n])
    assert cost[128] * 31 == cost[32] * 127, cost  # linear in the occurrences, exactly
    differ = renders([convo([bash("t", f"{i:06d}" + out) for i in range(64)])])[0]
    assert differ["stagnant"] == [] and differ["compared"] == 0, differ["compared"]
    steps = [s for i in range(32) for s in (edit(str(i)), bash("t", out))]  # an edit before every repeat
    reset = renders([convo(steps)])[0]
    assert reset["stagnant"] == [] and reset["compared"] == 0, reset["compared"]


def test_g707_the_pairing_looks_each_call_and_each_result_up_once():
    """Codex code review 3: many calls in ONE assistant message (the pairing is per message). The id rule
    (am::result_calls, shared with --tool-result-order) finds a result's call through a hash of the call ids, and
    the detector a call's result by its position: the seam's "steps" (one per call id, per result id and per call)
    is 3 per call, not quadratic. Deterministic, no clock. Round 2 repeats round 1 with its results sent in reverse
    order: every result is still paired by its id and noted."""
    sizes = (256, 512, 1024)
    bodies = []
    for n in sizes:
        asst = [[_use(f"t{r}_{k}", "Read", {"file_path": f"f{k}.py"}) for k in range(n)] for r in range(2)]
        user = [[_res(f"t0_{k}", f"{k}\n") for k in range(n)], [_res(f"t1_{k}", f"{k}\n") for k in reversed(range(n))]]
        bodies.append(rounds(asst, user))
    for n, g in zip(sizes, renders(bodies), strict=True):
        assert sorted(g["stagnant"]) == [[4, k, 2] for k in range(n)], n
        assert g["steps"] == 2 * 3 * n, (n, g["steps"])


# ---------------------------------------------------------------- the result forms

def _texts(*parts: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": p} for p in parts]


FORMS = {  # name -> (the result content sent twice, whether the repeat is noted)
    "string": ("out\n", True),
    "empty string": ("", True),
    "one text block": (_texts("out\n"), True),
    "two text blocks": (_texts("out", "more"), True),
    "text then image": (_texts("out") + [IMAGE], True),
    "image then text": ([IMAGE] + _texts("out"), True),
    "image only": ([IMAGE], False),
    "empty list": ([], False),
}


@pytest.mark.parametrize("name", list(FORMS))
def test_g707_result_forms(name):
    """A string (empty included) or a list with a text block carries the note as its last text, rendered as a final
    text block would be; a result with no text block is compared and gets none."""
    content, is_noted = FORMS[name]
    b = convo([bash("t", content), bash("t", content)])
    got, plain = renders([b])[0], renders([b], None)[0]
    assert got["stagnant"] == ([[4, 0, 2]] if is_noted else [])
    if not is_noted:
        assert got["text"] == plain["text"]
        return
    assert got["text"] == renders([noted(b, [[4, 0, 2]])], None)[0]["text"]
    last = got["context"]["messages"][-1]["content"]
    assert last == plain["context"]["messages"][-1]["content"] + "\n" + NOTE


def test_g707_a_result_without_content_is_compared_and_not_noted():
    b = convo([TEST, TEST])
    for m in (2, 4):
        del b["messages"][m]["content"][0]["content"]
    got = renders([b])[0]
    assert got["stagnant"] == [] and got["text"] == renders([b], None)[0]["text"]


def test_g707_the_payload_is_compared_as_the_client_sent_it():
    """Byte equality of what was sent: a string and the same text as a block are two payloads; is_error false is its
    absence; a cache_control marker (Claude Code moves them between requests) is not part of the payload, on the
    result or on a content block."""
    assert stagnant(convo([bash("t", "out"), bash("t", _texts("out"))])) == []
    assert stagnant(convo([bash("t", _texts("a", "b")), bash("t", _texts("ab"))])) == []
    b = convo([TEST, TEST])
    b["messages"][2]["content"][0]["is_error"] = False
    assert stagnant(b) == [[4, 0, 2]]
    marked = convo([bash("t", _texts("out")), bash("t", _texts("out")), bash("t", _texts("out"))])
    marked["messages"][4]["content"][0]["cache_control"] = {"type": "ephemeral"}
    marked["messages"][6]["content"][0]["content"][0]["cache_control"] = {"type": "ephemeral"}
    assert stagnant(marked) == [[4, 0, 2], [6, 0, 3]]


# ---------------------------------------------------------------- pairing results with calls (result_order's id rule)

def _use(tid: str, tool: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": tid, "name": tool, "input": args}


def _res(tid: str, out: str) -> dict[str, Any]:
    return {"type": "tool_result", "tool_use_id": tid, "content": out}


def rounds(asst: Sequence[list[dict[str, Any]] | str], user: list[list[dict[str, Any]]]) -> dict[str, Any]:
    ms: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": "Read both."}]}]
    for a, u in zip(asst, user, strict=True):
        ms += [{"role": "assistant", "content": a}, {"role": "user", "content": u}]
    return _bare(messages=ms, max_tokens=64)


RA, RB = {"file_path": "a.py"}, {"file_path": "b.py"}


def test_g707_two_stagnant_results_of_one_message_are_noted_in_call_order():
    """The plan's case 11 with the results sent in another order than the calls: each result is paired by its id, the
    list names the blocks where the client put them, and the prompt renders them in call order (G629), each with its
    own note."""
    asst = [[_use(f"t{r}a", "Read", RA), _use(f"t{r}b", "Read", RB)] for r in range(2)]
    user = [[_res("t0a", "A\n"), _res("t0b", "B\n")], [_res("t1b", "B\n"), _res("t1a", "A\n")]]
    b = rounds(asst, user)
    got = renders([b])[0]
    assert sorted(got["stagnant"]) == [[4, 0, 2], [4, 1, 2]] and got["reordered"] == 1
    tools = [m["content"] for m in got["context"]["messages"] if m["role"] == "tool"]
    assert tools == ["A\n", "B\n", "A\n\n" + NOTE, "B\n\n" + NOTE]
    assert renders([b], tool_result_order="client")[0]["context"]["messages"][-2:] == [
        {"role": "tool", "content": "B\n\n" + NOTE}, {"role": "tool", "content": "A\n\n" + NOTE}]
    # two commands in one message: the second command's first appearance lies between the two first ones
    asst = [[_use(f"t{r}a", "Bash", {"command": "x"}), _use(f"t{r}b", "Bash", {"command": "y"})] for r in range(3)]
    user = [[_res(f"t{r}a", "A\n"), _res(f"t{r}b", "B\n")] for r in range(3)]
    assert stagnant(rounds(asst, user)) == [[4, 1, 2], [6, 0, 2], [6, 1, 3]]


def test_g707_swapped_results_are_paired_by_id_never_by_position():
    """Two calls whose results arrive swapped: by position call a would get B. Paired by id, round 2 repeats round 1;
    with the texts really swapped between the ids nothing repeats."""
    asst = [[_use(f"t{r}a", "Read", RA), _use(f"t{r}b", "Read", RB)] for r in range(2)]
    same = [[_res("t0b", "B\n"), _res("t0a", "A\n")], [_res("t1a", "A\n"), _res("t1b", "B\n")]]
    assert sorted(stagnant(rounds(asst, same))) == [[4, 0, 2], [4, 1, 2]]
    crossed = [[_res("t0a", "A\n"), _res("t0b", "B\n")], [_res("t1a", "B\n"), _res("t1b", "A\n")]]
    assert stagnant(rounds(asst, crossed)) == []


def test_g707_ambiguous_or_unmatched_ids_get_no_note_and_never_throw():
    """All or nothing per user message, as result_order: a call id two calls carry, a result id two results carry, an
    id no call carries, results after a user message, an assistant message that is a string: no note for that
    message, and the request renders as without the option. An id reused by a later assistant message is not
    ambiguous (the rule looks at one assistant message and its answer)."""
    one = [[_use(f"t{r}", "Read", RA)] for r in range(3)]
    ok = [[_res(f"t{r}", "A\n")] for r in range(3)]
    assert stagnant(rounds(one, ok)) == [[4, 0, 2], [6, 0, 3]]
    reused = rounds([[_use("t", "Read", RA)]] * 3, [[_res("t", "A\n")]] * 3)
    assert stagnant(reused) == [[4, 0, 2], [6, 0, 3]]
    twin = [_use("t", "Read", RA), _use("t", "Read", RB)]
    cases = {
        "duplicate call ids": rounds([twin, twin], [[_res("t", "A\n")], [_res("t", "A\n")]]),
        "duplicate results": rounds(one[:2], [[_res("t0", "A\n")], [_res("t1", "A\n"), _res("t1", "A\n")]]),
        "unmatched id": rounds(one[:2], [[_res("t0", "A\n")], [_res("zz", "A\n")]]),
        "one unmatched among two": rounds(one[:2], [[_res("t0", "A\n")], [_res("t1", "A\n"), _res("zz", "A\n")]]),
        "string assistant": rounds([one[0], "I read it again."], [[_res("t0", "A\n")], [_res("t1", "A\n")]]),
    }
    late = rounds(one[:2], ok[:2])
    late["messages"].insert(4, {"role": "user", "content": [{"type": "text", "text": "wait"}]})
    cases["a user message between"] = late
    for name, b in cases.items():
        got = renders([b])[0]
        assert got["stagnant"] == [] and got["text"] == renders([b], None)[0]["text"], name
    # an unpaired earlier occurrence is no occurrence: the third call repeats nothing the rule can name
    third = rounds(one, [[_res("zz", "A\n")], [_res("t1", "A\n")], [_res("t2", "A\n")]])
    assert stagnant(third) == [[6, 0, 2]]
    # an empty system message between the calls and their results (N5 G446) does not unpair them
    spaced = rounds(one[:2], ok[:2])
    spaced["messages"].insert(4, {"role": "system", "content": ""})
    assert stagnant(spaced) == [[5, 0, 2]]


def test_g707_an_unpaired_edit_or_new_command_resets():
    """Unknown outcomes cost notes, never add one: an edit-tool call whose result is not paired counts as an edit, a
    new command without a paired result as a new command."""
    for mid in (edit(), LS):
        b = convo([TEST, mid, TEST])
        b["messages"][4]["content"][0]["tool_use_id"] = "toolu_unmatched"
        assert stagnant(b) == [], mid[0]
        del b["messages"][4]  # the call with no result at all: two assistant messages in a row
        assert stagnant(b) == [], mid[0]


def test_g707_a_refused_body_is_still_refused_by_name():
    """The detector runs before the mapping and never throws: a malformed body gets the mapping's own 400."""
    b = convo([TEST, TEST])
    del b["messages"][4]["content"][0]["tool_use_id"]
    b2 = convo([TEST, TEST])
    b2["messages"][3]["content"][0]["input"] = "ls"
    b3 = convo([TEST, TEST])
    b3["messages"][4]["content"][0]["is_error"] = "yes"
    cases = [{"op": "render", "template": template(QWEN25), "body": x, "stagnation_note": "on"} for x in (b, b2, b3)]
    cases.append(dict(cases[0], body={"model": "m", "max_tokens": 1, "messages": "no"}))
    got = seam(cases)
    assert got[0]["error"]["message"].startswith("messages.4.content.0.tool_use_id"), got[0]
    assert got[1]["error"]["message"].startswith("messages.3.content.0.input"), got[1]
    assert got[2]["error"]["message"].startswith("messages.4.content.0.is_error"), got[2]
    assert got[3]["error"]["message"].startswith("messages"), got[3]


def test_g707_a_malformed_seam_option_is_the_error_of_its_case_alone():
    """Codex code review 2, finding 4: an option of the wrong kind ("stagnation_note": true, "readonly_tools": [1])
    is an error of that case, named, and the other cases of the batch are still rendered."""
    base = {"op": "render", "template": template(QWEN25), "body": convo([TEST, TEST])}
    bad = [("stagnation_note", dict(base, stagnation_note=True)),
           ("stagnation_note", dict(base, stagnation_note="yes")),
           ("stagnation_note", dict(base, stagnation_note=None)),
           ("readonly_tools", dict(base, stagnation_note="on", readonly_tools=[1])),
           ("readonly_tools", dict(base, stagnation_note="on", readonly_tools={"Read": 1})),
           ("edit_tools", dict(base, stagnation_note="on", edit_tools="Edit")),
           ("edit_tools", dict(base, edit_tools=["Edit", None]))]
    got = seam([c for _, c in bad] + [dict(base, stagnation_note="on")])
    for (name, _), g in zip(bad, got, strict=False):
        assert g["error"]["type"] == "invalid_case" and g["error"]["message"].startswith(name + " must be "), g
    assert got[-1]["stagnant"] == [[4, 0, 2]], got[-1]


def test_g707_the_tool_lists_are_options():
    """--edit-tools and --readonly-tools decide what resets: a command declared readonly no longer does, an edit tool
    taken off the list is a tool like any other (its first appearance resets even when it failed)."""
    assert stagnant(convo([TEST, LS, TEST])) == []
    assert stagnant(convo([TEST, LS, TEST]), readonly_tools=["Read", "Bash"]) == [[6, 0, 2]]
    assert stagnant(convo([TEST, read("a"), TEST]), readonly_tools=["Glob"]) == []
    assert stagnant(convo([TEST, edit(err=True), TEST])) == [[6, 0, 2]]
    assert stagnant(convo([TEST, edit(err=True), TEST]), edit_tools=["Write"]) == []
    assert stagnant(convo([TEST, edit(tool="Patch"), TEST, TEST]), edit_tools=["Patch"]) == [[8, 0, 2]]
    assert stagnant(convo([TEST, edit(), TEST]), edit_tools=["Edit"], readonly_tools=["Edit"]) == []  # an edit first


# ---------------------------------------------------------------- the server (fake engine)

def _levels(s: "_Breaker") -> tuple[float, ...]:
    return tuple(s.metric(f'{METRIC}{{level="{k}"}}') for k in (1, 2, 3))


def test_g707_the_engine_receives_the_noted_prompt_and_each_request_counts_the_notes_of_its_last_user_message(tmp_path):
    """--stagnation-note on: the prompt of a generation request is the client's request with each note as the last
    text of its result (token count of the same request with the note written in); count_tokens counts the client's
    conversation as sent. The counter is per request, by level: the notes of the request's last user message. A
    history sent again with one more pair re-renders its old notes without counting them; the same request sent
    again (a client's retry) is counted again, as G695's reminder is: the server keeps nothing between requests. A
    system message after the last user message changes nothing; a history ending with an assistant message (a
    prefill) is refused by the server and counts none (Codex code review 2, findings 2 and 3, and R2-3)."""
    done = ids(QWEN25, "Done.")
    with _Breaker(tmp_path, [done], "--repeat-turn", "off", "--stagnation-note", "on", "--reuse", "512") as s:
        want = (0.0, 0.0, 0.0)
        assert _levels(s) == want
        for pairs, found in ((1, []), (2, [[4, 0, 2]]), (3, [[4, 0, 2], [6, 0, 3]]),
                             (4, [[4, 0, 2], [6, 0, 3], [8, 0, 4]]), (5, [[4, 0, 2], [6, 0, 3], [8, 0, 4], [10, 0, 5]])):
            b = loop_body(pairs)
            plain = s.tokens(b)
            assert prompt_of(s.ask(b)["usage"]) == s.tokens(noted(b, found)), pairs
            assert (s.tokens(noted(b, found)) > plain) == bool(found) and s.tokens(b) == plain, pairs
            if found:
                level = min(found[-1][2], 4) - 1
                want = tuple(w + (k + 1 == level) for k, w in enumerate(want))
            assert _levels(s) == want, pairs
        assert want == (1.0, 1.0, 2.0)
        s.tokens(loop_body(5))  # count_tokens adds no note and counts none
        text_tail = with_text(loop_body(3), "Why?")  # the last user message holds no result: nothing new to count
        assert prompt_of(s.ask(text_tail)["usage"]) == s.tokens(with_text(noted(loop_body(3), [[4, 0, 2], [6, 0, 3]]), "Why?"))
        assert _levels(s) == want
        s.ask(loop_body(2))  # the same request again: its note is counted again
        assert _levels(s) == (2.0, 1.0, 2.0)
        tail = loop_body(3)
        tail["messages"].append({"role": "system", "content": ""})  # N5 G446: Claude Code's empty system message
        assert prompt_of(s.ask(tail)["usage"]) == s.tokens(noted(tail, [[4, 0, 2], [6, 0, 3]]))
        assert _levels(s) == (2.0, 2.0, 2.0)
        s.ask(with_text(tail, "Why?"))  # and a text message after it: no result in the last user message
        assert _levels(s) == (2.0, 2.0, 2.0)
        prefill = loop_body(3)  # a history ending with an assistant message is refused and counts none (as G695's reminder)
        prefill["messages"].append({"role": "assistant", "content": [{"type": "text", "text": "I will"}]})
        r = post(s.url, dict(prefill, stream=False))
        assert r.status_code == 400 and "prefill" in r.json()["error"]["message"], r.text
        assert _levels(s) == (2.0, 2.0, 2.0)
        prefill["messages"].append({"role": "system", "content": ""})  # R4-1: the effective tail is still the assistant
        post(s.url, dict(prefill, stream=False))
        assert _levels(s) == (2.0, 2.0, 2.0)
    assert s.log.read_text().count("stagnation note") == 6


def test_g707_off_is_the_server_without_the_rule(tmp_path):
    done = ids(QWEN25, "Done.")
    with _Breaker(tmp_path, [done], "--repeat-turn", "off", "--stagnation-note", "off") as s:
        b = loop_body(4)
        assert prompt_of(s.ask(b)["usage"]) == s.tokens(b)
        assert _levels(s) == (0.0, 0.0, 0.0)  # the family is always written: a stable scrape schema
    assert "stagnation note" not in s.log.read_text()


def test_g707_on_is_the_default(tmp_path):
    """The default since the two T2 rows (results/n37/t2_recovery: 26 and 25 of 32 against 24, 24 and 23): a server
    started without the flag sends the prompt and counts the notes of one started with `on`."""
    done, seen = ids(QWEN25, "Done."), []
    for flags in ((), ("--stagnation-note", "on")):
        d = tmp_path / ("default" if not flags else "on")
        d.mkdir()
        with _Breaker(d, [done], "--repeat-turn", "off", *flags, stagnation=None) as s:
            seen.append((prompt_of(s.ask(loop_body(4))["usage"]), _levels(s), s.log.read_text().count("stagnation note")))
    assert seen[0] == seen[1] and sum(seen[0][1]) > 0 and seen[0][2] > 0, seen


def test_g707_the_note_and_the_g695_reminder_in_their_fixed_order(tmp_path):
    """Both on one request (the last answers identical, no edit; the last call stagnant): the note inside the tool
    result, then G695's reminder as the user message after it. Each is counted in its own family."""
    reply = ids(QWEN25, LOOP_CALL)
    with _Breaker(tmp_path, [reply], "--repeat-turn", "end", "--stagnation-note", "on", unedited="remind") as s:
        stops, prompts = [], []
        for pairs in (0, 1, 2):
            j = s.ask(loop_body(pairs))
            stops.append(j["stop_reason"])
            prompts.append(prompt_of(j["usage"]))
        both = with_text(noted(loop_body(2), [[4, 0, 2]]), UNEDITED_TEXT)
        assert stops == ["tool_use", "tool_use", "end_turn"], stops
        assert prompts == [s.tokens(loop_body(0)), s.tokens(loop_body(1)), s.tokens(both)], prompts
        assert s.metric("carthage_repeat_turn_reminded_total") == 1 and _levels(s) == (1.0, 0.0, 0.0)
    got = renders([both], None)[0]["text"]
    assert got.index(NOTE) < got.index(UNEDITED_TEXT) and got.endswith(UNEDITED_TEXT + "<|im_end|>\n" + GEN)


def test_g707_the_notes_and_the_g719_reminders_in_their_fixed_order(tmp_path):
    """--repeat-turn-unedited hold (N5 G719) with the note: every stagnant result keeps its note, the reminder (the
    first text, then the later one) stays the request's last user text, and the turn ends at the cap H = 5, not
    before. Each family is counted on its own."""
    reply = ids(QWEN25, LOOP_CALL)
    with _Breaker(tmp_path, [reply], "--repeat-turn", "end", "--stagnation-note", "on", unedited="hold") as s:
        found = [[4, 0, 2], [6, 0, 3], [8, 0, 4]]
        want = [loop_body(0), loop_body(1), with_text(noted(loop_body(2), found[:1]), UNEDITED_TEXT),
                with_text(noted(loop_body(3), found[:2]), LATER_TEXT), with_text(noted(loop_body(4), found), LATER_TEXT)]
        stops, prompts = [], []
        for pairs in range(5):
            j = s.ask(loop_body(pairs))
            stops.append(j["stop_reason"])
            prompts.append(prompt_of(j["usage"]))
        assert stops == ["tool_use"] * 4 + ["end_turn"], stops
        assert prompts == [s.tokens(w) for w in want], prompts
        assert s.metric("carthage_repeat_turn_ended_unedited_total") == 1 and _levels(s) == (1.0, 1.0, 1.0)
    got = renders([want[3]], None)[0]["text"]
    assert got.index(NOTE) < got.index(LATER_TEXT) and got.endswith(LATER_TEXT + "<|im_end|>\n" + GEN)


def test_g707_flag_values_refused_by_name():
    for bad in ("yes", "ON", ""):
        r = _run_server("--stagnation-note", bad, "--model-dir", str(QWEN25), "--fake-engine", "x", "--insecure-local")
        assert r.returncode == 2 and "--stagnation-note" in r.stderr and "must be off or on" in r.stderr, (bad, r.stderr)
    for bad in ("", "Read,,Grep", "Read,"):
        r = _run_server("--readonly-tools", bad, "--model-dir", str(QWEN25), "--fake-engine", "x", "--insecure-local")
        assert r.returncode == 2 and "--readonly-tools" in r.stderr and "none empty" in r.stderr, (bad, r.stderr)
    out = _run_server("--help").stdout
    for flag in ("--stagnation-note", "--readonly-tools"):
        assert re.search(HELP_LINE.format(re.escape(flag)), out, re.MULTILINE), out
