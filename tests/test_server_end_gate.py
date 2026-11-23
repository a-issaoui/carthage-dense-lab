"""G791, the end gate and its requirement ledger, stage 1a (FINAL_SPEC 2026-11-22, sections 2.1-2.3 and 2.5-2.8),
tests written first. The server keeps a ledger of the current user turn from the request's history alone and feeds one
marked block, then the format's call opening, when the model ends its answer after an edit (C1: a universal
requirement row) or when the repeat guard would end the turn (C2: the answer is served whole, and the next request's
answer starts with the block: N with no edit, F after one). A failing output's name that an edit added and no file
call used gets a fact note on its result (N1). The rows come from the server's own list writer
(--ledger server, stage 1b) or, for the seam and the T0 replay, explicit input; with --ledger off the gate states
facts only (N, F, N1).

Three parts, all CPU:
- part A, the seam (build/anthropic_map, op end_gate with rows as input; op render with "end_gate"): the ledger, the
  choice, the blocks and the notes, as tables of hand-built histories (spec tests 1-19, 44);
- part B, build/carthage-server --fake-engine: the spare, the prefix, the reminder it replaces, the counters, the
  refusals, and the server with the gate off (spec tests 30-43);
- part C, stage 1b in the server (--ledger server: tools/ledger_units.py as `python3 -I`, the list notes, the memo,
  the failures, the internal generation's body; spec tests 26-29) and C1 fed from the list's rows (tests 32-34).
The module's own tests (20-25) are tests/test_ledger_units.py."""
import copy
import hashlib
import importlib.util
import random
import re
from typing import Any

import pytest
from test_server_messages import (HELP_LINE, KEY, LATER_TEXT, LOOP_CALL, LOOP_CMD, LOOP_RESULT, QWEN3, QWEN25,
                                  REPEAT_END_TEXT, ROOT, UNEDITED_TEXT, _Breaker, _bare, _plain, _run_server, edit_body,
                                  hold_end_text, ids, loop_body, metric, prompt_of, seam, template, with_text)
from test_server_stagnation import NOTE, ORACLE, convo

GEN = "<|im_start|>assistant\n"  # Qwen2.5's generation prefix
OPEN = "<tool_call>\n{"  # the Qwen2.5 template's call opening (call_open, a newline, call_line), as the gate feeds it
REST = LOOP_CALL[len(OPEN):]  # what the model writes to finish the call the block opened
CALL_BLOCK = {"type": "tool_use", "name": "Bash", "input": LOOP_CMD}
GATE = ("--repeat-turn", "end", "--end-gate", "on")
FIRST_F = "This command, executed after the last edit, ended with an error status"
FIRST_N = "The same reply was given"
NEW_FILE = ("If this needs a new file, place it where the project's build and tests do not load it, and erase it "
            "after.")
assert LOOP_CALL.startswith(OPEN)

Call = tuple[str, dict[str, Any], Any, bool]  # tool, input, result content, is_error


def bash(cmd: str, out: Any = "", err: bool = False, desc: str | None = None) -> Call:
    args = {"command": cmd} if desc is None else {"command": cmd, "description": desc}
    return ("Bash", args, out, err)


def edit(path: str, old: str, new: str, out: str = "The file has been updated.", err: bool = False) -> Call:
    return ("Edit", {"file_path": path, "old_string": old, "new_string": new}, out, err)


def read(path: str, out: str, err: bool = False) -> Call:
    return ("Read", {"file_path": path}, out, err)


class Convo:
    """A conversation as Claude Code sends it: the task, then per step one assistant message (an optional text, then
    its calls) and one user message with their results (fresh ids). result(k) is the k-th call's (msg, block)."""

    def __init__(self, task: str = "Fix ring.py.") -> None:
        self.ms: list[dict[str, Any]] = [{"role": "user", "content": [{"type": "text", "text": task}]}]
        self.n = 0
        self.results: list[tuple[int, int]] = []

    def step(self, *calls: Call, text: str | None = None) -> "Convo":
        asst: list[dict[str, Any]] = [] if text is None else [{"type": "text", "text": text}]
        user: list[dict[str, Any]] = []
        for tool, args, out, err in calls:
            tid = f"toolu_{self.n:024x}"
            self.n += 1
            asst.append({"type": "tool_use", "id": tid, "name": tool, "input": args})
            r = {"type": "tool_result", "tool_use_id": tid, "content": out}
            user.append(dict(r, is_error=True) if err else r)
            self.results.append((len(self.ms) + 1, len(user) - 1))
        self.ms += [{"role": "assistant", "content": asst}, {"role": "user", "content": user}]
        return self

    def say(self, text: str, *calls: Call) -> "Convo":
        """An assistant message the client has not answered yet (the request's last message)."""
        asst: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for tool, args, _, _ in calls:
            asst.append({"type": "tool_use", "id": f"toolu_{self.n:024x}", "name": tool, "input": args})
            self.n += 1
        self.ms.append({"role": "assistant", "content": asst})
        return self

    def user(self, *texts: str) -> "Convo":
        self.ms.append({"role": "user", "content": [{"type": "text", "text": t} for t in texts]})
        return self

    def body(self, max_tokens: int = 256) -> dict[str, Any]:
        return _bare(messages=copy.deepcopy(self.ms), max_tokens=max_tokens)


def gates(bodies: list[dict[str, Any]], rows: Any = (), **opts: Any) -> list[dict[str, Any]]:
    """Each body through the seam's end_gate op (rows: (id, text) pairs, the T0 replay's explicit data)."""
    got = seam([dict({"op": "end_gate", "body": b, "rows": [list(r) for r in rows]}, **opts) for b in bodies])
    for g in got:
        assert "error" not in g, g
    return got


def gate(b: dict[str, Any], rows: Any = (), **opts: Any) -> dict[str, Any]:
    return gates([b], rows, **opts)[0]


def renders(bodies: list[dict[str, Any]], **opts: Any) -> list[dict[str, Any]]:
    got = seam([dict({"op": "render", "template": template(QWEN25), "body": b}, **opts) for b in bodies])
    for g in got:
        assert "error" not in g, g
    return got


def fact(token: str, path: str) -> str:
    return (f'The name "{token}" in this error is in text an edit inserted (to {path}); no successful file edit or file '
            f'opening in this session used a path containing "{token}".')


def umark(k: int, text: str = "x", n: int = 1, of: int = 1) -> str:
    """A U block's head as the server writes it (the marker and the fixed first sentence)."""
    return f'[Carthage end check: stop {n}/{of}, R{k}] Requirement R{k}, word for word: "{text}"'


def with_notes(b: dict[str, Any], notes: list[list[Any]]) -> dict[str, Any]:
    """The request whose plain render is the noted prompt: each note as a final text block of its result."""
    c = copy.deepcopy(b)
    for msg, block, text in notes:
        r = c["messages"][msg]["content"][block]
        if isinstance(r["content"], str):
            r["content"] = [{"type": "text", "text": r["content"]}]
        r["content"].append({"type": "text", "text": text})
    return c


def metrics_text(s: _Breaker) -> str:
    httpx = pytest.importorskip("httpx")
    return httpx.get(s.url + "/metrics", headers={"Authorization": f"Bearer {KEY}"}).text


def gate_total(s: _Breaker) -> float:
    """Every block fed, whatever its labels."""
    return metric(s.url, "carthage_end_gate_total{")


def gate_count(s: _Breaker, trigger: str, pick: str, then: str) -> float:
    return s.metric(f'carthage_end_gate_total{{trigger="{trigger}",pick="{pick}",then="{then}"}}')


# ---------------------------------------------------------------- the target shapes (TASKS: movefn, winner, getpath, grep)

MOVEFN = ("Move the function parse_date from utils.py into a new module dates.py and update every use of it. "
          "utils.py must no longer define or import parse_date, and behaviour must not change.")
SCHEDULE = ('import utils\n\n\ndef same_month(a, b):\n    """Whether two dates written YYYY-MM-DD are in the same month of '
            'the same year."""\n    return utils.parse_date(a)[:2] == utils.parse_date(b)[:2]\n')
MOVE_EDIT = edit("/w/schedule.py", "import utils", "from dates import parse_date")
TRACE = ('Exit code 1\nTraceback (most recent call last):\n  File "<string>", line 1, in <module>\n  File "/w/schedule.py", '
         "line 1, in <module>\n    from dates import parse_date\nModuleNotFoundError: No module named 'dates'")
IMPORT = bash("python3 -c 'import schedule'", TRACE, True, "Check the import")
GETPATH_ROW = 'Any other path raises ValueError, whatever data is: "a..b", ".a", "[0]".'
PROBE = {"command": "python3 -c \"from board import winner; print(winner(['XX', 'OOO', '...']))\"",
         "description": "Probe a short row"}
PROBE_OUT = ('Exit code 1\nTraceback (most recent call last):\n  File "<string>", line 1, in <module>\n  File '
             '"/w/board.py", line 6, in winner\n    lines.append("".join(board[i][i] for i in range(3)))\n'
             "IndexError: string index out of range")


def movefn(*more: Call) -> Convo:
    """movefn's failing shape (G790): the file read, the imports moved to the new module, which was never created."""
    c = Convo(MOVEFN).step(read("/w/schedule.py", SCHEDULE)).step(MOVE_EDIT).step(IMPORT)
    for x in more:
        c.step(x)
    return c


def winner_body(pairs: int) -> dict[str, Any]:
    """winner's no-edit loop: one failing probe, then `pairs` identical turns of the loop's call (loop_body)."""
    b = loop_body(pairs)
    tid = "toolu_" + "p" * 24
    b["messages"][1:1] = [
        {"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Bash", "input": PROBE}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": PROBE_OUT, "is_error": True}]}]
    return b


def movefn_body(pairs: int) -> dict[str, Any]:
    """movefn's edited loop: the edit, the failing import, then `pairs` identical turns of the loop's call."""
    b = loop_body(pairs)
    b["messages"][0]["content"][0]["text"] = MOVEFN
    head = movefn().body()["messages"][1:]
    b["messages"][1:1] = head
    return b


# ================================================================ part A: the ledger, pure, through the seam

def test_rows_input_and_turn_scope():
    """1: the rows are the input's, as given; t0 is the last user message with a text that is no <system-reminder>
    and no tool_result, and runs and markers before it are not this turn's."""
    c = Convo("First task.").step(bash("make", "boom", True), text=umark(1))
    one = gate(c.body(), [(1, "Every input works.")])
    assert [(r["id"], r["text"]) for r in one["rows"]] == [(1, "Every input works.")] and one["t0"] == 0
    assert one["runs_n"] == 1 and len(one["markers"]) == 1
    assert gate(c.body())["rows"] == []
    c.user("Second task.").step(bash("ls", "a\n"))
    got = gate(c.body())
    assert got["t0"] == 3 and got["runs_n"] == 1 and got["markers"] == [] and got["failing"] is None
    c.user("<system-reminder>Note.</system-reminder>").step(bash("ls -l", "a\n"))
    assert gate(c.body())["t0"] == 3, "a reminder-only user text is no turn"
    c.ms.append({"role": "user", "content": "Third, as a string."})
    assert gate(c.body())["t0"] == len(c.ms) - 1


def test_runs_use_run_tools():
    """2: under Claude Code's default tool names an error of TodoWrite, WebFetch, Task or Read is no run; Bash's is.
    --run-tools decides."""
    c = Convo().step(("TodoWrite", {"todos": []}, "bad", True), ("WebFetch", {"url": "http://x"}, "404", True),
                     ("Task", {"prompt": "p"}, "failed", True), read("/w/a.py", "missing", True),
                     bash("make", "boom", True))
    assert gate(c.body())["runs_n"] == 1
    got = gate(c.body(), run_tools=["Bash", "WebFetch"])
    assert got["runs_n"] == 2 and [r["cmd"] for r in got["runs"]][1] == "make"


def test_universal_words():
    """3: whole words, any case; in the order they occur; the default is the T0 replay's M6 set (whatever, always,
    never, every, each, no, none: "any" left); the configured list replaces it."""
    rows = [(1, "Works for any input, whatever it is."), (2, "A company, anyone or everything; nobody, nothing."),
            (3, "Every value is always kept."), (4, "each item, none or no row, never twice")]
    got = gate(Convo().body(), rows)["rows"]
    assert [r["universal"] for r in got] == [["whatever"], [], ["every", "always"], ["each", "none", "no", "never"]]
    got = gate(Convo().body(), rows, universal=["any"])["rows"]
    assert [r["universal"] for r in got] == [["any"], [], [], []]


def test_universal_words_lowercase_or_sentence_start():
    """3 (T0 run 2): a word counts in lowercase, or capitalised where a sentence starts (the text's start, or after
    . ! ? or : and spaces); elsewhere a capitalised form is the code's own name (Python's None)."""
    rows = [(1, "f: returns None otherwise."), (2, "None of the keys is kept."), (3, "It never fails."),
            (4, "Keys are checked. Never twice."), (5, "Maps a key to Every.value"), (6, "Rule: Each key once.")]
    got = gate(Convo().body(), rows)["rows"]
    assert [r["universal"] for r in got] == [[], ["none"], ["never"], ["never"], [], ["each"]]


def test_error_word_and_name():
    """4: "raises ValueError" sets both; "terror" and "ErrorProne" neither; an error word alone sets error_word."""
    got = gate(Convo().body(), [(1, "It raises ValueError on a bad path."), (2, "A terror, an ErrorProne check."),
                                (3, "Bad input is an error.")])["rows"]
    assert [(r["error_word"], r["error_name"]) for r in got] == [(True, "ValueError"), (False, ""), (True, "")]


def test_positional_binding():
    """5: the first call of the message holding the R2 marker is bound; its second call and the next message's are not."""
    c = Convo().step(edit("/w/a.py", "a", "b")).step(bash("python3 t.py 1", "1\n"), bash("python3 t.py 2", "2\n"),
                                                    text=umark(2)).step(bash("python3 t.py 3", "3\n"))
    got = gate(c.body(), [(1, "x"), (2, "Every case.")])
    assert [r["bound"] for r in got["runs"]] == [True, False, False]
    assert got["markers"] == [["stop", 1, 1, 2, 3]] and [r["spent"] for r in got["rows"]] == [False, True]


def test_status_and_literal_evidence():
    """6: OPEN with no bound run, STALE when a successful edit follows it (a failed one does not: G735's tool rule),
    SHOWN for an error output on an error_word row, FAILED on a row with none; literal_runs lists the runs after the
    edit whose cmd or output holds a literal, and the choice does not depend on them."""
    rows = [(1, GETPATH_ROW), (2, "Works for every list.")]

    def status(c: Convo) -> list[str]:
        return [r["status"] for r in gate(c.body(), rows)["rows"]]

    base = Convo().step(edit("/w/p.py", "a", "b"))
    assert status(copy.deepcopy(base)) == ["open", "open"]
    c = copy.deepcopy(base).step(bash("python3 -c 'get(d, \"a..b\")'", "ValueError\n", True), text=umark(1))
    assert status(c) == ["shown", "open"]
    assert status(copy.deepcopy(c).step(edit("/w/p.py", "b", "c"))) == ["stale", "open"]
    assert status(copy.deepcopy(c).step(edit("/w/p.py", "zz", "c", "String not found", True))) == ["shown", "open"]
    c2 = copy.deepcopy(base).step(bash("python3 t.py", "IndexError\n", True), text=umark(2))
    assert status(c2) == ["open", "failed"]
    c3 = copy.deepcopy(base).step(bash("python3 t.py", "ok\n"), text=umark(2))
    assert status(c3) == ["open", "shown"]
    lit = copy.deepcopy(base).step(bash("python3 -c \"print(get({}, 'a..b'))\"", "None\n"))
    plain = copy.deepcopy(base).step(bash("ls", "p.py\n"))
    a, b = gates([lit.body(), plain.body()], rows)
    assert a["rows"][0]["literal_runs"] == [0] and b["rows"][0]["literal_runs"] == []
    assert a["rows"][0]["literals"] == ['"a..b"', '".a"', '"[0]"']
    assert a["choice_stop"] == b["choice_stop"] == {"kind": "universal", "row": 1, "run": None}


def test_failing_latest_after_edit():
    """7: movefn's shape: the failing import, then clean ls, find and git log: failing is the import. The same cmd run
    again clean clears it, and so does the same command with another description (Claude Code's Bash input)."""
    got = gate(movefn(bash("ls", "schedule.py\n"), bash("find . -name '*.py'", "./schedule.py\n"),
                      bash("git log --oneline", "abc init\n")).body())
    assert got["failing"] == 0 and got["runs"][0]["cmd"] == "python3 -c 'import schedule'"
    assert gate(movefn(bash("python3 -c 'import schedule'", "")).body())["failing"] is None
    assert gate(movefn(bash("python3 -c 'import schedule'", "", desc="Again")).body())["failing"] is None
    before = Convo().step(IMPORT).step(edit("/w/schedule.py", "x", "y"))
    assert gate(before.body())["failing"] is None, "a run before the edit is not this epoch's"


def test_failing_exclusions():
    """8: no failing for an exit-status line alone (grep's exit 1: TASKS:1127-1133), an error the stated behaviour
    names (a row, or a read result before the run: getpath), the run bound to a U marker, or an empty text."""
    e = edit("/w/p.py", "a", "b")
    trace = "Traceback (most recent call last):\n  File \"t.py\", line 3\nValueError: bad path 'a..b'"
    assert gate(Convo().step(e).step(bash("python3 find.py zz notes.txt", "Exit code 1", True)).body())["failing"] is None
    named = Convo().step(e).step(bash("python3 t.py", trace, True))
    assert gate(named.body())["failing"] == 0
    assert gate(named.body(), [(1, GETPATH_ROW)])["failing"] is None
    read_first = Convo().step(read("/w/p.py", "def get_path():\n    '''raises ValueError'''\n")).step(e)
    assert gate(read_first.step(bash("python3 t.py", trace, True)).body())["failing"] is None
    bound = Convo().step(e).step(bash("python3 t.py", "IndexError: x", True), text=umark(1))
    assert gate(bound.body(), [(1, "Every list.")])["failing"] is None
    assert gate(Convo().step(e).step(bash("python3 t.py", "", True)).body())["failing"] is None
    spec = importlib.util.spec_from_file_location("t0_replay", ROOT / "tools/t0_replay.py")
    assert spec and spec.loader
    t0r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t0r)
    assert gate(Convo().body())["exit_status_line"] == t0r.KNOWN_FAILURES[0]


def test_last_edit_equals_edited():
    """9: last_edit() >= 0 is edited() on every fixture of the stagnation and messages suites, followup off and on."""
    bodies = [convo(s) for s, _ in ORACLE.values()] + [edit_body(p, is_error=e) for p in (0, 2) for e in (False, True)]
    bodies += [loop_body(3), edit_body(1, tool="Write")]
    followup = Convo().step(edit("/w/a.py", "a", "b", "not found", True)).step(bash("sed -i s/a/b/ a.py", "")).body()
    bodies.append(followup)
    seen = set()
    for on in (False, True):
        for b, g in zip(bodies, gates(bodies, followup=on), strict=True):
            assert (g["last_edit_all"] >= 0) == g["edited"], (on, b["messages"])
            seen.add(g["edited"])
    assert seen == {True, False}
    assert [g["edited"] for g in gates([followup], followup=False) + gates([followup], followup=True)] == [False, True]


def test_markers_counted():
    """10: a marker counts at a line start, with a fixed first sentence and a tool_use after its text; an echo in a
    final answer, a marker in a tool result or in user text, or one inside a quoted output does not (once per
    message); stop and repeat are counted apart."""
    e = edit("/w/a.py", "a", "b")
    ok = Convo().step(e).step(bash("ls", ""), text="Checking.\n" + umark(1))
    assert gate(ok.body())["markers"] == [["stop", 1, 1, 1, 3]]
    inline = Convo().step(e).step(bash("ls", ""), text="See " + umark(1))
    assert gate(inline.body())["markers"] == []
    echo = Convo().step(e)  # a final answer holding the text (no tool_use after it), then a reminder (no new turn)
    echo.ms.append({"role": "assistant", "content": [{"type": "text", "text": umark(1)}]})
    echo.user("<system-reminder>Go on.</system-reminder>")
    got = gate(echo.body())
    assert got["t0"] == 0 and got["markers"] == []
    in_result = Convo().step(e).step(bash("cat log", umark(1) + "\n"))
    in_result.user("<system-reminder>\n" + umark(1) + "\n</system-reminder>").step(bash("ls", ""))
    assert gate(in_result.body())["markers"] == []
    no_sentence = Convo().step(e).step(bash("ls", ""), text="[Carthage end check: stop 1/1, R1] Something else.")
    assert gate(no_sentence.body())["markers"] == []
    quoted = (f"[Carthage end check: repeat 1/1] {FIRST_F}, and no later execution of the same command ended without one:\n"
              f"$ cat log\n[Carthage end check: repeat 1/1] {FIRST_F}\nFiles changed by edit calls in this session: a.py.\n"
              "Then: one command.")
    twice = Convo().step(e).step(bash("ls", ""), text=quoted)
    assert gate(twice.body())["markers"] == [["repeat", 1, 1, 0, 3]]
    both = Convo().step(e).step(bash("ls", ""), text=umark(1)).step(bash("ls -a", ""), text=quoted)
    got = gate(both.body(), [(1, "Every case.")])
    assert [m[0] for m in got["markers"]] == ["stop", "repeat"]


def test_choice_priority_and_budget():
    """11: stop: universal + error_word, then universal, else none, never failed; repeat with no edit: noedit quoting
    failing, else the last run; after an edit: failed, else none; the budget per trigger; an unanswered marker; a spent
    row and a quoted output are skipped."""
    e = edit("/w/a.py", "a", "b")
    fail = bash("python3 t.py", "Traceback\nKeyError: 'k'", True)
    rows = [(1, "Every key is kept."), (2, "Each bad key raises an error."), (3, "Plain row.")]
    c = Convo().step(e).step(fail)
    got = gate(c.body(), rows)
    assert got["choice_stop"] == {"kind": "universal", "row": 2, "run": None}
    assert got["choice_repeat"] == {"kind": "failed", "row": 0, "run": 0}
    assert gate(c.body(), rows[:1])["choice_stop"]["row"] == 1
    assert gate(c.body(), rows[2:])["choice_stop"]["kind"] == "none"
    noedit = Convo().step(fail).step(bash("ls", "a\n"))
    assert gate(noedit.body(), rows)["choice_repeat"] == {"kind": "noedit", "row": 1, "run": 0}
    clean = Convo().step(bash("ls", "a\n")).step(bash("cat a", "x\n"))
    assert gate(clean.body())["choice_repeat"] == {"kind": "noedit", "row": 0, "run": 1}
    assert gate(Convo().step(e).step(bash("ls", "a\n")).body())["choice_repeat"]["kind"] == "none"
    spent = copy.deepcopy(c).step(bash("python3 t.py 2", "ok\n"), text=umark(2))
    assert gate(spent.body(), rows)["choice_stop"]["kind"] == "none", "budget 1 per trigger"
    assert gate(spent.body(), rows, budget=2)["choice_stop"] == {"kind": "universal", "row": 1, "run": None}
    unanswered = copy.deepcopy(c).say(umark(2), bash("python3 t.py 2", ""))
    got = gate(unanswered.body(), rows, budget=3)
    assert got["marker_unanswered"] and got["choice_stop"]["kind"] == got["choice_repeat"]["kind"] == "none"
    block = gate(c.body(), rows, budget=2, repeats=2)["text_repeat"]
    after = copy.deepcopy(c).step(bash("ls", "a\n"), text=block)
    got = gate(after.body(), rows, budget=2)
    assert got["failing_hash"] in got["quoted"] and got["choice_repeat"]["kind"] == "none"
    other = copy.deepcopy(after).step(bash("python3 t.py", "Traceback\nKeyError: 'j'", True))
    assert gate(other.body(), rows, budget=2)["choice_repeat"] == {"kind": "failed", "row": 0, "run": 2}


def test_no_voluntary_noedit():
    """12: C1 never arms with no edit, whatever the rows."""
    c = Convo().step(bash("python3 t.py", "IndexError: x", True))
    got = gate(c.body(), [(1, "Any board raises ValueError."), (2, "Every row.")])
    assert got["choice_stop"]["kind"] == "none" and got["text_stop"] == ""


LANGS = {  # language -> (file, old, new, the compiler's or runtime's first error line)
    "python": ("main.py", "import utils", "from shapes import area", "ModuleNotFoundError: No module named 'shapes'"),
    "go": ("main.go", 'import "fmt"', 'import (\n\t"fmt"\n\t"shapes"\n)', 'main.go:4:2: cannot find package "shapes" in any of:'),
    "rust": ("main.rs", "use std::io;", "use std::io;\nuse shapes::area;", "error[E0432]: unresolved import `shapes`"),
    "typescript": ("main.ts", "const n = 1;", "import { area } from './shapes';\nconst n = 1;",
                   "main.ts(1,22): error TS2307: Cannot find module './shapes' or its corresponding type declarations."),
    # javac's missing symbol: the source echo under the error line is skipped, the name is in its "symbol:" detail
    "java": ("Main.java", "int n = 0;", "int n = shapes.area(1);",
             "Main.java:3: error: cannot find symbol\n        int n = shapes.area(1);\n                ^\n"
             "  symbol:   variable shapes\n  location: class Main"),
    "c": ("main.c", "int main(void) {", '#include "shapes.h"\nint main(void) {',
          "main.c:1:10: fatal error: shapes.h: No such file or directory"),
}


@pytest.mark.parametrize("lang", list(LANGS))
def test_fact_six_languages(lang):
    """13: the same session shape with each language's message: the one rule gives the same token."""
    path, old, new, line = LANGS[lang]
    c = Convo("Use the area function.").step(edit("/w/" + path, old, new)).step(bash("build", line + "\n", True))
    got = gate(c.body())
    assert got["fact"] == {"token": "shapes", "path": "/w/" + path}, got["fact"]
    assert got["fact_notes"] == [[4, 0, fact("shapes", "/w/" + path)]]


def test_fact_movefn_literal():
    """14: the prompt (TASKS:1274) and a read docstring hold the token; the fact still names "dates", and a failed
    Read of dates.py (no presence) changes nothing."""
    got = gate(movefn().body())
    assert got["fact"] == {"token": "dates", "path": "/w/schedule.py"} and got["failing"] == 0
    missing = Convo(MOVEFN).step(read("/w/schedule.py", SCHEDULE)).step(MOVE_EDIT).step(
        read("/w/dates.py", "File does not exist.", True)).step(IMPORT)
    assert gate(missing.body())["fact"]["token"] == "dates"
    assert gate(movefn().body())["fact_notes"] == [[6, 0, fact("dates", "/w/schedule.py")]]


def test_fact_negatives():
    """15: no fact when the token is in an old_string, when a successful edit or read used a path holding it, when it
    is on no error line, or when no run failed; a keyword on a traceback source line ("from") is never picked."""
    removed = Convo(MOVEFN).step(MOVE_EDIT).step(edit("/w/report.py", "from dates import x", "")).step(IMPORT)
    assert gate(removed.body())["fact"] is None
    written = Convo(MOVEFN).step(MOVE_EDIT).step(("Write", {"file_path": "/w/dates.py", "content": "x = 1\n"}, "ok", False))
    assert gate(written.step(IMPORT).body())["fact"] is None
    was_read = Convo(MOVEFN).step(MOVE_EDIT).step(read("/w/dates.py", "x = 1\n")).step(IMPORT)
    assert gate(was_read.body())["fact"] is None
    source_only = Convo(MOVEFN).step(MOVE_EDIT).step(
        bash("python3 t.py", "  File \"t.py\", line 1\n    from dates import parse_date\nKeyError: 'k'", True))
    assert gate(source_only.body())["fact"] is None
    clean = Convo(MOVEFN).step(MOVE_EDIT).step(bash("python3 -c 'import schedule'", TRACE))
    got = gate(clean.body())
    assert got["fact"] is None and got["fact_notes"] == []
    assert gate(movefn().body())["fact"]["token"] not in ("from", "import")


def test_fact_echoed_source_and_prose():
    """15 (T0 negatives, 2026-11-22): a traceback that echoes `raise ValueError("invalid string")`, whether the edit
    added it or a read showed it, and a message whose prose holds a word the edit added, name nothing."""
    raise_line = 'raise ValueError("invalid string")'
    trace = ('Traceback (most recent call last):\n  File "/w/p.py", line 3, in <module>\n    ' + raise_line +
             "\nValueError: invalid string")
    added = Convo("Reject bad input.").step(edit("/w/p.py", "pass", raise_line)).step(bash("python3 p.py", trace, True))
    assert gate(added.body())["fact"] is None and gate(added.body())["fact_notes"] == []
    read_first = Convo("Reject bad input.").step(read("/w/p.py", "def f(s):\n    " + raise_line + "\n")).step(
        edit("/w/q.py", "x = 0", "invalid = string = 1")).step(bash("python3 p.py", trace, True))
    assert gate(read_first.body())["fact"] is None
    prose = Convo("Fix it.").step(edit("/w/a.py", "x = 0", "a = [1 2]")).step(
        bash("python3 a.py", '  File "/w/a.py", line 1\nSyntaxError: invalid syntax. Perhaps you forgot a comma?', True))
    assert gate(prose.body())["fact"] is None


def test_fact_quoted_value_is_no_name():
    """15 (T0 run 2): a quoted span with a character no name or path holds is the input echoed back
    ("Invalid path: 'a.b[1].c'"), and a one-character token is never a name."""
    out = 'Traceback (most recent call last):\n  File "/w/p.py", line 9, in get_path\nValueError: Invalid path: \'a.b[1].c\''
    c = Convo("Implement get_path in p.py.").step(edit("/w/p.py", "pass", "a = b = c = 1\nparts = path.split('.')")).step(
        bash("python3 t.py", out, True))
    assert gate(c.body())["fact"] is None
    short = Convo("Fix it.").step(edit("/w/p.py", "pass", "x = 1")).step(bash("python3 t.py", "NameError: name 'x' is not defined", True))
    assert gate(short.body())["fact"] is None


def test_fact_prefix_stable():
    """16: the note on a result is the same in every later request, across a new user turn: the prompt of request k
    is a byte prefix of request k + 1's."""
    c = Convo(MOVEFN).step(read("/w/schedule.py", SCHEDULE)).step(MOVE_EDIT).step(IMPORT)
    bodies = [c.body()]
    for x in (bash("ls", "schedule.py\n"), IMPORT, bash("cat dates.py", "cat: dates.py: No such file or directory", True)):
        c.step(x)
        bodies.append(c.body())
    c.user("Also keep utils.py importable.")
    c.step(IMPORT)
    bodies.append(c.body())
    got = renders(bodies, end_gate="on")
    notes = [g["fact_notes"] for g in got]
    for k in range(len(got) - 1):
        assert notes[k + 1][:len(notes[k])] == notes[k], k
        assert got[k]["text"].endswith(GEN)
        assert got[k + 1]["text"].startswith(got[k]["text"][:-len(GEN)]), k
    assert len(notes[-1]) >= 3 and all(n[2] == fact("dates", "/w/schedule.py") for n in notes[-1])
    plain = renders([with_notes(b, g["fact_notes"]) for b, g in zip(bodies, got, strict=True)])
    assert [p["text"] for p in plain] == [g["text"] for g in got]


def _e2e1() -> Any:
    spec = importlib.util.spec_from_file_location("e2e1", ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_text_bounded_verbatim_task_blind():
    """17: {out} is at most out_max bytes and each kept line is a substring of the output; the parsed-back {out} of a
    3 kB output hashes as clip(out), so `quoted` matches; markers parse back to (T, n, B, k); the fixed text passes
    the rig's task-name check and is ASCII; U holds the new-file sentence."""
    # the slots hold made-up words only (zq, zz): any hit of the check below is the fixed text's
    out = "zq zz:\n" + "".join(f"  zq {i:03d} zz_{i}()\n" for i in range(200)) + "ZzError: zq zz"
    assert len(out) > 3000
    c = Convo("Zq zz.").step(edit("/w/zz.zq", "a", "zq = 1")).step(bash("zq zz", out, True))
    got = gate(c.body(), budget=2, repeats=2)
    text = got["text_repeat"]
    shown = text.split("$ zq zz\n", 1)[1].split("\nFiles changed by edit calls in this session: ", 1)[0]
    assert len(shown.encode()) <= 1200 and shown.endswith("ZzError: zq zz")
    for line in shown.split("\n"):
        assert re.fullmatch(r"\[\.\.\. \d+ lines \.\.\.\]", line) or line in out, line
    assert hashlib.sha256(shown.encode()).hexdigest() == got["failing_hash"]
    after = gate(copy.deepcopy(c).step(bash("ls", ""), text=text).body(), budget=2)
    assert after["quoted"] == [got["failing_hash"]] and after["markers"] == [["repeat", 1, 2, 0, 5]]
    u = gate(c.body(), [(1, "Every zq raises ZzError.")])["text_stop"]
    assert u.startswith(umark(1, "Every zq raises ZzError.")) and u.endswith(NEW_FILE)
    assert "and one whose required result is the error it states" in u
    n = gate(Convo("Zq zz.").step(bash("zq zz", "ZzError: zq", True)).body(), [(1, "Every zq.")], repeats=3)["text_repeat"]
    assert n.startswith(f"[Carthage end check: repeat 1/1, R1] {FIRST_N} 3 times")
    texts = {"U": u, "F": text, "N": n}
    for t in texts.values():
        assert t.isascii()
    e2e1 = _e2e1()
    for name, load in e2e1.task_sets().items():  # a held-out word is never printed: its hits are counted only
        hits = e2e1.name_hits(texts, e2e1.set_words(name, load()))
        if hits:  # pytest.fail, not assert: the assertion rewriter would print the list
            pytest.fail(f"{name}: {len(hits)} hits" if name == "heldout" else f"{name}: {hits}", pytrace=False)


def _shuffled(v: Any, rng: random.Random) -> Any:
    if isinstance(v, dict):
        keys = list(v)
        rng.shuffle(keys)
        return {k: _shuffled(v[k], rng) for k in keys}
    if isinstance(v, list):
        return [_shuffled(x, rng) for x in v]
    return v


def test_deterministic():
    """18: 100 key orders of the same request give the same bytes."""
    c = movefn(bash("ls", "schedule.py\n")).step(("Bash", {"description": "d", "command": "make", "timeout": 5}, "E: x", True))
    rng = random.Random(7)
    bodies = [_shuffled(c.body(), rng) for _ in range(100)]
    got = gates(bodies, [(1, GETPATH_ROW)], repeats=2)
    assert all(g == got[0] for g in got)


def test_u_criterion():
    """19: two literals of the row, or one and its error name, meet it; one alone does not; a row with no literal is
    n/a. Read on the request after the U block, on the call bound to it."""
    def met(row: str, cmd: str) -> str:
        c = Convo().step(edit("/w/p.py", "a", "b")).step(bash(cmd, "None\n"), text=umark(1, row))
        return gate(c.body(), [(1, row)])["u_criterion"]

    assert met(GETPATH_ROW, "python3 -c \"print(get({}, 'a..b'), get({}, '[0]'))\"") == "yes"
    assert met(GETPATH_ROW, "python3 -c \"get({}, 'a..b')  # ValueError\"") == "yes"
    assert met(GETPATH_ROW, "python3 -c \"get({}, 'a..b')\"") == "no"
    assert met("Works for every list.", "python3 t.py") == "na"


def test_budget_per_trigger():
    """44: one stop block, then one repeat block, both allowed; a second of either is not."""
    rows = [(1, "Every key raises an error when missing.")]
    c = Convo().step(edit("/w/a.py", "a", "b")).step(bash("python3 t.py", "KeyError: 'k'", True))
    stop = gate(c.body(), rows)
    c.step(bash("python3 t.py 1", "ok\n"), text=stop["text_stop"])
    got = gate(c.body(), rows, repeats=2)
    assert got["choice_stop"]["kind"] == "none" and got["choice_repeat"]["kind"] == "failed"
    c.step(bash("ls", ""), text=got["text_repeat"])
    got = gate(c.body(), rows)
    assert got["choice_stop"]["kind"] == got["choice_repeat"]["kind"] == "none"
    assert [m[0] for m in got["markers"]] == ["stop", "repeat"]


def test_note_order_in_the_render():
    """41 (seam): on one result the D2 note, then the cycle's sentence, then the fact; "end_gate": "off" renders as
    no option at all."""
    c = Convo(MOVEFN).step(MOVE_EDIT)
    for _ in range(4):
        c.step(IMPORT)
    got = renders([c.body()], stagnation_note="on", stagnation_cycle="on", end_gate="on")[0]
    last = got["context"]["messages"][-1]["content"]
    assert last.index(NOTE) < last.index("[The last 2 answers") < last.index(fact("dates", "/w/schedule.py")), last
    plain = renders([c.body()])[0]
    assert renders([c.body()], end_gate="off")[0] == dict(plain, fact_notes=[])


# ================================================================ part B: the server (fake engine)

def test_off_byte_identical(tmp_path):
    """30: the flags absent, --end-gate off and --ledger off are the server without the gate and the list: the same answers and prompts for the
    target shapes (no note, the reminders and guard ends of before), and no end-gate family in /metrics. The suites
    of the rules it touches (pre-stop, stagnation, repeat, messages) run unchanged."""
    loop = ids(QWEN25, LOOP_CALL)
    seen = []
    for flags in ((), ("--end-gate", "off"), ("--ledger", "off"), ("--end-gate", "off", "--ledger", "off")):
        d = tmp_path / ("_".join(flags) or "absent")
        d.mkdir()
        with _Breaker(d, [loop], "--repeat-turn", "end", *flags, unedited="hold") as s:
            rows = []
            for pairs in range(5):
                for b in (winner_body(pairs), movefn_body(min(pairs, 1))):
                    j = s.ask(b)
                    rows.append((_plain(j["content"]), j["stop_reason"], prompt_of(j["usage"])))
            assert prompt_of(s.ask(movefn_body(0))["usage"]) == s.tokens(movefn_body(0))
            assert prompt_of(s.ask(winner_body(3))["usage"]) == s.tokens(with_text(winner_body(3), LATER_TEXT))
            text = metrics_text(s)
            assert "carthage_end_gate" not in text and "carthage_ledger" not in text
            seen.append(rows)
        assert "end gate" not in s.log.read_text() and "ledger" not in s.log.read_text()
    assert all(x == seen[0] for x in seen)
    assert seen[0][8] == ([{"type": "text", "text": hold_end_text(5)}], "end_turn", seen[0][8][2])


def test_refusals():
    """31: --end-gate on with --pre-stop-review not off, or --repeat-turn not end; values out of range; the gate's
    other flags without it; every flag on --help."""
    base = ("--model-dir", str(QWEN25), "--fake-engine", "x", "--insecure-local")
    cases = [(("--end-gate", "on", "--pre-stop-review", "call"), "--end-gate on needs --pre-stop-review off"),
             (("--end-gate", "on", "--repeat-turn", "count"), "--end-gate on needs --repeat-turn end"),
             (("--end-gate", "yes"), "must be off or on"), (("--end-gate", "on", "--end-gate-budget", "0"), "out of range"),
             (("--end-gate", "on", "--end-gate-out", "199"), "out of range"),
             (("--end-gate", "on", "--run-tools", ""), "none empty"),
             (("--end-gate-budget", "2"), "--end-gate-budget is for --end-gate on"),
             (("--run-tools", "Bash"), "--run-tools is for --end-gate on"),
             (("--ledger", "on"), "must be off or server"), (("--ledger-timeout", "5"), "is for --ledger server"),
             (("--ledger-memo", "8"), "is for --ledger server"), (("--ledger-helper", "x.py"), "is for --ledger server"),
             (("--ledger", "server", "--ledger-timeout", "0"), "out of range"),
             (("--ledger", "server", "--ledger-memo", "0"), "out of range")]
    for args, want in cases:
        r = _run_server(*args, *base)
        assert r.returncode == 2 and want in r.stderr, (args, r.stderr)
    out = _run_server("--help").stdout
    for flag in ("--end-gate", "--end-gate-budget", "--end-gate-out", "--run-tools", "--ledger", "--ledger-timeout",
                 "--ledger-memo", "--ledger-helper"):
        assert re.search(HELP_LINE.format(re.escape(flag)), out, re.MULTILINE), flag


def test_c1_facts_only_does_not_fire(tmp_path):
    """Under --ledger off the server has no requirement rows, so C1 never continues a stop (32-34 with rows: part C)."""
    done = ids(QWEN25, "The fix is in place.")
    with _Breaker(tmp_path, [done, ids(QWEN25, "second")], *GATE) as s:
        j = s.ask(edit_body(0))
        assert (j["stop_reason"], [x["text"] for x in j["content"]]) == ("end_turn", ["The fix is in place."]), j
        assert s.ask(loop_body(0))["content"][0]["text"] == "second"
        assert sum(gate_count(s, "stop", p, t) for p in ("failed", "universal", "noedit") for t in ("call", "end", "cut")) == 0


@pytest.mark.parametrize("streamed", [False, True])
def test_c2_noedit_spares_then_prefixes(tmp_path, streamed):
    """35 (and 40, 42): hold mode, no edit, winner's shape. Answers 1 to 4 are served as before (2 to 4 spared, their
    next requests reminded); answer 5, which the guard would end, is served whole (the gate's spare); the next
    answer starts with N quoting the failing probe, then the call, and that request has no tail reminder. After it
    the budget is spent: five identical answers later the guard ends the turn with the bytes it always had, nothing
    spared again. Each counter moves once."""
    loop, rest = ids(QWEN25, LOOP_CALL), ids(QWEN25, REST)
    with _Breaker(tmp_path, [loop] * 5 + [rest] + [loop] * 5, *GATE, unedited="hold") as s:
        def ask(b: dict[str, Any]) -> tuple[list[dict[str, Any]], str, int]:
            if streamed:
                content, stop, usage = s.stream(b)
            else:
                j = s.ask(b)
                content, stop, usage = j["content"], j["stop_reason"], j["usage"]
            return content, stop, prompt_of(usage)

        for pairs in range(5):
            content, stop, prompt = ask(winner_body(pairs))
            assert stop == "tool_use" and _plain(content) == [CALL_BLOCK], (pairs, content)
            want = None if pairs < 2 else UNEDITED_TEXT if pairs == 2 else LATER_TEXT
            b = winner_body(pairs)
            assert prompt == (s.tokens(with_text(b, want)) if want else s.tokens(b)), pairs
        assert s.metric("carthage_end_gate_spared_total") == 1 and s.metric("carthage_repeat_turn_ended_total") == 0
        b5 = winner_body(5)
        block = gate(b5, repeats=5)["text_repeat"]
        assert block.startswith(f"[Carthage end check: repeat 1/1] {FIRST_N} 5 times and no file has been changed")
        assert "A command executed in this session that ended with an error status" in block and "IndexError" in block
        assert block.endswith("Then: the file edit the request needs, not another look at the same output.")
        content, stop, prompt = ask(b5)
        assert stop == "tool_use" and [x["type"] for x in content] == ["text", "tool_use"], content
        assert content[0]["text"].strip() == block and _plain(content)[1] == CALL_BLOCK, content
        assert prompt == s.tokens(b5), "the gated request carries no tail reminder"
        assert gate_count(s, "repeat", "noedit", "call") == 1
        history = b5["messages"] + [{"role": "assistant", "content": content},
                                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": content[1]["id"],
                                                                  "content": LOOP_RESULT}]}]
        stops = []
        for k in range(5):
            b = _bare(messages=copy.deepcopy(history), max_tokens=256)
            for i in range(k):
                tid = f"toolu_after{i:018x}"
                b["messages"] += [{"role": "assistant", "content": [{"type": "tool_use", "id": tid, "name": "Bash",
                                                                     "input": LOOP_CMD}]},
                                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid,
                                                                "content": LOOP_RESULT}]}]
            content, stop, _ = ask(b)
            stops.append(stop)
        assert stops == ["tool_use"] * 4 + ["end_turn"], stops
        assert content == [{"type": "text", "text": hold_end_text(5)}], content
        assert s.metric("carthage_end_gate_spared_total") == 1 and gate_total(s) == 1
        assert s.metric("carthage_repeat_turn_ended_unedited_total") == 1
    log = s.log.read_text()
    assert log.count("end gate: the answer the repeat guard would end") == 1
    assert log.count("end gate: the answer starts with the noedit block") == 1


def test_c2_edited_failed_with_fact(tmp_path):
    """36: movefn's shape after an edit: the N1 note is on the failing import's result from the first request on;
    the second identical answer is spared; the next answer starts with F, which quotes the import and states the
    fact. N1 is counted once, by the request whose last user message holds it."""
    loop, rest = ids(QWEN25, LOOP_CALL), ids(QWEN25, REST)
    note = [[6, 0, fact("dates", "/w/schedule.py")]]
    with _Breaker(tmp_path, [loop, loop, rest], *GATE, unedited="hold") as s:
        j = s.ask(movefn_body(0))
        assert prompt_of(j["usage"]) == s.tokens(with_notes(movefn_body(0), note)) > s.tokens(movefn_body(0))
        assert s.metric("carthage_end_gate_fact_notes_total") == 1
        j = s.ask(movefn_body(1))
        assert j["stop_reason"] == "tool_use" and s.metric("carthage_end_gate_spared_total") == 1, j
        b2 = movefn_body(2)
        block = gate(b2, repeats=2)["text_repeat"]
        assert block.startswith(f"[Carthage end check: repeat 1/1] {FIRST_F}, and no later execution of the same command")
        assert "\n$ python3 -c 'import schedule'\n" in block and "Files changed by edit calls in this session: schedule.py." in block
        assert fact("dates", "/w/schedule.py") + "\nThen: one command that shows which is wrong" in block
        j = s.ask(b2)
        assert j["content"][0]["text"].strip() == block and _plain(j["content"])[1] == CALL_BLOCK, j
        assert prompt_of(j["usage"]) == s.tokens(with_notes(b2, note))
        assert gate_count(s, "repeat", "failed", "call") == 1 and s.metric("carthage_end_gate_fact_notes_total") == 1
        assert s.metric("carthage_repeat_turn_ended_total") == 0


def test_c2_edited_no_failing_ends_as_today(tmp_path):
    """37: after an edit with no failing run there is nothing to quote: the second identical answer ends the turn
    with G532's text, nothing spared."""
    with _Breaker(tmp_path, [ids(QWEN25, LOOP_CALL)], *GATE, unedited="hold") as s:
        stops = [s.ask(edit_body(p)) for p in range(2)]
        assert [j["stop_reason"] for j in stops] == ["tool_use", "end_turn"]
        assert stops[1]["content"] == [{"type": "text", "text": REPEAT_END_TEXT}]
        assert s.metric("carthage_end_gate_spared_total") == 0 and gate_total(s) == 0


def test_prefix_is_byte_prefix():
    """38: the G707 pattern across the fed block: with the fact note and the F block in the history (as the client
    sends it back), the prompt of request k is a byte prefix of request k + 1's."""
    b2 = movefn_body(2)
    block = gate(b2, repeats=2)["text_repeat"]
    tid = "toolu_" + "g" * 24
    after = copy.deepcopy(b2)
    after["messages"] += [{"role": "assistant", "content": [{"type": "text", "text": block},
                                                            {"type": "tool_use", "id": tid, "name": "Bash", "input": LOOP_CMD}]},
                          {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid, "content": LOOP_RESULT}]}]
    bodies = [movefn_body(0), movefn_body(1), b2, after]
    got = renders(bodies, end_gate="on", stagnation_note="on")
    for k in range(len(got) - 1):
        assert got[k + 1]["text"].startswith(got[k]["text"][:-len(GEN)]), k
    assert block in got[-1]["text"]


@pytest.mark.parametrize("case", ["stop_in_block", "thinking", "no_room"])
def test_not_armed(tmp_path, case):
    """39: no spare and no block with a stop sequence inside the block, when the reply may start in a thinking block,
    or when the block and one token do not fit (the guard then ends as before)."""
    model, extra = QWEN25, ()
    if case == "thinking":
        model = QWEN3
    loop = ids(model, LOOP_CALL)
    with _Breaker(tmp_path, [loop] * 8, *GATE, *extra, unedited="hold", model=model) as s:
        stops = []
        for pairs in range(6):
            b = winner_body(pairs)
            if case == "stop_in_block":
                b["stop_sequences"] = ["The same reply"]
            if case == "no_room":
                b["max_tokens"] = len(loop) + 4
            j = s.ask(b)
            stops.append(j["stop_reason"])
            if j["stop_reason"] == "end_turn":
                break
        if case == "no_room":  # spared at 5 (the block fits nowhere yet), not fed at 6: the guard ends it
            assert stops == ["tool_use"] * 5 + ["end_turn"] and gate_total(s) == 0, stops
        else:
            assert stops == ["tool_use"] * 4 + ["end_turn"] and s.metric("carthage_end_gate_spared_total") == 0, stops


def test_note_order_and_reminders(tmp_path):
    """41 (server): the prompt is the render with the D2 note, the cycle's sentence and the fact in that order; a
    request that carries no block keeps its reminders (test 35 checks the held requests)."""
    c = Convo(MOVEFN).step(MOVE_EDIT)
    for _ in range(4):
        c.step(IMPORT)
    b = c.body()
    noted, plain = renders([b], stagnation_note="on", stagnation_cycle="on", end_gate="on")[0], renders([b])[0]
    tools = [[m["content"] for m in r["context"]["messages"] if m["role"] == "tool"] for r in (plain, noted)]
    # the k-th result is block 0 of message 2 + 2k; its notes are what the noted render adds after "\n"
    notes = [[2 + 2 * k, 0, n[len(p) + 1:]] for k, (p, n) in enumerate(zip(*tools, strict=True)) if n != p]
    assert len(notes) == 4 and fact("dates", "/w/schedule.py") in notes[0][2]
    done = ids(QWEN25, "Done.")
    with _Breaker(tmp_path, [done], *GATE, "--stagnation-note", "on", "--stagnation-cycle", "on", unedited="hold") as s:
        got = s.ask(b)
        assert prompt_of(got["usage"]) == s.tokens(with_notes(b, notes))


@pytest.mark.parametrize("unedited", ["hold", "remind", "end"])
@pytest.mark.parametrize("edited", [False, True])
@pytest.mark.parametrize("remind", [False, True])
def test_end_at_shared(tmp_path, unedited, edited, remind):
    """43: end_at_of() is the old formula for every mode combination: the answer that ends the turn is the end_at-th
    identical one (feedable's shared form is pinned by tests/test_server_pre_stop.py, unchanged)."""
    n, h = 2, 5
    want = n + 1 if edited and remind else n if edited or unedited == "end" else h if unedited == "hold" else n + 1
    flags = ("--repeat-turn", "end") + (("--repeat-turn-edited", "remind") if remind else ())
    with _Breaker(tmp_path, [ids(QWEN25, LOOP_CALL)], *flags, unedited=unedited) as s:
        for p in range(want):
            j = s.ask(edit_body(p) if edited else loop_body(p))
            assert j["stop_reason"] == ("end_turn" if p + 1 == want else "tool_use"), (p, want, j)


def test_end_gate_counters_are_written_under_on(tmp_path):
    """42: under on every family is written, 0 before any event (a stable scrape schema); off writes none (test 30)."""
    with _Breaker(tmp_path, [ids(QWEN25, "Done.")], *GATE) as s:
        text = metrics_text(s)
    for name in ("carthage_end_gate_total{", "carthage_end_gate_spared_total ", "carthage_end_gate_fact_notes_total ",
                 "carthage_end_gate_open_at_end_total ", "carthage_end_gate_u_criterion_total{"):
        assert name in text, name
    assert text.count("carthage_end_gate_total{") == 18 and text.count("carthage_end_gate_u_criterion_total{") == 3


# ================================================================ part C: the list writer in the server (stage 1b)
# --ledger server runs tools/ledger_units.py as `python3 -I` (Pygments from the system site) and its prompt on the fake
# engine: one reply per engine run, the internal generation's included, in turn. The expected lists come from the
# module itself (one implementation): its units, records and listed on the same answer. G802: the list goes in the
# request (message 0) in the rig's own bytes, not on a tool result.

LEDGER = ("--ledger", "server")
NOTES_HEAD = "The behaviours required, all of them:"  # the rig's (e2e1.py NOTES_HEAD; test_list_in_the_request_*)
DONE = "The fix is in place."
TASK_T = "Fix total in t.py. It must return 0 for no rows."
FILE_T = 'def total(rows):\n    """The sum of the rows. Empty input returns 0."""\n    return 1\n'
FILE_U = 'def mean(rows):\n    """The mean of the rows. Any empty list raises ValueError."""\n    return 1\n'
ANSWER_T = ("UNIT U1 NONE\nUNIT U2 REQ total: returns 0 for no rows.\nUNIT U3 REQ total: returns the sum of the rows.\n"
            "UNIT U4 REQ total: empty input returns 0.")
ANSWER_U = "UNIT U5 REQ mean: returns the mean of the rows.\nUNIT U6 REQ mean: any empty list raises ValueError."
TASK_P = "Implement get_path in p.py."
FILE_P = ('def get_path(data, path):\n    """Look a value up.\n\n    Any other path raises ValueError, whatever data is.\n'
          '    """\n    return None\n')
ANSWER_P = "UNIT U1 NONE\nUNIT U2 NONE\nUNIT U3 REQ get_path: any other path raises ValueError, whatever data is."
ANSWER_P_PLAIN = "UNIT U1 NONE\nUNIT U2 NONE\nUNIT U3 REQ get_path: other paths raise ValueError."


def _lu() -> Any:
    spec = importlib.util.spec_from_file_location("ledger_units", ROOT / "tools/ledger_units.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def as_read(text: str) -> str:
    """A file as the client's Read shows it (the form tests/test_ledger_units.py READ_CAPTURED assumes; preflight P1)."""
    return "\n".join(f"{i:6}\t{ln}" for i, ln in enumerate(text.splitlines(), 1))


def list_lines(task: str, files: list[tuple[str, str]], answer: str, listed: int = 0) -> tuple[list[str], list[dict]]:
    """The lines the server's list holds for the units after the first `listed`, answered with `answer` once (every
    unit answered: no second ask), and those units."""
    lu = _lu()
    us = lu.units(task, files)[listed:lu.MAX_UNITS]
    kept, _, seen = lu.records(answer, us, task)
    assert {u["id"] for u in us} <= seen, "the fixture answers every unit (one generation)"
    return lu.listed(us, kept), us


def list_block(lines: list[str]) -> str:
    """What the rig appended to a task's prompt (e2e1.py task_notes / self_list): the head, then "1. line" per line."""
    return f"\n\n{NOTES_HEAD}\n" + "".join(f"{i}. {x}\n" for i, x in enumerate(lines, 1)).strip()


def with_list(b: dict[str, Any], lines: list[str]) -> dict[str, Any]:
    """The request whose plain render is the listed prompt: the block appended to message 0's request text (its last
    text block that is no <system-reminder>)."""
    c = copy.deepcopy(b)
    content = c["messages"][0]["content"]
    if isinstance(content, str):
        c["messages"][0]["content"] = content + list_block(lines)
        return c
    blk = [x for x in content if x.get("type") == "text" and not x["text"].startswith("<system-reminder>")][-1]
    blk["text"] += list_block(lines)
    return c


def _ledger_count(s: _Breaker) -> float:
    return s.metric("carthage_ledger_list_total")


def test_list_note_first_read(tmp_path):
    """26 (G802): the request's and the first read file's units give the list, appended to the request in message 0;
    a later read before the edit extends the same block, numbered on; after the edit, nothing new. Nothing rides on a
    tool result; count_tokens counts the client's conversation."""
    lines1, _ = list_lines(TASK_T, [("t.py", FILE_T)], ANSWER_T)
    lines2, new = list_lines(TASK_T, [("t.py", FILE_T), ("u.py", FILE_U)], ANSWER_U, listed=4)
    assert [u["id"] for u in new] == ["U5", "U6"] and lines1 and lines2
    c = Convo(TASK_T).step(read("/w/t.py", as_read(FILE_T)))
    replies = [ids(QWEN25, x) for x in (ANSWER_T, "Reading.", ANSWER_U, "Reading.", "Done.")]
    with _Breaker(tmp_path, replies, *LEDGER) as s:
        b1 = c.body()
        assert prompt_of(s.ask(b1)["usage"]) == s.tokens(with_list(b1, lines1)) > s.tokens(b1)
        assert _ledger_count(s) == 1
        c.step(read("/w/u.py", as_read(FILE_U)))
        b2 = c.body()
        assert prompt_of(s.ask(b2)["usage"]) == s.tokens(with_list(b2, lines1 + lines2))
        assert _ledger_count(s) == 2, "the first list is a memo hit"
        c.step(edit("/w/t.py", "return 1", "return sum(rows)")).step(read("/w/v.py", as_read(FILE_U)))
        b3 = c.body()
        assert prompt_of(s.ask(b3)["usage"]) == s.tokens(with_list(b3, lines1 + lines2))
        assert _ledger_count(s) == 2 and metric(s.url, "carthage_ledger_list_failed_total{") == 0


def test_list_note_prefix_stable_and_memo(tmp_path):
    """27: a request sent again makes no internal generation (memo); a new server (an empty memo) recomputes the same
    bytes; the list is a function of the history, so from the request where it is first written on, request k's
    prompt is request k + 1's prefix (both are the client's history with the same block in message 0)."""
    lines1, _ = list_lines(TASK_T, [("t.py", FILE_T)], ANSWER_T)
    b1 = Convo(TASK_T).step(read("/w/t.py", as_read(FILE_T))).body()
    seen = []
    for name in ("first", "second"):
        d = tmp_path / name
        d.mkdir()
        with _Breaker(d, [ids(QWEN25, x) for x in (ANSWER_T, "Reading.", "Reading.")], *LEDGER) as s:
            got = [prompt_of(s.ask(b1)["usage"]) for _ in range(2)]
            assert got == [s.tokens(with_list(b1, lines1))] * 2 and _ledger_count(s) == 1
            seen.append(got[0])
    assert seen[0] == seen[1]
    later = with_list(Convo(TASK_T).step(read("/w/t.py", as_read(FILE_T))).step(bash("ls", "t.py\n")).body(), lines1)
    a, b = renders([with_list(b1, lines1), later])
    assert b["text"].startswith(a["text"][:-len(GEN)])


def _fake_helper(tmp: Any, body: str) -> str:
    """A helper that passes --check and does `body` for every op."""
    p = tmp / "fake_helper.py"
    p.write_text("import sys, time\nif sys.argv[1:] == ['--check']:\n    sys.exit(0)\n" + body + "\n")
    return str(p)


@pytest.mark.parametrize("case", ["crash", "timeout", "no_line"])
def test_list_failure_served_plain(tmp_path, case):
    """28: a helper that fails or runs past --ledger-timeout, or an answer that keeps no line: no note, the failure
    counted by why, and the answer, its stop and its prompt are the --ledger off server's. (get_path's file: its units
    hold no literal, so an answer with no record keeps no line; both asks of the units go to the engine.)"""
    body = _p_convo().body()
    extra: tuple[str, ...] = ()
    replies = [ids(QWEN25, "Reading.")]
    why = {"crash": "exit", "timeout": "timeout", "no_line": "empty"}[case]
    if case == "crash":
        extra = ("--ledger-helper", _fake_helper(tmp_path, "sys.exit(3)"))
    elif case == "timeout":
        extra = ("--ledger-helper", _fake_helper(tmp_path, "time.sleep(30)"), "--ledger-timeout", "1")
    else:
        replies = [ids(QWEN25, x) for x in ("Nothing to list here.", "Nothing to list here.", "Reading.")]
    got = []
    for flags in ((*LEDGER, *extra), ("--ledger", "off")):
        d = tmp_path / flags[1]
        d.mkdir()
        with _Breaker(d, replies if flags[1] == "server" else [ids(QWEN25, "Reading.")], *flags) as s:
            j = s.ask(body)
            got.append((_plain(j["content"]), j["stop_reason"], prompt_of(j["usage"])))
            assert got[-1][2] == s.tokens(body)
            if flags[1] == "server":
                assert s.metric(f'carthage_ledger_list_failed_total{{why="{why}"}}') == 1
                assert ("ledger list not written" in s.log.read_text()) == (case != "no_line")
    assert got[0] == got[1]


def test_list_internal_body(tmp_path):
    """29: the internal generation is the rig's self_list body (RIG:2120: the model, max_tokens 2500, one user
    message with the extraction prompt; no tools), mapped as a /v1/messages request: the engine's prompt tokens are
    the request's plus that body's count."""
    lu = _lu()
    assert lu.SELF_LIST_MAX_TOKENS == 2500
    assert "constexpr int LIST_MAX_TOKENS = 2500;" in (ROOT / "native/server_main.cpp").read_text()
    us = lu.units(TASK_T, [("t.py", FILE_T)])[:lu.MAX_UNITS]
    rig = {"model": "claude-opus-5-5", "max_tokens": 2500,
           "messages": [{"role": "user", "content": lu.SELF_LIST_ASK % lu.shown(us)}]}
    b1 = Convo(TASK_T).step(read("/w/t.py", as_read(FILE_T))).body()
    with _Breaker(tmp_path, [ids(QWEN25, x) for x in (ANSWER_T, "Reading.")], *LEDGER) as s:
        own = prompt_of(s.ask(b1)["usage"])
        assert s.metric("carthage_prompt_tokens_total") == own + s.tokens(rig)


def _p_convo(*more: Call) -> Convo:
    c = Convo(TASK_P).step(read("/w/p.py", as_read(FILE_P)))
    for x in more:
        c.step(x)
    return c


@pytest.mark.parametrize("streamed", [False, True])
def test_c1_u_feeds_and_opens_call(tmp_path, streamed):
    """32: with the list's universal row, the model's stop after an edit is continued with U and the call opening;
    stream and non-stream give [model text, U block][tool_use], stop_reason tool_use, then=call."""
    lines, _ = list_lines(TASK_P, [("p.py", FILE_P)], ANSWER_P)
    assert lines == ["get_path: any other path raises ValueError, whatever data is."]
    b = _p_convo(edit("/w/p.py", "return None", "return data")).body()
    block = gate(b, [(1, lines[0])])["text_stop"]
    assert block.startswith(umark(1, lines[0]))
    with _Breaker(tmp_path, [ids(QWEN25, x) for x in (ANSWER_P, DONE, REST)], *GATE, *LEDGER) as s:
        if streamed:
            content, stop, _ = s.stream(b)
        else:
            j = s.ask(b)
            content, stop = j["content"], j["stop_reason"]
        assert stop == "tool_use" and [x["type"] for x in content] == ["text", "tool_use"], content
        assert content[0]["text"].strip() == DONE + "\n\n" + block and _plain(content)[1] == CALL_BLOCK, content
        assert gate_count(s, "stop", "universal", "call") == 1


@pytest.mark.parametrize("universal", [True, False])
def test_c1_never_failed(tmp_path, universal):
    """33: grep's shape (an exit-1 run after the edit) with a universal row gives U, never F; with no universal row,
    no block: the stop is served as it is."""
    answer = ANSWER_P if universal else ANSWER_P_PLAIN
    b = _p_convo(edit("/w/p.py", "return None", "return data"), bash("python3 find.py zz notes.txt", "Exit code 1", True)).body()
    replies = [ids(QWEN25, x) for x in ((answer, DONE, REST) if universal else (answer, DONE))]
    with _Breaker(tmp_path, replies, *GATE, *LEDGER) as s:
        j = s.ask(b)
        if universal:
            assert j["stop_reason"] == "tool_use" and gate_count(s, "stop", "universal", "call") == 1, j
        else:
            assert (j["stop_reason"], [x["text"] for x in j["content"]]) == ("end_turn", [DONE]), j
        assert sum(gate_count(s, "stop", "failed", t) for t in ("call", "end", "cut")) == 0
        assert gate_total(s) == (1 if universal else 0)


def test_c1_needs_edit(tmp_path):
    """34: with the list's universal row but no edit, the stop is served as it is (the list note is still written)."""
    b = _p_convo().body()
    lines, _ = list_lines(TASK_P, [("p.py", FILE_P)], ANSWER_P)
    with _Breaker(tmp_path, [ids(QWEN25, x) for x in (ANSWER_P, DONE)], *GATE, *LEDGER) as s:
        j = s.ask(b)
        assert (j["stop_reason"], [x["text"] for x in j["content"]]) == ("end_turn", [DONE]), j
        assert prompt_of(j["usage"]) == s.tokens(with_list(b, lines))
        assert gate_total(s) == 0


def test_ledger_refuses_a_helper_whose_check_fails(tmp_path):
    """31 (1b): --ledger server does not start when the helper's --check fails, and says which module and package."""
    p = tmp_path / "no_pygments.py"
    p.write_text("import sys\nprint(\"ledger_units --check: Pygments is missing (No module named 'pygments')\", "
                 "file=sys.stderr)\nsys.exit(1)\n")
    r = _run_server(*LEDGER, "--ledger-helper", str(p), "--model-dir", str(QWEN25), "--fake-engine", "x",
                    "--insecure-local")
    assert r.returncode == 2 and "pygments" in r.stderr and "python3-pygments" in r.stderr, r.stderr


# ---------------------------------------------------------------- the helper's process (review of stage 1b)

def test_helper_inherits_no_server_fd(tmp_path):
    """The helper holds only its three pipes: no listening or client socket, no engine file (closefrom 3)."""
    seen = tmp_path / "fds.json"
    body = ("import json, os\nfds = {}\nfor f in os.listdir('/proc/self/fd'):\n    try:\n"
            "        fds[f] = os.readlink('/proc/self/fd/' + f)\n    except OSError:\n        pass  # listdir's own\n"
            f"open({str(seen)!r}, 'w').write(json.dumps(fds))\nsys.exit(3)")
    with _Breaker(tmp_path, [ids(QWEN25, "Reading.")], *LEDGER, "--ledger-helper", _fake_helper(tmp_path, body)) as s:
        s.ask(_p_convo().body())
    import json
    fds = json.loads(seen.read_text())
    assert {int(f) for f in fds} <= {0, 1, 2}, fds


def test_failed_list_is_remembered(tmp_path):
    """A list that timed out is not tried again for the same history: the second request makes no helper call and
    waits no --ledger-timeout; the failure is counted once."""
    calls = tmp_path / "calls.txt"
    body = f"open({str(calls)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\ntime.sleep(30)"
    flags = (*LEDGER, "--ledger-helper", _fake_helper(tmp_path, body), "--ledger-timeout", "1")
    with _Breaker(tmp_path, [ids(QWEN25, "Reading.")], *flags) as s:
        b = _p_convo().body()
        s.ask(b)
        assert calls.read_text().splitlines() == ["units"]
        import time
        t = time.monotonic()
        s.ask(b)
        assert time.monotonic() - t < 1.0 and calls.read_text().splitlines() == ["units"]
        assert s.metric('carthage_ledger_list_failed_total{why="timeout"}') == 1
    assert "timeout, remembered" in s.log.read_text()


def test_helper_that_closes_its_pipes_and_runs_on_is_killed(tmp_path):
    """A child that closes stdout and stderr and keeps running is killed at the deadline, never waited on."""
    body = "import os\nos.close(1)\nos.close(2)\ntime.sleep(30)"
    flags = (*LEDGER, "--ledger-helper", _fake_helper(tmp_path, body), "--ledger-timeout", "1")
    with _Breaker(tmp_path, [ids(QWEN25, "Reading.")], *flags) as s:
        import time
        t = time.monotonic()
        j = s.ask(_p_convo().body())
        assert time.monotonic() - t < 10 and j["stop_reason"] == "end_turn", j
        assert s.metric('carthage_ledger_list_failed_total{why="timeout"}') == 1


def _base_rows(s: _Breaker) -> list[Any]:
    rows: list[Any] = []
    for pairs in range(5):
        for b in (winner_body(pairs), movefn_body(min(pairs, 1)), edit_body(min(pairs, 1))):
            j = s.ask(b)
            rows.append((_plain(j["content"]), j["stop_reason"], prompt_of(j["usage"]), s.tokens(b)))
    text = [ln for ln in metrics_text(s).splitlines() if not ln.startswith("carthage_ttft_seconds")]  # timings
    return rows + text


def test_off_equals_the_base_server(tmp_path, monkeypatch):
    """30 against the base: with CARTHAGE_BASE_SERVER set to a carthage-server built from 8c089a31, the same fake-engine
    requests give the same answers, prompts, counts and /metrics (its timings aside) on it and on this build with
    every new flag absent. Skipped without the variable (this test builds nothing)."""
    import os
    from pathlib import Path

    import test_server_messages as tsm
    base = os.environ.get("CARTHAGE_BASE_SERVER")
    if not base:
        pytest.skip("CARTHAGE_BASE_SERVER is not set (a carthage-server built from 8c089a31)")
    assert Path(base).is_file(), base
    got = []
    for name, binary in (("base", Path(base)), ("this", tsm.SERVER)):
        d = tmp_path / name
        d.mkdir()
        monkeypatch.setattr(tsm, "SERVER", binary)
        with _Breaker(d, [ids(QWEN25, LOOP_CALL)], "--repeat-turn", "end", unedited="hold") as s:
            got.append(_base_rows(s))
    assert got[0] == got[1]


# ---------------------------------------------------------------- the second review of stage 1 (M1-M3, L4)

def test_a_cancelled_list_generation_is_not_remembered(tmp_path):
    """M1: an internal generation that fails for a transient cause (here the client hangs up while it runs) is not
    remembered: the request sent again writes the list."""
    import time

    import httpx
    from test_server_messages import PATH, headers
    lines1, _ = list_lines(TASK_T, [("t.py", FILE_T)], ANSWER_T)
    b1 = Convo(TASK_T).step(read("/w/t.py", as_read(FILE_T))).body()
    with _Breaker(tmp_path, [ids(QWEN25, ANSWER_T)], *LEDGER, "--fake-delay-ms", "60") as s:
        with pytest.raises(httpx.TimeoutException):
            httpx.post(s.url + PATH, json=dict(b1, stream=False), headers=headers(), timeout=1)
        for _ in range(100):  # the cancelled job ends at its next token
            if s.metric('carthage_ledger_list_failed_total{why="generate"}') == 1:
                break
            time.sleep(0.1)
        assert s.metric('carthage_ledger_list_failed_total{why="generate"}') == 1
        j = s.ask(b1)
        assert prompt_of(j["usage"]) == s.tokens(with_list(b1, lines1))
        assert _ledger_count(s) == 1


LOCATIONS = ["main.c:3:5: error: unknown type name 'shapes_t'", "./main.go:5:2: cannot find package \"shapes\" in any of:",
             "src/a.ts(3,22): error TS2307: Cannot find module './shapes'",
             "tests/test_x.py:12: error: Cannot find implementation or library stub for module named 'shapes'"]


@pytest.mark.parametrize("k", range(len(LOCATIONS)))
def test_fact_location_prefixes_are_no_names(k):
    """M2: a location prefix (file:line:col, file(line,col)) names no token; a file-like field gives its stem. The
    edit added the location's own names too, so a prefix that leaked would win the tie-break (longer, as rare)."""
    line = LOCATIONS[k]
    added = "main = test_x = tests = src = 1\nimport shapes\nshapes_t = 2\n"
    c = Convo("Use the shapes.").step(edit("/w/lib.zz", "pass", added)).step(bash("build", line + "\n", True))
    want = "shapes_t" if k == 0 else "shapes"
    assert gate(c.body())["fact"] == {"token": want, "path": "/w/lib.zz"}
    gcc = Convo("Use the shapes.").step(edit("/w/lib.zz", "pass", '#include "shapes.h"\nint main_c = 1;')).step(
        bash("cc main.c", "main.c:1:10: fatal error: shapes.h: No such file or directory\n", True))
    assert gate(gcc.body())["fact"]["token"] == "shapes"


def test_fact_source_frame_with_a_gutter_is_an_echo():
    """M3: gcc and clang show the source line under the error behind a gutter ("    5 |     ..."): it is the
    edit's own text, so it names nothing."""
    out = ("main.c:5:10: error: 'x' undeclared (first use in this function)\n"
           '    5 |     log_line("Result");\n      |          ^\n')
    c = Convo("Fix it.").step(edit("/w/main.c", "int y;", 'log_line("Result");')).step(bash("cc main.c", out, True))
    assert gate(c.body())["fact"] is None


def test_fact_examines_the_clipped_output():
    """L4: the rule reads clip(out) only, so its cost is linear in out_max: a name on the output's last line is
    found under 2 MB of noise, one only in the middle is not."""
    noise = "".join(f"zq {i}\n" for i in range(200000))
    tail = Convo(MOVEFN).step(MOVE_EDIT).step(bash("python3 t.py", noise + "ModuleNotFoundError: No module named 'dates'", True))
    assert gate(tail.body())["fact"]["token"] == "dates"
    mid = Convo(MOVEFN).step(MOVE_EDIT).step(
        bash("python3 t.py", noise + "ModuleNotFoundError: No module named 'dates'\n" + noise + "done", True))
    assert gate(mid.body())["fact"] is None


# ---------------------------------------------------------------- G802: the list in the request, the rig's bytes

T2_UNITS = ROOT / "research/n5/results/n37/t2_units"  # the G790 row: the rig's recorded answers and lists


def _e2e2_task(name: str) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("e2e2_tasks", ROOT / "research/n5/results/claude_backend/e2e1/e2e2_tasks.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return next(t for t in mod.TASKS if t["name"] == name)


@pytest.mark.parametrize("name", ["paginate", "version"])
def test_list_in_the_request_has_the_rig_bytes(tmp_path, name):
    """G802: on a recorded task of the rig's list row (t2_units: its answers in gen.json, its lists in notes/), the
    session that reads the task's files gets, from that request on, the prompt the rig sent: message 0 is the prompt
    with "\n\n" + NOTES_HEAD + "\n" + the list, byte for byte (the stderr line's sha256 is the block's), and nothing
    else changes (no note on a tool result). The next request keeps it (a prefix of its prompt; the memo, no
    generation)."""
    import json
    assert NOTES_HEAD == _e2e1().NOTES_HEAD
    t, g = _e2e2_task(name), json.loads((T2_UNITS / "gen.json").read_text())[name]
    block = f"\n\n{NOTES_HEAD}\n" + (T2_UNITS / "notes" / f"{name}.txt").read_text().strip()
    assert block == list_block(g["lines"])
    c = Convo(t["prompt"]).step(*[read("/tmp/w/" + n, as_read(x)) for n, x in t["files"].items()])
    b1 = c.body()
    rig1 = copy.deepcopy(b1)
    rig1["messages"][0]["content"][0]["text"] = t["prompt"] + block  # what task_notes sent (e2e1.py)
    replies = [ids(QWEN25, x) for x in [*g["texts"], "Reading.", "Reading."]]
    with _Breaker(tmp_path, replies, *LEDGER) as s:
        assert prompt_of(s.ask(b1)["usage"]) == s.tokens(rig1) > s.tokens(b1)
        c.step(bash("ls", "x\n"))
        b2 = c.body()
        rig2 = copy.deepcopy(b2)
        rig2["messages"][0]["content"][0]["text"] = t["prompt"] + block
        assert prompt_of(s.ask(b2)["usage"]) == s.tokens(rig2) and _ledger_count(s) == 1
    log = s.log.read_text()
    sha = hashlib.sha256(block.encode()).hexdigest()
    want = f"ledger list placed in message 0 block 0: {len(g['lines'])} rows, sha256 {sha}"
    assert log.count(want) == 2, log[-2000:]
    a, b = renders([rig1, rig2])
    assert b["text"].startswith(a["text"][:-len(GEN)])


def test_a_list_with_no_request_text_is_dropped(tmp_path):
    """G802 review M2: when message 0 holds only <system-reminder> blocks there is no request text to carry the list:
    it is not placed, its rows are dropped (the gate never asks for what the model was not shown: a universal row
    and an edit, yet the stop is served as it is) and one line says so."""
    c = Convo("<system-reminder>Context only.</system-reminder>").step(read("/w/p.py", as_read(FILE_P))).step(
        edit("/w/p.py", "return None", "return data"))
    b = c.body()
    with _Breaker(tmp_path, [ids(QWEN25, x) for x in (ANSWER_P, DONE)], *GATE, *LEDGER) as s:
        j = s.ask(b)
        assert (j["stop_reason"], [x["text"] for x in j["content"]]) == ("end_turn", [DONE]), j
        assert prompt_of(j["usage"]) == s.tokens(b) and _ledger_count(s) == 1 and gate_total(s) == 0
    log = s.log.read_text()
    assert "ledger list not placed (no text block): 1 rows dropped" in log and "ledger list placed in" not in log
