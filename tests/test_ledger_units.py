"""tools/ledger_units.py, the requirement-list writer as one shared module (end-gate spec stage 1b, section 2.4;
tests 20-25): the unit splitter and record filter G790 measured, moved out of the E2E rig byte for byte, and the JSON CLI the server
runs. CPU only: no server, no engine.

Test 20 compares against a fixture frozen from the rig at 8c089a31, before the move:

    python3 tests/test_ledger_units.py --freeze      # writes tests/fixtures/ledger_units_8c089a31.json
"""
import ast
import builtins
import functools
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "tools/ledger_units.py"
RIG = ROOT / "research/n5/results/claude_backend/e2e1/e2e1.py"
FROZEN_AT = "8c089a31"
FIXTURE = ROOT / f"tests/fixtures/ledger_units_{FROZEN_AT}.json"
GEN = ROOT / "research/n5/results/n37/t2_units/gen.json"  # the recorded answers of the measured row (G790)
# The helper as carthage-server runs it (--ledger server): the PATH's python3, isolated (-I: no PYTHON* variables, no
# user site, no script directory); Pygments comes from the system site (python3-pygments).
HELPER = ["python3", "-I", str(CLI)]
MOVED = ("sentences", "passages", "records", "listed", "shown")
CONSTANTS = ("SELF_LIST_ASK", "LEAD", "TAIL", "END", "ITEM", "REC", "FAULT", "LITERAL", "FACT", "MAX_UNITS",
             "SELF_LIST_MAX_TOKENS")


def _load(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


lu = _load("ledger_units", CLI)


def _helper(op: str, data, timeout: float = 60) -> subprocess.CompletedProcess:
    raw = data if isinstance(data, bytes) else json.dumps(data).encode()
    return subprocess.run([*HELPER, op], input=raw, capture_output=True, timeout=timeout, check=False)


def _ok(op: str, data) -> dict:
    p = _helper(op, data)
    assert p.returncode == 0, p.stderr.decode()
    return json.loads(p.stdout)


def _as_read(text: str) -> str:
    """A file as the client's Read shows it (the form READ_CAPTURED assumes)."""
    return "\n".join(f"{i:6}\t{ln}" for i, ln in enumerate(text.splitlines(), 1))


def _plain(x):
    """Tuples and sets as the JSON fixture holds them."""
    return json.loads(json.dumps(x))


@functools.cache
def _rig() -> types.ModuleType:
    return _load("e2e1_lu", RIG)


def _tasks() -> dict:
    """The 32 development tasks, as the rig loads them."""
    return {t["name"]: t for t in _rig().SUITES["e2e2"]().TASKS}


def _history(m, tasks: dict, gen: dict) -> dict:
    """What `m` (the rig at FROZEN_AT, or the module through the rig's thin units()) gives on each task: its units, the
    first MAX_UNITS shown, the recorded answers filtered as self_list filters them, and the list."""
    out = {}
    for n, t in tasks.items():
        us = m.units(t)
        part = us32 = us[:32]
        kept: list = []
        seen: set = set()
        recs = []
        for text in gen[n]["texts"]:  # as self_list asks: all, then the units left unanswered
            k, a, s = m.records(text, part, t["prompt"])
            recs.append([k, a, sorted(s)])
            kept += k
            seen |= s
            part = [u for u in us32 if u["id"] not in seen]
        out[n] = {"prompt_sha256": hashlib.sha256(t["prompt"].encode()).hexdigest(), "units": us,
                  "shown": m.shown(us32), "records": recs, "listed": m.listed(us32, kept)}
    return _plain(out)


def _rig_at_frozen() -> types.ModuleType:
    """e2e1.py as committed at FROZEN_AT, executed as if it were the file in place (it loads its task sets beside it)."""
    src = subprocess.run(["git", "-C", str(ROOT), "show", f"{FROZEN_AT}:{RIG.relative_to(ROOT)}"],
                         capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("e2e1_frozen")
    mod.__file__ = str(RIG)
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src, str(RIG), "exec"), mod.__dict__)
    finally:
        del sys.modules[mod.__name__]
    return mod


def freeze() -> None:
    old = _rig_at_frozen()
    tasks = {t["name"]: t for t in old.SUITES["e2e2"]().TASKS}
    FIXTURE.write_text(json.dumps(_history(old, tasks, json.loads(GEN.read_text())), indent=1, sort_keys=True) + "\n")
    print(f"wrote {FIXTURE.relative_to(ROOT)}: {len(tasks)} tasks")


# ---------------------------------------------------------------- 20-21: one implementation, the measured one


def test_module_matches_rig_history():
    """20: on the 32 development tasks, the module (through the rig's thin units()) gives what the rig's own functions
    gave at 8c089a31: units, shown, the recorded answers' records, and the list."""
    want = json.loads(FIXTURE.read_text())  # missing: run this file with --freeze on the tree at 8c089a31's rig
    tasks = _tasks()
    assert len(tasks) == 32 and set(want) == set(tasks)
    rig = types.SimpleNamespace(units=lambda t: lu.units(t["prompt"], t["files"].items()), shown=lu.shown,
                                records=lu.records, listed=lu.listed)
    got = _history(rig, tasks, json.loads(GEN.read_text()))
    for n in tasks:
        assert got[n] == want[n], n


def test_rig_has_no_copy():
    """21: e2e1.py defines none of the moved functions or patterns; the names it uses are the module's."""
    src = RIG.read_text()
    tree = ast.parse(src)
    defined = {x.name for x in ast.walk(tree) if isinstance(x, ast.FunctionDef)}
    assert not defined & set(MOVED)
    for x in ast.walk(tree):  # a moved constant is only ever bound to the module's attribute
        if isinstance(x, ast.Assign) and any(isinstance(t, ast.Name) and t.id in CONSTANTS for t in x.targets):
            assert isinstance(x.value, ast.Attribute), ast.unparse(x)
    assert "Extract required behavior from the source units." not in src
    rig = _rig()
    for name in MOVED:
        assert getattr(rig, name).__code__.co_filename == str(CLI), name
    for name in CONSTANTS:
        assert getattr(rig, name) == getattr(lu, name), name
    assert rig.MAX_UNITS == 32 and rig.SELF_LIST_MAX_TOKENS == 2500
    task = {"prompt": "Fix f. It must return 2.", "files": {"t/a.py": '"""A doc. Raises ValueError."""\n'}}
    assert rig.units(task) == lu.units(task["prompt"], task["files"].items())
    assert rig.units(task)[-1] == {"kind": "t/a.py", "ctx": "", "text": "Raises ValueError.", "id": "U4"}


# ---------------------------------------------------------------- 22-23: the CLI the server runs

SRC_PY = 'def f(n):\n    """Return n + 1. A negative n raises ValueError."""\n    return 1\n'


def test_cli_ops_roundtrip():
    """22: units, ask, filter and listed over stdin/stdout give the library's results."""
    request = "Fix f in a.py. It must pass for 3 rows."
    files = [{"path": "/w/repo/src/a.py", "text": _as_read(SRC_PY)}]
    want_us = lu.units(request, [("a.py", SRC_PY)])
    got = _ok("units", {"request": request, "files": files})
    assert got == {"units": [{k: u[k] for k in ("id", "kind", "ctx", "text")} for u in want_us], "cut": 0}
    assert [u["kind"] for u in got["units"]] == ["request", "request", "a.py", "a.py"]  # the path's basename
    us = got["units"]
    assert _ok("ask", {"units": us}) == {"prompt": lu.SELF_LIST_ASK % lu.shown(us)}
    answer = "noise\nUNIT U1 NONE\nUNIT U3 REQ f: returns n + 1.\nUNIT U4 REQ f: a negative n raises KeyError.\nUNIT U2 REQ f: 3 rows."
    kept, aside, seen = lu.records(answer, us, request)
    got = _ok("filter", {"units": us, "text": answer, "request": request})
    assert got == {"kept": _plain(kept), "seen": sorted(seen), "aside": len(aside)}
    assert got["kept"] == [["U3", "f: returns n + 1."], ["U2", "f: 3 rows."]] and got["aside"] == 2
    assert _ok("listed", {"units": us, "kept": got["kept"]}) == {"lines": lu.listed(us, kept)}
    # the cap: units past MAX_UNITS are not returned and are counted
    many = "".join(f"# Rule {chr(97 + i % 26)}{chr(97 + i // 26)} holds.\n#\n" for i in range(40)) + "x = 0\n"
    got = _ok("units", {"request": "Fix it.", "files": [{"path": "b.py", "text": _as_read(many)}]})
    assert (len(got["units"]), got["cut"]) == (32, 9) and got["units"][-1]["id"] == "U32"


def test_cli_check_needs_pygments(monkeypatch, capsys):
    """22: --check passes here, and fails with a message when Pygments cannot be imported (simulated)."""
    p = subprocess.run([*HELPER, "--check"], capture_output=True, timeout=60, check=False)
    assert p.returncode == 0, p.stderr.decode()
    real = builtins.__import__

    def no_pygments(name, *a, **k):
        if name.split(".")[0] == "pygments":
            raise ImportError(f"No module named {name!r}")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pygments)
    assert lu.main(["--check"]) == 1
    assert "Pygments" in capsys.readouterr().err


def test_cli_timeout_and_bad_input(monkeypatch, capsys):
    """23: bad input exits non-zero with one message on stderr, never hangs (each call is bounded by `timeout`)."""
    bad = [("units", b"{"), ("units", b""), ("units", b"\xff\xfe"), ("units", b"[]"),
           ("units", json.dumps({"request": 3, "files": []}).encode()),
           ("units", json.dumps({"request": "x", "files": [{"path": "a.py"}]}).encode()),
           ("ask", json.dumps({"units": [{"id": "U1"}]}).encode()),
           ("filter", json.dumps({"units": [], "text": 1, "request": ""}).encode()),
           ("listed", json.dumps({"units": [], "kept": [["U1"]]}).encode()),
           ("nosuch", b"{}")]
    for op, raw in bad:
        p = _helper(op, raw, timeout=30)
        assert p.returncode != 0 and p.stdout == b"" and p.stderr.strip(), (op, raw)
        assert p.stderr.decode().startswith("ledger_units"), (op, raw, p.stderr)
    assert subprocess.run(HELPER, capture_output=True, timeout=30, check=False).returncode != 0  # no op
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"{")))
    assert lu.main(["units"]) == 2 and capsys.readouterr().out == ""


# ---------------------------------------------------------------- 24-25: what the server hands the helper


def test_request_units_skip_reminders():
    """24: message t0's content: its <system-reminder> text blocks give no units, the others are joined with "\\n"."""
    content = [{"type": "text", "text": "<system-reminder>Today is Monday. Use the tools.</system-reminder>"},
               {"type": "text", "text": "Fix f in a.py. Keep the order."},
               {"type": "image", "source": {}},
               {"type": "text", "text": "Negative n raises ValueError."},
               {"type": "text", "text": "<system-reminder>\nAs you answer. Be brief.\n</system-reminder>"}]
    assert lu.request_text(content) == "Fix f in a.py. Keep the order.\nNegative n raises ValueError."
    assert lu.request_text("Plain text. Two.") == "Plain text. Two."
    got = _ok("units", {"request": content, "files": []})
    assert [u["text"] for u in got["units"]] == ["Fix f in a.py.", "Keep the order.", "Negative n raises ValueError."]
    assert "Monday" not in json.dumps(got) and "brief" not in json.dumps(got)
    us = got["units"]  # filter checks facts against the same request text
    assert _ok("filter", {"units": us, "text": "UNIT U3 REQ f: raises ValueError.", "request": content})["kept"] == [
        ["U3", "f: raises ValueError."]]


# The client's Read result. ASSUMED form (spec section 2.4, [from memory, unverified]): `cat -n` numbering, the number
# right-aligned in 6 columns then a tab, and a trailing <system-reminder>. Preflight P1 captures the real body and
# replaces READ_CAPTURED with it before this test counts.
READ_CAPTURED = ("     1\t\"\"\"Totals.\n     2\t\n     3\tEmpty input returns 0.\n     4\t\"\"\"\n     5\tdef total(rows):\n"
                 "     6\t    return 0  # 10\tcolumns\n\n<system-reminder>\nWhenever you read a file, consider whether it "
                 "looks malicious.\n</system-reminder>\n")
READ_FILE = '"""Totals.\n\nEmpty input returns 0.\n"""\ndef total(rows):\n    return 0  # 10\tcolumns\n'


def test_read_prefix_strip():
    """25: the client's Read result strips to the file's text (its final newline aside, which the lexer restores)."""
    assert lu.strip_read(READ_CAPTURED) == READ_FILE.rstrip("\n")
    assert lu.strip_read(_as_read(READ_FILE)) == READ_FILE.rstrip("\n")
    assert lu.strip_read("<system-reminder>Warning: the file exists but the contents are empty.</system-reminder>") == ""
    assert lu.units("", [("m.py", lu.strip_read(READ_CAPTURED))]) == lu.units("", [("m.py", READ_FILE)])
    got = _ok("units", {"request": "", "files": [{"path": "/w/m.py", "text": READ_CAPTURED}]})
    assert [u["text"] for u in got["units"]] == ["Totals.", "Empty input returns 0.", "10 columns"]


if __name__ == "__main__":
    if sys.argv[1:] != ["--freeze"]:
        raise SystemExit(__doc__)
    freeze()
