#!/usr/bin/env python3
"""The requirement-list writer's units and records: one implementation, run by carthage-server (`--ledger server`)
and imported by the E2E rig's `--self-list` (end-gate spec stage 1b, section 2.4; N5 G790).

The writer is the measured one, n37/t0_units/gen5.py (29 and 28 of 32 against 25, 26, 25), moved out of
research/n5/results/claude_backend/e2e1/e2e1.py byte for byte so the rows compare: the source's units are numbered
(the request's sentences, then those of the files' comments and docstrings: Pygments tokens, never code), the model
answers every unit with REQ / NONE / UNCLEAR records in one greedy generation, the unanswered units are asked once
more, and a record with a number or an error name the source does not hold is set aside.

CLI (the server's helper): JSON on stdin, JSON on stdout, one message on stderr and a non-zero exit on bad input.

    python3 -I tools/ledger_units.py units    {"request": R, "files": [{"path": str, "text": str}]}
                                              -> {"units": [{"id", "kind", "ctx", "text"}], "cut": int}
    python3 -I tools/ledger_units.py ask      {"units": [...]} -> {"prompt": SELF_LIST_ASK % shown(units)}
    python3 -I tools/ledger_units.py filter   {"units": [...], "text": str, "request": R}
                                              -> {"kept": [[uid, line]], "seen": [uid], "aside": int}
    python3 -I tools/ledger_units.py listed   {"units": [...], "kept": [[uid, line]]} -> {"lines": [str]}
    python3 -I tools/ledger_units.py --check  exit 0 when Pygments splits a file, else 1 with a message

R, the request, is a string or message t0's `content` list: its text blocks that do not start with <system-reminder>,
joined with "\\n". A file's `text` is the client's Read result: its line-number prefixes are stripped and its other
lines dropped (strip_read); its unit kind is the path's basename. `units` returns the first MAX_UNITS units and counts
the rest in `cut`. `seen` is sorted; "" in it means a record named a unit that is not there.

-I (isolated: no PYTHON* variables, no user site, no script directory on the path): Pygments must be importable from
the system site (the python3-pygments package); carthage-server refuses to start under --ledger server when --check fails.
"""
from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterable
from typing import Any

SELF_LIST_ASK = """Extract required behavior from the source units.

The code is buggy. Describe intended behavior, not current behavior.

Rules:
1. Read every unit.
2. Handle units in order.
3. Output one REQ for each distinct required behavior.
4. Use multiple REQ lines when one unit requires several behaviors.
5. Include behaviors that may already work.
6. Preserve conditions, values, exceptions, order, and tie rules.
7. Use only facts supported by the unit and its context line.
8. Do not invent edge cases or expected results.
9. For a description of the present bug, output NONE unless it explicitly states the intended result.
10. For context or titles, output NONE.
11. For ambiguous intended behavior, output UNCLEAR.
12. Keep each REQ short. Maximum 24 words. Name the function it is about.
13. Do not suggest fixes, algorithms, or code changes.

Output exactly one record per line:

UNIT ID TYPE TEXT

TYPE is REQ, NONE, or UNCLEAR. For NONE, leave TEXT empty. Use the given unit ID.
Do not output headings, explanations, or markdown.

Example:

Source:
U1: Empty input returns zero.
U2: Currently negative numbers return zero, which is wrong.
U3: Negative numbers must raise ValueError.
U4: This module processes user input.
U5: Results are sorted ascending; ties retain input order.

Output:
UNIT U1 REQ total: empty input returns zero.
UNIT U2 NONE
UNIT U3 REQ total: negative numbers raise ValueError.
UNIT U4 NONE
UNIT U5 REQ total: results are sorted ascending.
UNIT U5 REQ total: equal values retain their input order.

SOURCE UNITS:
%s"""
SELF_LIST_MAX_TOKENS = 2500  # the measured form's, per request
MAX_UNITS = 32  # the measured form's: the units after it are not asked (the record's `cut` counts them)
LEAD = re.compile(r"""^\s*(?:[rRuUbBfF]{0,2}(?:\"\"\"|''')|/\*+!?|\*+/|//+!?|#+!?|\*+|--)\s?""")
TAIL = re.compile(r"""\s*(?:\"\"\"|'''|\*+/)\s*$""")
END = re.compile(r"""(?<=[.!?])\s+(?=[A-Z`"'(\[])""")
ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
REC = re.compile(r"^\W*UNIT\W+(U\d+)\W+(REQ|NONE|UNCLEAR)\b[\s:|-]*(.*)$")
FAULT = re.compile(r"\bis (?:incorrect|wrong|broken)\b|\b(?:according to|described in|as) (?:its |the )?(?:module )?docstring", re.I)
LITERAL = re.compile(r"""-?\d+|"[^"]*"|'[^']*'|`[^`]*`|\w+\([^)]*\)""")
FACT = re.compile(r"-?\d+(?:\.\d+)?|\b[A-Z][A-Za-z]*(?:Error|Exception)\b")


def sentences(text: str) -> list[str]:
    """Sentences of a passage; a break inside brackets or backticks is not one (a conservative splitter)."""
    out: list[str] = []
    cur = ""
    parts = END.split(" ".join(text.split()))
    for i, piece in enumerate(parts):
        cur = f"{cur} {piece}".strip()
        depth = sum(cur.count(a) - cur.count(b) for a, b in ("()", "[]", "{}"))
        if i == len(parts) - 1 or (depth <= 0 and cur.count("`") % 2 == 0):
            out.append(cur)
            cur = ""
    return [s for s in out if len(s) > 3]


def passages(name: str, text: str) -> list[tuple[str, str]]:
    """(context line, prose) for each run of comment or docstring tokens; the whole text when no lexer knows the file."""
    from pygments.lexers import get_lexer_for_filename  # the only use: refuse_self_list refuses a run without it
    from pygments.token import Comment, String
    from pygments.util import ClassNotFound
    try:
        lexer = get_lexer_for_filename(name)
    except ClassNotFound:
        return [("", text)]
    segs: list[list] = []  # [is prose, text], alternating
    for kind, val in lexer.get_tokens(text):
        prose = kind in Comment or kind in String.Doc
        if segs and (segs[-1][0] == prose or (segs[-1][0] and not val.strip())):
            segs[-1][1] += val
        else:
            segs.append([prose, val])
    out = []
    for i, (prose, val) in enumerate(segs):
        if not prose:
            continue
        before = [ln for ln in (segs[i - 1][1] if i else "").splitlines() if ln.strip()]
        after = [ln for ln in (segs[i + 1][1] if i + 1 < len(segs) else "").splitlines() if ln.strip()]
        ctx = before[-1] if before and before[-1].rstrip().endswith(":") else (after[0] if after else "")
        block: list[str] = []  # a blank line or a list item starts a new block
        for ln in [*(TAIL.sub("", LEAD.sub("", x)).strip() for x in val.splitlines()), ""]:
            if (not ln or ITEM.match(ln)) and block:
                out.append((ctx.strip()[:120], " ".join(block)))
                block = []
            if ln:
                block.append(ITEM.sub("", ln))
    return out


def request_text(content: str | list) -> str:
    """The request a list is written from: a string as it is, or a message's text blocks that do not start with
    <system-reminder>, joined with "\\n" (the t0 rule of the end-gate spec section 2.3)."""
    if isinstance(content, str):
        return content
    return "\n".join(b["text"] for b in content
                     if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
                     and not b["text"].startswith("<system-reminder>"))


READ_PREFIX = re.compile(r"^\s*\d+(?:\t|\u2192)")  # ASSUMED (spec section 2.4): preflight P1 fixes it from a captured body


def strip_read(text: str) -> str:
    """A file's text from the client's Read result: each numbered line without its number; other lines (the client's
    notes) dropped."""
    return "\n".join(READ_PREFIX.sub("", ln, count=1) for ln in text.split("\n") if READ_PREFIX.match(ln))


def units(request: str, files: Iterable[tuple[str, str]]) -> list[dict]:
    """The numbered units: the request's sentences, then those of each (name, text) file's passages, in order."""
    us = [{"kind": "request", "ctx": "", "text": s} for s in sentences(request)]
    for name, text in files:
        for ctx, body in passages(name, text):
            us += [{"kind": name, "ctx": ctx, "text": s} for s in sentences(body)]
    for i, u in enumerate(us, 1):
        u["id"] = f"U{i}"
    return us

def shown(us: list[dict]) -> str:
    """The units as the model reads them: a `[source] context line` head where either changes, then `ID: text`."""
    out: list[str] = []
    last = None
    for u in us:
        if (u["kind"], u["ctx"]) != last:
            last = (u["kind"], u["ctx"])
            out.append(f"[{u['kind']}] {u['ctx']}".rstrip())
        out.append(f"{u['id']}: {u['text']}")
    return "\n".join(out)


def records(text: str, us: list[dict], request: str) -> tuple[list[tuple[str, str]], list[str], set[str]]:
    """(unit, behaviour) kept; lines set aside; the units answered."""
    by = {u["id"]: u for u in us}
    whole = " ".join(f"{u['text']} {u['ctx']}" for u in us) + " " + request
    kept: list[tuple[str, str]] = []
    aside: list[str] = []
    seen: set[str] = set()
    for ln in text.splitlines():
        r = REC.match(ln)
        if not r:
            if ln.strip():
                aside.append(ln)
            continue
        uid = r[1] if r[1] in by else ""  # a drifted unit number: the line is checked against every unit
        seen.add(uid)
        if r[2] != "REQ" or not r[3].strip():
            continue
        if FAULT.search(r[3]):
            aside.append(ln)
            continue
        if uid and any(f not in f"{by[uid]['text']} {by[uid]['ctx']} {request}" for f in FACT.findall(r[3])):
            uid = ""  # the number is of another unit (the model's count slipped)
        if any(f not in whole for f in FACT.findall(r[3])):
            aside.append(ln)
            continue
        kept.append((uid, r[3].strip()))
    return kept, aside, seen


def listed(us: list[dict], kept: list[tuple[str, str]]) -> list[str]:
    """The lines for the coder, in source order; a unit whose values its lines dropped follows them word for word."""
    out: list[str] = []
    said = " ".join(x for _, x in kept)
    for u in us:
        out += [x for i, x in kept if i == u["id"]]
        if u["kind"] != "request" and any(v not in said for v in LITERAL.findall(u["text"])):  # unit numbers slip
            out.append("In the source's words: " + u["text"])
    out += [x for i, x in kept if not i]
    return list(dict.fromkeys(out))


# ---------------------------------------------------------------- the CLI (the server's helper)
class BadInput(ValueError):
    pass


def _need(cond: bool, what: str) -> None:
    if not cond:
        raise BadInput(what)


def _str(d: dict, key: str) -> str:
    _need(isinstance(d.get(key), str), f"{key!r} must be a string")
    return d[key]


def _request(d: dict) -> str:
    r = d.get("request")
    if not (isinstance(r, str) or (isinstance(r, list) and all(isinstance(b, dict) for b in r))):
        raise BadInput("'request' must be a string or a list of content blocks")
    return request_text(r)


def _units(d: dict) -> list[dict]:
    us = d.get("units")
    if not isinstance(us, list):
        raise BadInput("'units' must be a list")
    for u in us:
        _need(isinstance(u, dict) and all(isinstance(u.get(k), str) for k in ("id", "kind", "ctx", "text")),
              "each unit must have string id, kind, ctx and text")
    return [{k: u[k] for k in ("kind", "ctx", "text", "id")} for u in us]


def _kept(d: dict) -> list[tuple[str, str]]:
    kept = d.get("kept")
    if not (isinstance(kept, list) and all(isinstance(k, list) and len(k) == 2 and all(isinstance(x, str) for x in k)
                                           for k in kept)):
        raise BadInput("'kept' must be a list of [unit id, line]")
    return [(i, x) for i, x in kept]


def _op_units(d: dict) -> dict:
    files = d.get("files")
    if not (isinstance(files, list) and all(isinstance(f, dict) for f in files)):
        raise BadInput("'files' must be a list of objects")
    named = [(_str(f, "path").replace("\\", "/").rsplit("/", 1)[-1], strip_read(_str(f, "text"))) for f in files]
    us = units(_request(d), named)
    return {"units": [{k: u[k] for k in ("id", "kind", "ctx", "text")} for u in us[:MAX_UNITS]],
            "cut": max(0, len(us) - MAX_UNITS)}


def _op_filter(d: dict) -> dict:
    kept, aside, seen = records(_str(d, "text"), _units(d), _request(d))
    return {"kept": [list(k) for k in kept], "seen": sorted(seen), "aside": len(aside)}


OPS = {
    "units": _op_units,
    "ask": lambda d: {"prompt": SELF_LIST_ASK % shown(_units(d))},
    "filter": _op_filter,
    "listed": lambda d: {"lines": listed(_units(d), _kept(d))},
}


def check() -> int:
    """0 when Pygments is importable and splits a Python docstring into a unit, else 1 with a message."""
    try:
        got = passages("a.py", '"""One unit here."""\n')
    except ImportError as e:
        print(f"ledger_units --check: Pygments is missing ({e}); the file units need it, there is no other splitter",
              file=sys.stderr)
        return 1
    if [x for _, x in got] != ["One unit here."]:
        print(f"ledger_units --check: Pygments split a docstring as {got!r}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        return check()
    if len(argv) != 1 or argv[0] not in OPS:
        print(f"ledger_units: usage: ledger_units.py {{{','.join(OPS)}}} < JSON | --check", file=sys.stderr)
        return 2
    try:
        d: Any = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        _need(isinstance(d, dict), "the input must be a JSON object")
        out = OPS[argv[0]](d)
    except ValueError as e:  # BadInput, a JSON error, a UTF-8 error (UnicodeDecodeError is a ValueError)
        print(f"ledger_units {argv[0]}: bad input: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
