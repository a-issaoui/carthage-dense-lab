"""G790 extractor, version 4 (units): the rig takes the request and the comments and docstrings of the files (Pygments
tokens, never code), splits them into numbered units, and the model answers every unit with REQ / NONE / UNCLEAR
records in one greedy generation; unanswered units are asked once more. Lines with an unknown unit, or with a number
or an error name that their unit, its context line and the request do not hold, are set aside.
usage: gen5.py SERVER OUT.json NOTES [TASK,...]   |   gen5.py units TASK,...   (a dry look at the units, no server)"""
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from pygments.lexers import get_lexer_for_filename
from pygments.token import Comment, String
from pygments.util import ClassNotFound

ROOT = Path.cwd()
E = ROOT / "research/n5/results/claude_backend/e2e1"
spec = importlib.util.spec_from_file_location("e2", E / "e2e2_tasks.py")
assert spec and spec.loader
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
PORT, KEY = 18768, "e2e1-dummy-loopback-key"
MAX_UNITS = 32
ASK = """Extract required behavior from the source units.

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
    out: list[str] = []; cur = ""
    parts = END.split(" ".join(text.split()))
    for i, piece in enumerate(parts):
        cur = f"{cur} {piece}".strip()
        depth = sum(cur.count(a) - cur.count(b) for a, b in ("()", "[]", "{}"))
        if i == len(parts) - 1 or (depth <= 0 and cur.count("`") % 2 == 0):
            out.append(cur); cur = ""
    return [s for s in out if len(s) > 3]


def passages(name: str, text: str) -> list[tuple[str, str]]:
    """(context line, prose) for each run of comment or docstring tokens; the whole text when no lexer knows the file."""
    try:
        lexer = get_lexer_for_filename(name)
    except ClassNotFound:
        return [("", text)]
    segs: list[list] = []                             # [is prose, text], alternating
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
        block: list[str] = []                         # a blank line or a list item starts a new block
        for ln in [*(TAIL.sub("", LEAD.sub("", x)).strip() for x in val.splitlines()), ""]:
            if (not ln or ITEM.match(ln)) and block:
                out.append((ctx.strip()[:120], " ".join(block))); block = []
            if ln:
                block.append(ITEM.sub("", ln))
    return out


def units(t: dict) -> list[dict]:
    us = [{"kind": "request", "ctx": "", "text": s} for s in sentences(t["prompt"])]
    for name, text in t["files"].items():
        for ctx, body in passages(name, text):
            us += [{"kind": name, "ctx": ctx, "text": s} for s in sentences(body)]
    for i, u in enumerate(us, 1):
        u["id"] = f"U{i}"
    return us


def shown(us: list[dict]) -> str:
    out: list[str] = []; last = None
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
    kept: list[tuple[str, str]] = []; aside: list[str] = []; seen: set[str] = set()
    for ln in text.splitlines():
        r = REC.match(ln)
        if not r:
            if ln.strip():
                aside.append(ln)
            continue
        uid = r[1] if r[1] in by else ""              # a drifted unit number: the line is checked against every unit
        seen.add(uid)
        if r[2] != "REQ" or not r[3].strip():
            continue
        if FAULT.search(r[3]):
            aside.append(ln); continue
        if uid and any(f not in f"{by[uid]['text']} {by[uid]['ctx']} {request}" for f in FACT.findall(r[3])):
            uid = ""                                  # the number is of another unit (the model's count slipped)
        if any(f not in whole for f in FACT.findall(r[3])):
            aside.append(ln); continue
        kept.append((uid, r[3].strip()))
    return kept, aside, seen


def listed(us: list[dict], kept: list[tuple[str, str]]) -> list[str]:
    """The lines for the coder, in source order; a unit whose values its lines dropped follows them word for word."""
    out: list[str] = []; said = " ".join(x for _, x in kept)
    for u in us:
        mine = [x for i, x in kept if i == u["id"]]
        out += mine
        if u["kind"] != "request" and any(v not in said for v in LITERAL.findall(u["text"])):   # unit numbers slip
            out.append("In the source's words: " + u["text"])
    out += [x for i, x in kept if not i]
    return list(dict.fromkeys(out))


def ask(body: str) -> dict:
    rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/messages",
                                json.dumps({"model": "carthage", "max_tokens": 2500,
                                            "messages": [{"role": "user", "content": ASK % body}]}).encode(),
                                {"x-api-key": KEY, "content-type": "application/json", "anthropic-version": "2023-06-01"})
    return json.load(urllib.request.urlopen(rq, timeout=900))


def one(t: dict) -> dict:
    us = units(t); t0 = time.time(); cut = max(0, len(us) - MAX_UNITS); us = us[:MAX_UNITS]
    r = ask(shown(us)); text = "".join(b.get("text", "") for b in r["content"])
    kept, aside, seen = records(text, us, t["prompt"]); texts = [text]
    left = [u for u in us if u["id"] not in seen]
    if left:
        t2 = "".join(b.get("text", "") for b in ask(shown(left))["content"]); texts.append(t2)
        k2, a2, s2 = records(t2, left, t["prompt"]); kept += k2; aside += a2; seen |= s2
    order = {u["id"]: i for i, u in enumerate(us)}
    lines = listed(us, kept)
    return {"units": us, "cut": cut, "texts": texts, "stop": r["stop_reason"], "kept": kept, "aside": aside,
            "unanswered": [i for i in order if i not in seen and "" not in seen], "lines": lines, "calls": len(texts),
            "usage": r["usage"], "wall_s": round(time.time() - t0, 1)}


def main() -> None:
    if sys.argv[1] == "regroup":                      # the recorded answers again, offline: regroup GEN.json NOTES
        notes = Path(sys.argv[3]); notes.mkdir(parents=True, exist_ok=True)
        for n, g in json.loads(Path(sys.argv[2]).read_text()).items():
            t = next(t for t in m.TASKS if t["name"] == n); kept, aside = [], []
            for text in g["texts"]:
                k, a, _ = records(text, g["units"], t["prompt"]); kept += k; aside += a
            lines = listed(g["units"], kept)
            (notes / f"{n}.txt").write_text("".join(f"{i}. {x}\n" for i, x in enumerate(lines, 1)))
            print(n, "lines", len(lines), "aside", len(aside), [a[:60] for a in aside])
        return
    if sys.argv[1] == "units":
        for n in sys.argv[2].split(","):
            print("==", n); print(shown(units(next(t for t in m.TASKS if t["name"] == n))))
        return
    server, out = sys.argv[1], Path(sys.argv[2])
    notes = Path(sys.argv[3]); notes.mkdir(parents=True, exist_ok=True)
    names = sys.argv[4].split(",") if len(sys.argv) > 4 else [t["name"] for t in m.TASKS]
    work = out.parent; key = work / "key"; key.write_text(KEY + "\n"); key.chmod(0o600)
    cmd = [server, "--model-dir", "/models/carthage-archive/models/KAT-Coder-V2.5-Dev", "--api-key-file", str(key),
           "--port", str(PORT), "--model-id", "kat-coder-v2.5-dev", "--model-alias", "carthage", "--rate-per-minute", "0",
           "--max-tokens-cap", "4096", "--cbin", "/models/carthage-archive/cbin-kat-dev/kat-dev-g64s.cbin", "--max-len",
           "32768", "--reuse", "512", "--no-warm", "--messages-greedy", "--thinking", "off"]
    p = subprocess.Popen(["setpriv", "--pdeathsig", "TERM", *cmd], stderr=open(work / "server.log", "w"),
                         env=dict(os.environ, CARTHAGE_Q35_LAYOUT="1", VRAM_KILL_MB="3600"))
    try:
        for _ in range(600):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/healthz", timeout=2); break
            except OSError:
                if p.poll() is not None:
                    raise SystemExit(f"server exited rc {p.returncode}") from None
                time.sleep(1)
        got = {}
        for n in names:
            g = got[n] = one(next(t for t in m.TASKS if t["name"] == n))
            if g["lines"]:
                (notes / f"{n}.txt").write_text("".join(f"{i}. {x}\n" for i, x in enumerate(g["lines"], 1)))
            print(n, "units", len(g["units"]), "cut", g["cut"], "lines", len(g["lines"]), "aside", len(g["aside"]),
                  "unanswered", len(g["unanswered"]), "calls", g["calls"], g["wall_s"], flush=True)
            out.write_text(json.dumps(got, indent=1))
    finally:
        p.terminate(); p.wait(60)


main()
