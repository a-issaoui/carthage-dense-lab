#!/usr/bin/env python3
"""N5 E84: research/n5/dispatch.json's FILE:LINE NAME references. A reference names an identifier (an underscore, '::'
or camelCase) that must be on its line or the next two; a bare FILE:LINE cannot be checked and drifts.

  python3 tools/dispatch_refs.py           list the references that name nothing or point elsewhere (rc 1 if any)
  python3 tools/dispatch_refs.py --fix     move each misplaced reference to its name's definition; a bare one keeps
                                           only its file (the entry's anchors say where); rc 1 if any is unresolved
tests/test_dispatch_table.py runs the check."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "research/n5/dispatch.json"
REF = re.compile(r"((?:kernels|native|runtime|tools|serving)/[\w./-]+\.(?:cu|cuh|h|cpp|py)):(\d+)(?:-\d+)?"
                 r"(\s+([A-Za-z_][\w:]*))?")
IDENT = re.compile(r"_|::|[a-z][A-Z]")


def name_of(m: re.Match) -> str | None:
    """The reference's identifier, or None (no word after it, or a plain word such as 'comment')."""
    n = m.group(4)
    return n if n and IDENT.search(n) else None


def at(path: str, line: int, name: str) -> bool:
    """name, as a whole identifier (launch_qlinear is not launch_qlinear_pair: Codex E84 r1 #3), on the line or the
    next two."""
    lines = (ROOT / path).read_text().split("\n")
    return re.search(rf"(?<![\w]){re.escape(name.split('::')[-1])}(?![\w])", "\n".join(lines[line - 1:line + 2])) is not None


def definition(path: str, name: str) -> int | list[int]:
    """The 1-based line defining name in path (comments stripped), or the candidates when it is not exactly one."""
    lines = [l.split("//")[0] for l in (ROOT / path).read_text().split("\n")]
    short = name.split("::")[-1]
    if path.endswith(".py"):
        hits = [i for i, l in enumerate(lines) if re.match(rf"\s*(def|class) {re.escape(short)}\b", l)]
    else:
        q = re.escape(name) if "::" in name else r"\b" + re.escape(short)
        hits = [i for i, l in enumerate(lines) if re.match(rf"^[A-Za-z_].*{q}\s*\(", l) and not l.rstrip().endswith(";")]
        if not hits:  # a member defined inside its class
            hits = [i for i, l in enumerate(lines)
                    if re.match(rf"^\s*[A-Za-z_][\w:<>,\s\*&]*\s{q}\s*\(", l) and not l.rstrip().endswith(";")]
    return hits[0] + 1 if len(hits) == 1 else [h + 1 for h in hits]


def strings(node, where: str):
    """(path, text) of every string in an entry, nested dicts and lists too (Codex E84 r1 #2)."""
    if isinstance(node, str):
        yield where, node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield from strings(v, f"{where}.{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from strings(v, f"{where}[{i}]")


def rewrite(node, f):
    """node with f applied to every string in it."""
    if isinstance(node, str):
        return f(node)
    if isinstance(node, dict):
        return {k: rewrite(v, f) for k, v in node.items()}
    if isinstance(node, list):
        return [rewrite(v, f) for v in node]
    return node


def check(table: dict) -> list[str]:
    bad = []
    for e in table["entries"]:
        for field, v in strings({k: x for k, x in e.items() if k != "id"}, e["id"]):
            for m in REF.finditer(v):
                name = name_of(m)
                if not name:
                    bad.append(f"{field}: {m.group(0)!r} names nothing")
                elif not at(m.group(1), int(m.group(2)), name):
                    bad.append(f"{field}: {m.group(0)!r}: {name} is not at line {m.group(2)}")
    return bad


def fix(table: dict) -> list[str]:
    """Rewrites table in place; returns the references it could not place."""
    unresolved: list[str] = []

    def rep(e: dict):
        def sub(m: re.Match) -> str:
            path, line, name = m.group(1), int(m.group(2)), name_of(m)
            if not name:
                return path + (m.group(3) or "")
            if at(path, line, name):
                return m.group(0)
            n = definition(path, name)
            if isinstance(n, int):
                return f"{path}:{n}{m.group(3)}"
            unresolved.append(f"{e['id']}: {m.group(0)!r} (definitions at {n or 'none'})")
            return m.group(0)
        return sub

    table["entries"] = [rewrite(e, lambda v, e=e: REF.sub(rep(e), v)) for e in table["entries"]]
    return unresolved


def main(argv: list[str]) -> int:
    raw = TABLE.read_text()
    table = json.loads(raw)
    if argv[:1] == ["--fix"]:
        left = fix(table)
        TABLE.write_text(json.dumps(table, indent=1) + ("\n" if raw.endswith("\n") else ""))
        print("\n".join(left) or "dispatch_refs: every reference placed")
        return 1 if left else 0
    bad = check(table)
    print("\n".join(bad) or "dispatch_refs: every reference names what is there")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
