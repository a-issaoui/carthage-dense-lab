#!/usr/bin/env python3
"""A compact index of research/n5/FIXES.md (460 KB, 361 rows): one line per row - its ID, its size (the last cell) and the
first words of its finding - so a session reads the index, then only the rows it needs.

  python3 tools/fixes_index.py [PATTERN]     # PATTERN: a regex on the ID or the headline (e.g. 'G19[0-9]', 'attention')
  python3 tools/fixes_index.py --row ID      # the full text of one row"""
import argparse
import re
import sys
from pathlib import Path

FIXES = Path(__file__).resolve().parents[1] / "research/n5/FIXES.md"
WIDTH = 110


def rows(text: str) -> list[tuple[str, str, str]]:
    """(id, size, headline) for every register row '| ID | ...|'."""
    out = []
    for line in text.splitlines():
        m = re.match(r"\| ([A-Z][0-9]+[a-z]?) \|", line)
        if not m:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        bold = re.search(r"\*\*(.+?)\*\*", line)
        head = bold.group(1) if bold else (cells[2] if len(cells) > 2 else cells[-1])
        out.append((m.group(1), cells[-1] if len(cells[-1]) <= 12 else "", re.sub(r"\s+", " ", head)))
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="a compact index of FIXES.md")
    ap.add_argument("pattern", nargs="?")
    ap.add_argument("--row")
    a = ap.parse_args(argv)
    text = FIXES.read_text()
    if a.row:
        hit = [line for line in text.splitlines() if line.startswith(f"| {a.row} |")]
        print("\n".join(hit) if hit else f"no row {a.row}")
        return 0 if hit else 1
    rx = re.compile(a.pattern, re.I) if a.pattern else None
    for i, size, head in rows(text):
        if rx is None or rx.search(i) or rx.search(head):
            print(f"{i:6s} {size:4s} {head[:WIDTH]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
