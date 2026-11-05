"""research/n5/FIXES.md is the one register (N5 E14): every row is well-formed, every open row is placed in the master
Order, and a row marked done cites its evidence. CPU only."""
import re
from pathlib import Path

FIXES = Path(__file__).resolve().parents[1] / "research/n5/FIXES.md"
ROW = re.compile(r"^\| ([A-H]\d+) \|")
DONE = re.compile(r"\*\*(Fixed|Done|Decided|Decision|Written)\b")  # "Built" stays open: its tests / hook may be missing
EVIDENCE = re.compile(r"tests?/|test_|results/|reports/|queue \d+|\.py\b|\.cu\b|dispatch|decided|refuted|commit|PR #", re.I)


def rows():
    text = FIXES.read_text()
    out = {}
    for line in text.splitlines():
        m = ROW.match(line)
        if m:
            assert m.group(1) not in out, f"duplicate row {m.group(1)}"
            out[m.group(1)] = line
    return text, out


def order_ids(text):
    """Row ids the Order section names, ranges expanded (G7-G28, A5-A13)."""
    order = text[text.index("## Order"):]
    ids = set()
    for a, b in re.findall(r"\b([A-H]\d+)-(?:[A-H])?(\d+)\b", order):
        ids |= {f"{a[0]}{i}" for i in range(int(a[1:]), int(b) + 1)}
    ids |= set(re.findall(r"\b([A-H]\d+)\b", order))
    return ids


def test_rows_are_well_formed():
    _, rs = rows()
    assert len(rs) > 100
    for rid, line in rs.items():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        assert len(cells) >= 4 and all(cells[:3]), f"{rid}: fewer than 4 non-empty leading cells"


def cells(line):
    return len(re.split(r"(?<!\\)\|", line.strip().strip("|")))  # an escaped \| is text, not a cell border


def test_rows_have_their_tables_cell_count():
    """N5 E34: a note put in its own cell shifts the row's tier, gates and size; each row matches its table's header."""
    lines, bad, header = FIXES.read_text().splitlines(), [], None
    for i, line in enumerate(lines):
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|\s*:?-{3,}", lines[i + 1]):
            header = cells(line)
        elif (m := ROW.match(line)) and cells(line) != header:
            bad.append(f"{m.group(1)}: {cells(line)} cells, header {header}")
    assert not bad, bad
    assert cells("| B6 | a | b | c |") == 4 and cells("| B6 | a \\| b | c |") == 3


def test_every_open_row_is_in_the_order():
    text, rs = rows()
    named = order_ids(text)
    missing = sorted(rid for rid, line in rs.items() if not DONE.search(line) and rid not in named)
    assert not missing, f"open rows the Order does not place: {missing}"


def stages(text):
    """Row id -> the first stage of the Order that names it (stage blocks start with "N. **")."""
    order = text[text.index("## Order"):]
    first = {}
    for m in re.finditer(r"^(\d+)\. \*\*(.*?)(?=^\d+\. \*\*|\Z)", order, re.S | re.M):
        n, body = int(m.group(1)), m.group(2)
        for a, b in re.findall(r"\b([A-H]\d+)-(?:[A-H])?(\d+)\b", body):
            for i in range(int(a[1:]), int(b) + 1):
                first.setdefault(f"{a[0]}{i}", n)
        for rid in re.findall(r"\b([A-H]\d+)\b", body):
            first.setdefault(rid, n)
    return first


def test_no_row_is_scheduled_before_what_it_needs():
    """N5 E17: a row's "(needs: X, Y)" prerequisites exist and are placed in the same or an earlier stage."""
    text, rs = rows()
    st = stages(text)
    bad = []
    for rid, line in rs.items():
        for m in re.finditer(r"\(needs: ([A-H0-9, ]+)\)", line):
            for need in re.findall(r"[A-H]\d+", m.group(1)):
                if need not in rs:
                    bad.append(f"{rid} needs unknown {need}")
                elif rid in st and need in st and st[need] > st[rid]:
                    bad.append(f"{rid} (stage {st[rid]}) needs {need} (stage {st[need]})")
    assert not bad, bad


def test_done_rows_cite_evidence():
    _, rs = rows()
    bare = sorted(rid for rid, line in rs.items() if DONE.search(line) and not EVIDENCE.search(line))
    assert not bare, f"rows marked done without evidence: {bare}"
