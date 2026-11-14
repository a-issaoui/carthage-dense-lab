"""tools/fixes_index.py: rows are found with their ID, size and headline; the real register parses (CPU only)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import fixes_index  # noqa: E402


def test_rows_take_the_bold_headline_and_the_size():
    text = "| G1 | src | **A finding.** more | plan | S |\n| not a row |\n| H2 | x | plain text | y | M |\n"
    assert fixes_index.rows(text) == [("G1", "S", "A finding."), ("H2", "M", "plain text")]


def test_the_register_parses():
    r = fixes_index.rows(fixes_index.FIXES.read_text())
    ids = [x[0] for x in r]
    assert len(r) > 300 and "G191" in ids and len(ids) == len(set(ids))
