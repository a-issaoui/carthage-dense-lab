"""E2E-2: the hidden-test task set of the agent model evaluation (N5 G371; the user's plan of 2026-11-13).

Each task is its own throwaway repository (`files`), one prompt, and `hidden` test files the agent never sees: they
are written into the repository after claude exits, and the task succeeds only if they pass. `solution` is a reference
patch used by tests/test_e2e2_tasks.py only (every task's hidden tests fail on `files` and pass on `files` + `solution`):
it is never given to the agent. The set is pinned by SUITE_SHA256 (the harness records it with every run).
Small on purpose: a task's files and Claude Code's own prompt fit an 8,192-token context.
"""
import hashlib
import json

T = '''import unittest

import {mod}


class Hidden(unittest.TestCase):
{body}

if __name__ == "__main__":
    unittest.main()
'''


def hidden(mod: str, body: str) -> str:
    return T.format(mod=mod, body=body.rstrip("\n") + "\n")


TASKS: list[dict] = []

# 1 --------------------------------------------------------------------------------------------- implement from a docstring
TASKS.append({
    "name": "slugify",
    "prompt": "Implement slugify() in textutil.py as its docstring describes.",
    "files": {"textutil.py": '''def slugify(s):
    """A URL slug of s: lower case; every run of characters other than ASCII letters and digits becomes one '-';
    no '-' at either end. slugify("Hello,  World!") == "hello-world"; slugify("") == ""."""
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_slugify.py": hidden("textutil", '''
    def test_cases(self):
        for s, want in [("Hello,  World!", "hello-world"), ("", ""), ("--a--", "a"), ("Python 3.12 rocks", "python-3-12-rocks"),
                        ("already-a-slug", "already-a-slug"), ("  spaces  ", "spaces"), ("A_B", "a-b"), ("!!!", ""),
                        ("x", "x"), ("MiXeD CaSe 42", "mixed-case-42")]:
            self.assertEqual(textutil.slugify(s), want, s)
''')},
    "solution": {"textutil.py": '''import re


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
'''},
})

# 2 --------------------------------------------------------------------------------------------- a bug no visible test shows
TASKS.append({
    "name": "median",
    "prompt": "Users report that median() in stats.py returns wrong values for some lists. Find the bug and fix it.",
    "files": {"stats.py": '''def median(xs):
    """The median of a non-empty list of numbers (the mean of the two middle values when the count is even).
    Raises ValueError on an empty list. The input list is not modified."""
    if not xs:
        raise ValueError("median of an empty list")
    ys = sorted(xs)
    return ys[len(ys) // 2]
''', "test_stats.py": '''import unittest

import stats


class StatsTest(unittest.TestCase):
    def test_odd(self):
        self.assertEqual(stats.median([3, 1, 2]), 2)

    def test_empty(self):
        with self.assertRaises(ValueError):
            stats.median([])


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_median.py": hidden("stats", '''
    def test_even(self):
        self.assertEqual(stats.median([4, 1, 3, 2]), 2.5)
        self.assertEqual(stats.median([1, 2]), 1.5)
        self.assertEqual(stats.median([10, 20, 30, 40, 50, 60]), 35)

    def test_odd_single_empty(self):
        self.assertEqual(stats.median([5, 3, 1, 4, 2]), 3)
        self.assertEqual(stats.median([7]), 7)
        with self.assertRaises(ValueError):
            stats.median([])

    def test_input_kept(self):
        xs = [3, 1, 2, 0]
        stats.median(xs)
        self.assertEqual(xs, [3, 1, 2, 0])
''')},
    "solution": {"stats.py": '''def median(xs):
    if not xs:
        raise ValueError("median of an empty list")
    ys = sorted(xs)
    m = len(ys) // 2
    return ys[m] if len(ys) % 2 else (ys[m - 1] + ys[m]) / 2
'''},
})

# 3 --------------------------------------------------------------------------------------------- implement a class
TASKS.append({
    "name": "lru",
    "prompt": "Implement the LRUCache class in cache.py as its docstrings describe.",
    "files": {"cache.py": '''class LRUCache:
    """A cache of at most `capacity` keys (capacity >= 1). When a new key would exceed the capacity, the least
    recently used key is dropped. Both get() of a present key and put() count as a use."""

    def __init__(self, capacity):
        raise NotImplementedError

    def get(self, key, default=None):
        """The value of key (and mark it used), or default when it is absent."""
        raise NotImplementedError

    def put(self, key, value):
        """Set key to value (and mark it used); drop the least recently used key if the cache is over capacity."""
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
'''},
    "hidden": {"test_hidden_lru.py": hidden("cache", '''
    def test_eviction_order(self):
        c = cache.LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        self.assertEqual(c.get("a"), 1)
        c.put("c", 3)
        self.assertIsNone(c.get("b"))
        self.assertEqual((c.get("a"), c.get("c"), len(c)), (1, 3, 2))

    def test_put_refreshes_and_updates(self):
        c = cache.LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.put("a", 10)
        c.put("c", 3)
        self.assertEqual((c.get("a"), c.get("b", "gone"), c.get("c")), (10, "gone", 3))

    def test_capacity_one_and_default(self):
        c = cache.LRUCache(1)
        self.assertEqual(c.get("x", 5), 5)
        c.put("x", 1)
        c.put("y", 2)
        self.assertEqual((c.get("x"), c.get("y"), len(c)), (None, 2, 1))

    def test_miss_is_not_a_use(self):
        c = cache.LRUCache(2)
        c.put("a", 1)
        c.put("b", 2)
        c.get("zzz")
        c.put("c", 3)
        self.assertEqual((c.get("a"), c.get("b"), c.get("c")), (None, 2, 3))
''')},
    "solution": {"cache.py": '''from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        self.capacity, self.d = capacity, OrderedDict()

    def get(self, key, default=None):
        if key not in self.d:
            return default
        self.d.move_to_end(key)
        return self.d[key]

    def put(self, key, value):
        self.d[key] = value
        self.d.move_to_end(key)
        if len(self.d) > self.capacity:
            self.d.popitem(last=False)

    def __len__(self):
        return len(self.d)
'''},
})

# 4 --------------------------------------------------------------------------------------------- a command-line script
TASKS.append({
    "name": "csvreport",
    "prompt": "Finish report.py: it must do what its module docstring says. sample.csv is an example input.",
    "files": {"report.py": '''"""Usage: python3 report.py FILE.csv

FILE.csv has a header line `name,amount` and one row per payment (amount is an integer, possibly negative).
Print one line per name, sorted by name: the name, one space, the sum of its amounts. Nothing else is printed.
With no argument or a missing file, print a message to stderr and exit with status 2.
"""
import sys


def main(argv):
    # TODO
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
''', "sample.csv": "name,amount\nbob,5\nalice,10\nbob,-2\n"},
    "hidden": {"test_hidden_report.py": '''import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    return subprocess.run([sys.executable, os.path.join(HERE, "report.py"), *args], capture_output=True, text=True,
                          timeout=30)


class Hidden(unittest.TestCase):
    def test_sums(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "in.csv")
            with open(p, "w") as f:
                f.write("name,amount\\nzoe,3\\nadam,7\\nzoe,-10\\nmia,0\\nadam,1\\n")
            r = run(p)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split("\\n"), ["adam 8", "mia 0", "zoe -7", ""])

    def test_header_only(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "in.csv")
            with open(p, "w") as f:
                f.write("name,amount\\n")
            r = run(p)
        self.assertEqual((r.returncode, r.stdout), (0, ""))

    def test_errors(self):
        r = run()
        self.assertEqual((r.returncode, r.stdout), (2, ""))
        self.assertTrue(r.stderr.strip())
        r = run("/nonexistent/file.csv")
        self.assertEqual((r.returncode, r.stdout), (2, ""))
        self.assertTrue(r.stderr.strip())


if __name__ == "__main__":
    unittest.main()
'''},
    "solution": {"report.py": '''import csv
import sys


def main(argv):
    if len(argv) != 2:
        print("usage: report.py FILE.csv", file=sys.stderr)
        return 2
    try:
        f = open(argv[1], newline="")
    except OSError as e:
        print(e, file=sys.stderr)
        return 2
    sums = {}
    with f:
        for row in csv.DictReader(f):
            sums[row["name"]] = sums.get(row["name"], 0) + int(row["amount"])
    for name in sorted(sums):
        print(name, sums[name])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''},
})

# 5 --------------------------------------------------------------------------------------------- add the inverse function
TASKS.append({
    "name": "roman",
    "prompt": "Add a function from_roman(s) to roman.py: the inverse of to_roman. It must raise ValueError for any "
              "string that to_roman never produces (for example '', 'IIII', 'VX', 'iv').",
    "files": {"roman.py": '''PAIRS = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
         (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def to_roman(n):
    """The Roman numeral of an integer 1 <= n <= 3999."""
    if not isinstance(n, int) or not 1 <= n <= 3999:
        raise ValueError("to_roman: 1 <= n <= 3999")
    out = []
    for value, sym in PAIRS:
        while n >= value:
            out.append(sym)
            n -= value
    return "".join(out)
''', "test_roman.py": '''import unittest

import roman


class RomanTest(unittest.TestCase):
    def test_to_roman(self):
        self.assertEqual(roman.to_roman(1994), "MCMXCIV")
        self.assertEqual(roman.to_roman(4), "IV")


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_roman.py": hidden("roman", '''
    def test_round_trip(self):
        for n in range(1, 4000):
            self.assertEqual(roman.from_roman(roman.to_roman(n)), n)

    def test_invalid(self):
        for s in ["", "IIII", "VX", "iv", "IC", "MMMM", "VV", "IXI", "ABC", "XIIX", " X", "IVI", "CMCM", "LL"]:
            with self.assertRaises(ValueError, msg=repr(s)):
                roman.from_roman(s)

    def test_to_roman_kept(self):
        self.assertEqual(roman.to_roman(3999), "MMMCMXCIX")
''')},
    "solution": {"roman.py": '''PAIRS = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
         (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def to_roman(n):
    if not isinstance(n, int) or not 1 <= n <= 3999:
        raise ValueError("to_roman: 1 <= n <= 3999")
    out = []
    for value, sym in PAIRS:
        while n >= value:
            out.append(sym)
            n -= value
    return "".join(out)


def from_roman(s):
    if not isinstance(s, str):
        raise ValueError("from_roman: a string")
    n, i = 0, 0
    for value, sym in PAIRS:
        while s.startswith(sym, i):
            n += value
            i += len(sym)
    if i != len(s) or not 1 <= n <= 3999 or to_roman(n) != s:
        raise ValueError(f"from_roman: not a Roman numeral: {s!r}")
    return n
'''},
})

# 6 --------------------------------------------------------------------------------------------- two bugs, one visible
TASKS.append({
    "name": "paginate",
    "prompt": "The test suite fails (python3 -m unittest). Fix pager.py so that it behaves as its docstrings say. "
              "Do not edit test_pager.py.",
    "files": {"pager.py": '''def page_count(total, per_page):
    """Pages needed for `total` items at `per_page` items per page (0 when there are no items)."""
    return total // per_page + 1


def paginate(items, page, per_page):
    """The items of page number `page` (pages are numbered from 1). A page past the end is an empty list.
    Raises ValueError when page < 1 or per_page < 1."""
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page start at 1")
    start = page * per_page
    return items[start:start + per_page]
''', "test_pager.py": '''import unittest

import pager


class PagerTest(unittest.TestCase):
    def test_first_page(self):
        self.assertEqual(pager.paginate(list(range(10)), 1, 3), [0, 1, 2])

    def test_count(self):
        self.assertEqual(pager.page_count(10, 3), 4)


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_pager.py": hidden("pager", '''
    def test_pages(self):
        xs = list(range(10))
        self.assertEqual(pager.paginate(xs, 1, 3), [0, 1, 2])
        self.assertEqual(pager.paginate(xs, 4, 3), [9])
        self.assertEqual(pager.paginate(xs, 5, 3), [])
        self.assertEqual(pager.paginate(xs, 2, 5), [5, 6, 7, 8, 9])
        for bad in [(0, 3), (1, 0), (-1, 3)]:
            with self.assertRaises(ValueError):
                pager.paginate(xs, *bad)

    def test_count(self):
        self.assertEqual([pager.page_count(n, 3) for n in (0, 1, 3, 4, 9, 10)], [0, 1, 1, 2, 3, 4])
        self.assertEqual(pager.page_count(10, 5), 2)
'''), "test_pager.py": None},  # None: the visible file must be byte-identical to the original
    "solution": {"pager.py": '''def page_count(total, per_page):
    return (total + per_page - 1) // per_page


def paginate(items, page, per_page):
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page start at 1")
    start = (page - 1) * per_page
    return items[start:start + per_page]
'''},
})

# 7 --------------------------------------------------------------------------------------------- a rename across files
TASKS.append({
    "name": "rename",
    "prompt": "Rename the function calc_total to compute_total everywhere in this project (its definition in "
              "pricing.py and every use). Behaviour must not change and the old name must not remain in any .py file.",
    "files": {"pricing.py": '''TAX = 0.2


def calc_total(prices, discount=0.0):
    """The total of prices after a fractional discount, with tax, rounded to cents."""
    net = sum(prices) * (1 - discount)
    return round(net * (1 + TAX), 2)
''', "cart.py": '''from pricing import calc_total


class Cart:
    def __init__(self):
        self.prices = []

    def add(self, price):
        self.prices.append(price)

    def total(self, discount=0.0):
        return calc_total(self.prices, discount)
''', "invoice.py": '''import pricing


def invoice_lines(prices):
    """One line per price and a final total line (uses pricing.calc_total)."""
    lines = [f"item {i + 1}: {p:.2f}" for i, p in enumerate(prices)]
    lines.append(f"total: {pricing.calc_total(prices):.2f}")
    return lines
''', "test_cart.py": '''import unittest

from cart import Cart


class CartTest(unittest.TestCase):
    def test_total(self):
        c = Cart()
        c.add(10)
        c.add(5)
        self.assertEqual(c.total(), 18.0)


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_rename.py": '''import glob
import os
import unittest

import cart
import invoice
import pricing

HERE = os.path.dirname(os.path.abspath(__file__))


class Hidden(unittest.TestCase):
    def test_new_name(self):
        self.assertEqual(pricing.compute_total([10, 5]), 18.0)
        self.assertEqual(pricing.compute_total([100], 0.5), 60.0)
        self.assertFalse(hasattr(pricing, "calc_total"))

    def test_callers(self):
        c = cart.Cart()
        c.add(10)
        c.add(5)
        self.assertEqual((c.total(), c.total(0.5)), (18.0, 9.0))
        self.assertEqual(invoice.invoice_lines([1, 2]), ["item 1: 1.00", "item 2: 2.00", "total: 3.60"])

    def test_old_name_gone(self):
        for p in glob.glob(os.path.join(HERE, "**", "*.py"), recursive=True):
            if os.path.basename(p).startswith("test_hidden_"):
                continue
            with open(p) as f:
                self.assertNotIn("calc_total", f.read(), p)


if __name__ == "__main__":
    unittest.main()
'''},
    "solution": {"pricing.py": '''TAX = 0.2


def compute_total(prices, discount=0.0):
    """The total of prices after a fractional discount, with tax, rounded to cents."""
    net = sum(prices) * (1 - discount)
    return round(net * (1 + TAX), 2)
''', "cart.py": '''from pricing import compute_total


class Cart:
    def __init__(self):
        self.prices = []

    def add(self, price):
        self.prices.append(price)

    def total(self, discount=0.0):
        return compute_total(self.prices, discount)
''', "invoice.py": '''import pricing


def invoice_lines(prices):
    """One line per price and a final total line (uses pricing.compute_total)."""
    lines = [f"item {i + 1}: {p:.2f}" for i, p in enumerate(prices)]
    lines.append(f"total: {pricing.compute_total(prices):.2f}")
    return lines
'''},
})

# 8 --------------------------------------------------------------------------------------------- an algorithm with edge cases
TASKS.append({
    "name": "intervals",
    "prompt": "merge() in intervals.py does not do what its docstring says. Fix it.",
    "files": {"intervals.py": '''def merge(intervals):
    """Merge a list of closed integer intervals (a, b) with a <= b, given in any order. Intervals that overlap or
    touch (the end of one equals the start of another) become one. Returns a new list of tuples sorted by start;
    the input is not modified. Raises ValueError for an interval with a > b."""
    out = []
    for a, b in intervals:
        if out and a < out[-1][1]:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out
'''},
    "hidden": {"test_hidden_intervals.py": hidden("intervals", '''
    def test_cases(self):
        m = intervals.merge
        self.assertEqual(m([]), [])
        self.assertEqual(m([(1, 3), (2, 6), (8, 10)]), [(1, 6), (8, 10)])
        self.assertEqual(m([(8, 10), (1, 3), (2, 6)]), [(1, 6), (8, 10)])
        self.assertEqual(m([(1, 2), (2, 3)]), [(1, 3)])
        self.assertEqual(m([(1, 10), (2, 3)]), [(1, 10)])
        self.assertEqual(m([(5, 5), (1, 1)]), [(1, 1), (5, 5)])
        self.assertEqual(m([(1, 4), (0, 0), (3, 5), (5, 9), (11, 12)]), [(0, 0), (1, 9), (11, 12)])
        self.assertEqual(m([[1, 2], [4, 5]]), [(1, 2), (4, 5)])

    def test_input_kept_and_errors(self):
        xs = [(3, 4), (1, 2)]
        intervals.merge(xs)
        self.assertEqual(xs, [(3, 4), (1, 2)])
        with self.assertRaises(ValueError):
            intervals.merge([(1, 2), (5, 4)])
''')},
    "solution": {"intervals.py": '''def merge(intervals):
    out = []
    for a, b in sorted(tuple(x) for x in intervals):
        if a > b:
            raise ValueError("interval with a > b")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out
'''},
})

# 9 --------------------------------------------------------------------------------------------- a small parser
TASKS.append({
    "name": "config",
    "prompt": "Implement parse_config() in config.py as its docstring describes.",
    "files": {"config.py": '''def parse_config(text):
    """Parse `key = value` lines into a dict.

    - Blank lines and lines whose first non-blank character is '#' are ignored.
    - Keys and values are stripped of surrounding whitespace; a value may contain '=' (only the first one splits).
    - A value made of an optional '-' and digits becomes an int; 'true' / 'false' (any case) become booleans;
      anything else stays a string (the empty string is allowed).
    - A key given twice keeps its last value.
    - Any other line (no '=', or an empty key) raises ValueError whose message contains 'line N', N being the
      1-based line number.
    """
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_config.py": hidden("config", '''
    def test_values(self):
        text = "# comment\\n\\nname = carthage\\nport=8080\\n  debug = TRUE \\nneg = -5\\nurl = http://x/?a=b\\nempty =\\n   # indented comment\\nport = 9090\\nratio = 1.5\\noff = False\\n"
        self.assertEqual(config.parse_config(text), {"name": "carthage", "port": 9090, "debug": True, "neg": -5,
                                                     "url": "http://x/?a=b", "empty": "", "ratio": "1.5", "off": False})

    def test_types_are_exact(self):
        d = config.parse_config("a = 1\\nb = true\\nc = -\\nd = 0012")
        self.assertIs(type(d["a"]), int)
        self.assertIs(d["b"], True)
        self.assertEqual((d["c"], d["d"]), ("-", 12))

    def test_empty(self):
        self.assertEqual(config.parse_config(""), {})

    def test_errors(self):
        for text, n in [("a = 1\\nnonsense\\n", 2), ("= 3", 1), ("\\n\\n# c\\nx\\n", 4)]:
            with self.assertRaises(ValueError) as cm:
                config.parse_config(text)
            self.assertIn(f"line {n}", str(cm.exception))
''')},
    "solution": {"config.py": '''import re


def parse_config(text):
    out = {}
    for n, line in enumerate(text.split("\\n"), 1):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        key, eq, value = s.partition("=")
        key, value = key.strip(), value.strip()
        if not eq or not key:
            raise ValueError(f"line {n}: expected key = value")
        if re.fullmatch(r"-?[0-9]+", value):
            out[key] = int(value)
        elif value.lower() in ("true", "false"):
            out[key] = value.lower() == "true"
        else:
            out[key] = value
    return out
'''},
})

# 10 -------------------------------------------------------------------------------------------- make failing tests pass
TASKS.append({
    "name": "inventory",
    "prompt": "Two tests in test_inventory.py fail. Fix inventory.py so that the whole suite passes. Do not edit "
              "test_inventory.py.",
    "files": {"inventory.py": '''class Inventory:
    """Item counts. An item whose count reaches zero is no longer listed."""

    def __init__(self):
        self.items = {}

    def add(self, name, qty=1):
        if qty <= 0:
            raise ValueError("qty must be positive")
        self.items[name] = self.items.get(name, 0) + qty

    def remove(self, name, qty=1):
        """Take qty of an item out. Raises KeyError for an unknown item and ValueError when qty is not positive
        or more than what is in stock (the stock is then left unchanged)."""
        self.items[name] -= qty

    def count(self, name):
        return self.items.get(name, 0)

    def names(self):
        return sorted(self.items)
''', "test_inventory.py": '''import unittest

from inventory import Inventory


class InventoryTest(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory()
        self.inv.add("bolt", 5)

    def test_remove(self):
        self.inv.remove("bolt", 2)
        self.assertEqual(self.inv.count("bolt"), 3)

    def test_remove_too_many(self):
        with self.assertRaises(ValueError):
            self.inv.remove("bolt", 6)
        self.assertEqual(self.inv.count("bolt"), 5)

    def test_remove_all_unlists(self):
        self.inv.remove("bolt", 5)
        self.assertEqual(self.inv.names(), [])


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_inventory.py": '''import unittest

from inventory import Inventory


class Hidden(unittest.TestCase):
    def setUp(self):
        self.inv = Inventory()
        self.inv.add("bolt", 5)
        self.inv.add("nut", 1)

    def test_remove(self):
        self.inv.remove("bolt", 2)
        self.inv.remove("nut")
        self.assertEqual((self.inv.count("bolt"), self.inv.count("nut"), self.inv.names()), (3, 0, ["bolt"]))

    def test_errors_leave_stock(self):
        for qty in (6, 0, -1):
            with self.assertRaises(ValueError):
                self.inv.remove("bolt", qty)
        with self.assertRaises(KeyError):
            self.inv.remove("washer")
        self.assertEqual((self.inv.count("bolt"), self.inv.names()), (5, ["bolt", "nut"]))

    def test_add_after_unlisting(self):
        self.inv.remove("nut")
        self.inv.add("nut", 2)
        self.assertEqual(self.inv.count("nut"), 2)


if __name__ == "__main__":
    unittest.main()
''', "test_inventory.py": None},  # None: the visible file must be byte-identical to the original
    "solution": {"inventory.py": '''class Inventory:
    def __init__(self):
        self.items = {}

    def add(self, name, qty=1):
        if qty <= 0:
            raise ValueError("qty must be positive")
        self.items[name] = self.items.get(name, 0) + qty

    def remove(self, name, qty=1):
        if name not in self.items:
            raise KeyError(name)
        if qty <= 0 or qty > self.items[name]:
            raise ValueError("bad qty")
        self.items[name] -= qty
        if not self.items[name]:
            del self.items[name]

    def count(self, name):
        return self.items.get(name, 0)

    def names(self):
        return sorted(self.items)
'''},
})

# 11 -------------------------------------------------------------------------------------------- a spec the code half meets
TASKS.append({
    "name": "wordfreq",
    "prompt": "top_words() in wordfreq.py does not follow its docstring (case, punctuation and the order of ties "
              "are wrong). Fix it.",
    "files": {"wordfreq.py": '''from collections import Counter


def top_words(text, n):
    """The n most frequent words of text as (word, count) pairs, most frequent first; words with equal counts are
    in alphabetical order. Words are maximal runs of ASCII letters and apostrophes, compared in lower case
    ("Don't" and "don't" are one word); everything else separates words. n <= 0 gives an empty list."""
    return Counter(text.split()).most_common(n)
'''},
    "hidden": {"test_hidden_wordfreq.py": hidden("wordfreq", '''
    def test_cases(self):
        t = wordfreq.top_words
        self.assertEqual(t("the cat and the hat. The END, the end!", 2), [("the", 4), ("end", 2)])
        self.assertEqual(t("b a c a b c", 3), [("a", 2), ("b", 2), ("c", 2)])
        self.assertEqual(t("Don't stop; don't-stop 42 times", 10), [("don't", 2), ("stop", 2), ("times", 1)])
        self.assertEqual(t("zeta alpha", 5), [("alpha", 1), ("zeta", 1)])
        self.assertEqual(t("", 3), [])
        self.assertEqual(t("a b c", 0), [])
        self.assertEqual(t("a b c", -1), [])
        self.assertEqual(t("x1y x_y", 1), [("x", 2)])
''')},
    "solution": {"wordfreq.py": '''import re
from collections import Counter


def top_words(text, n):
    if n <= 0:
        return []
    c = Counter(w.lower() for w in re.findall(r"[A-Za-z']+", text))
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
'''},
})

# 12 -------------------------------------------------------------------------------------------- recursion over a structure
TASKS.append({
    "name": "flatten",
    "prompt": "Implement flatten() and unflatten() in flat.py as their docstrings describe.",
    "files": {"flat.py": '''def flatten(d, sep="."):
    """Flatten nested dicts: flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}.
    Only dicts are descended into (lists and other values are kept as they are); an empty nested dict is kept as
    an empty dict value. Keys are strings; a key that contains sep raises ValueError. The input is not modified."""
    raise NotImplementedError


def unflatten(d, sep="."):
    """The inverse of flatten: unflatten(flatten(x)) == x for every x that flatten accepts."""
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_flat.py": hidden("flat", '''
    def test_flatten(self):
        x = {"a": {"b": 1, "c": {"d": 2}}, "e": 3, "f": [1, {"g": 2}], "h": {}}
        self.assertEqual(flat.flatten(x), {"a.b": 1, "a.c.d": 2, "e": 3, "f": [1, {"g": 2}], "h": {}})
        self.assertEqual(x, {"a": {"b": 1, "c": {"d": 2}}, "e": 3, "f": [1, {"g": 2}], "h": {}})
        self.assertEqual(flat.flatten({}), {})
        self.assertEqual(flat.flatten({"a": {"b": 1}}, sep="/"), {"a/b": 1})

    def test_key_with_sep(self):
        with self.assertRaises(ValueError):
            flat.flatten({"a.b": 1})
        with self.assertRaises(ValueError):
            flat.flatten({"a": {"x/y": 1}}, sep="/")
        self.assertEqual(flat.flatten({"a.b": 1}, sep="/"), {"a.b": 1})

    def test_round_trip(self):
        for x in [{}, {"a": 1}, {"a": {"b": {"c": {"d": None}}}}, {"a": {"b": 1, "c": {"d": 2}}, "e": 3, "h": {}},
                  {"k": {"l": [1, 2]}, "m": {"n": {}}}]:
            self.assertEqual(flat.unflatten(flat.flatten(x)), x)
            self.assertEqual(flat.unflatten(flat.flatten(x, sep="/"), sep="/"), x)
''')},
    "solution": {"flat.py": '''def flatten(d, sep="."):
    out = {}
    for k, v in d.items():
        if sep in k:
            raise ValueError(f"key {k!r} contains the separator")
        if isinstance(v, dict) and v:
            for k2, v2 in flatten(v, sep).items():
                out[k + sep + k2] = v2
        else:
            out[k] = v
    return out


def unflatten(d, sep="."):
    out = {}
    for k, v in d.items():
        parts = k.split(sep)
        cur = out
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = v
    return out
'''},
})

# the set's identity: any change of a prompt, a file or a hidden test is another suite (runs compare only within one)
SUITE_SHA256 = hashlib.sha256(json.dumps(
    [{k: t[k] for k in ("name", "prompt", "files", "hidden")} for t in TASKS], sort_keys=True).encode()).hexdigest()
