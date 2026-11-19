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

# the 12 tasks above are the continuity subset (N5 G382): they are the whole suite 05609ab9..., kept unchanged and
# first, so a run of the larger suite also reports its passes on them (CONTINUITY and CONTINUITY_SHA256 below)
CONTINUITY_COUNT = 12

# 13 -------------------------------------------------------------------------------------------- a pair of inverse functions
TASKS.append({
    "name": "rle",
    "prompt": "Implement encode() and decode() in rle.py as their docstrings describe.",
    "files": {"rle.py": '''def encode(s):
    """Run-length encode a string: each run of one character becomes its length followed by the character, the
    length left out when it is 1. encode("aaabccdddd") == "3ab2c4d"; encode("") == "". Raises ValueError when s
    contains an ASCII digit."""
    raise NotImplementedError


def decode(s):
    """The inverse of encode: decode("3ab2c4d") == "aaabccdddd"; a length may have several digits and an explicit
    1 is accepted ("1a" gives "a"). Raises ValueError when s ends with a digit or a length is 0."""
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_rle.py": hidden("rle", '''
    def test_encode(self):
        for s, want in [("aaabccdddd", "3ab2c4d"), ("", ""), ("abc", "abc"), ("a" * 12, "12a"), ("aabaa", "2ab2a"),
                        ("x  y", "x2 y"), ("zz", "2z"), ("Aa", "Aa")]:
            self.assertEqual(rle.encode(s), want, s)
        for s in ["a1", "7", "ab0c"]:
            with self.assertRaises(ValueError, msg=s):
                rle.encode(s)

    def test_decode(self):
        for s, want in [("3ab2c4d", "aaabccdddd"), ("", ""), ("abc", "abc"), ("12a", "a" * 12), ("1a", "a"),
                        ("2 x", "  x"), ("10x2y", "x" * 10 + "yy")]:
            self.assertEqual(rle.decode(s), want, s)
        for s in ["3", "a3", "0a", "2a0b", "a10"]:
            with self.assertRaises(ValueError, msg=s):
                rle.decode(s)

    def test_round_trip(self):
        for s in ["", "a", "hello  world", "aaaaaaaaaaaaaaaaaaaaaaabbbbbbbbbbbbc", "-- ==", "\\n\\n\\tx"]:
            self.assertEqual(rle.decode(rle.encode(s)), s)
''')},
    "solution": {"rle.py": '''from itertools import groupby


def encode(s):
    if any(c in "0123456789" for c in s):
        raise ValueError("encode: a digit in the input")
    runs = [(c, len(list(g))) for c, g in groupby(s)]
    return "".join((str(n) if n > 1 else "") + c for c, n in runs)


def decode(s):
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] in "0123456789":
            j += 1
        n = int(s[i:j]) if j > i else 1
        if j == len(s) or n == 0:
            raise ValueError("decode: a length without a character, or 0")
        out.append(s[j] * n)
        i = j + 1
    return "".join(out)
'''},
})

# 14 -------------------------------------------------------------------------------------------- parse and format text
TASKS.append({
    "name": "duration",
    "prompt": "Implement parse_duration() and format_duration() in duration.py as their docstrings describe.",
    "files": {"duration.py": '''def parse_duration(s):
    """The seconds in a duration such as "45s", "1h30m" or "1d2h3m4s": one or more parts, each a non-negative
    integer followed by one of the units d, h, m, s (86400, 3600, 60, 1 seconds); the units come in that order
    and each at most once. A part may exceed its unit ("90m" is 5400). Raises ValueError for any other string
    ("", "5", "1m1h", "1h1h", "1.5h", " 1h", "-1h", "1H")."""
    raise NotImplementedError


def format_duration(n):
    """The duration of n >= 0 whole seconds in that form with the largest units possible and no zero part:
    format_duration(5400) == "1h30m"; format_duration(90061) == "1d1h1m1s"; format_duration(0) == "0s".
    Raises ValueError when n < 0."""
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_duration.py": hidden("duration", '''
    def test_parse(self):
        for s, want in [("45s", 45), ("1h30m", 5400), ("1d2h3m4s", 93784), ("90m", 5400), ("0s", 0), ("2d", 172800),
                        ("1d1s", 86401), ("10h", 36000), ("3m0s", 180)]:
            self.assertEqual(duration.parse_duration(s), want, s)

    def test_parse_errors(self):
        for s in ["", "5", "1m1h", "1h1h", "1.5h", " 1h", "-1h", "1H", "h", "1h 30m", "1w", "1h30", "s1"]:
            with self.assertRaises(ValueError, msg=repr(s)):
                duration.parse_duration(s)

    def test_format(self):
        for n, want in [(5400, "1h30m"), (90061, "1d1h1m1s"), (0, "0s"), (59, "59s"), (60, "1m"), (86400, "1d"),
                        (3601, "1h1s"), (200000, "2d7h33m20s")]:
            self.assertEqual(duration.format_duration(n), want, n)
        with self.assertRaises(ValueError):
            duration.format_duration(-1)

    def test_round_trip(self):
        for n in [0, 1, 61, 3599, 3600, 86399, 86400, 123456, 987654]:
            self.assertEqual(duration.parse_duration(duration.format_duration(n)), n)
''')},
    "solution": {"duration.py": '''import re

UNITS = [("d", 86400), ("h", 3600), ("m", 60), ("s", 1)]


def parse_duration(s):
    m = re.fullmatch("".join(f"(?:([0-9]+){name})?" for name, _ in UNITS), s)
    if not m or not s:
        raise ValueError(f"not a duration: {s!r}")
    return sum(int(g) * size for g, (_, size) in zip(m.groups(), UNITS) if g)


def format_duration(n):
    if n < 0:
        raise ValueError("format_duration: n >= 0")
    out = []
    for name, size in UNITS:
        if n >= size:
            out.append(f"{n // size}{name}")
            n %= size
    return "".join(out) or "0s"
'''},
})

# 15 -------------------------------------------------------------------------------------------- a search with two bugs
TASKS.append({
    "name": "binsearch",
    "prompt": "find_first() in search.py sometimes misses a value that is in the list, and with repeated values it "
              "does not always return the first one. Fix it.",
    "files": {"search.py": '''def find_first(xs, x):
    """The index of the first occurrence of x in the sorted list xs, or -1 when x is not in it."""
    lo, hi = 0, len(xs) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] == x:
            return mid
        if xs[mid] < x:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1
''', "test_search.py": '''import unittest

import search


class SearchTest(unittest.TestCase):
    def test_found(self):
        self.assertEqual(search.find_first([1, 3, 5, 7, 9], 5), 2)

    def test_absent(self):
        self.assertEqual(search.find_first([1, 3, 5], 4), -1)


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_search.py": hidden("search", '''
    def test_every_position(self):
        xs = [1, 3, 5, 7, 9, 11]
        for n in range(len(xs) + 1):
            for i, x in enumerate(xs[:n]):
                self.assertEqual(search.find_first(xs[:n], x), i, (n, x))

    def test_absent(self):
        self.assertEqual(search.find_first([], 1), -1)
        for x in (0, 2, 4, 6, 8):
            self.assertEqual(search.find_first([1, 3, 5, 7], x), -1, x)
        self.assertEqual(search.find_first([2], 3), -1)

    def test_first_of_equals(self):
        self.assertEqual(search.find_first([1, 2, 2, 2, 3], 2), 1)
        self.assertEqual(search.find_first([5, 5, 5, 5, 5, 5, 5], 5), 0)
        self.assertEqual(search.find_first([1, 1, 2, 2, 3, 3, 3, 3], 3), 4)
        self.assertEqual(search.find_first(["a", "b", "b"], "b"), 1)
''')},
    "solution": {"search.py": '''from bisect import bisect_left


def find_first(xs, x):
    i = bisect_left(xs, x)
    return i if i < len(xs) and xs[i] == x else -1
'''},
})

# 16 -------------------------------------------------------------------------------------------- a class with indexing
TASKS.append({
    "name": "ringbuffer",
    "prompt": "Implement the RingBuffer class in ring.py as its docstrings describe.",
    "files": {"ring.py": '''class RingBuffer:
    """The last `capacity` items appended. Once it is full, each append drops the oldest item."""

    def __init__(self, capacity):
        """Raises ValueError when capacity < 1."""
        raise NotImplementedError

    def append(self, item):
        raise NotImplementedError

    def __len__(self):
        """The number of items held (at most capacity)."""
        raise NotImplementedError

    def __getitem__(self, i):
        """Item i counted from the oldest (0 is the oldest); a negative i counts from the newest (-1 is the
        newest). Raises IndexError when there is no such item."""
        raise NotImplementedError

    def to_list(self):
        """A new list of the items, oldest first."""
        raise NotImplementedError
'''},
    "hidden": {"test_hidden_ring.py": hidden("ring", '''
    def test_fill_and_wrap(self):
        r = ring.RingBuffer(3)
        self.assertEqual((len(r), r.to_list()), (0, []))
        r.append("a")
        r.append("b")
        self.assertEqual((len(r), r.to_list()), (2, ["a", "b"]))
        for x in "cdefgh":
            r.append(x)
        self.assertEqual((len(r), r.to_list()), (3, ["f", "g", "h"]))

    def test_index(self):
        r = ring.RingBuffer(3)
        for x in range(5):
            r.append(x)
        self.assertEqual((r[0], r[1], r[2], r[-1], r[-3]), (2, 3, 4, 4, 2))
        for i in (3, -4, 100):
            with self.assertRaises(IndexError):
                r[i]
        with self.assertRaises(IndexError):
            ring.RingBuffer(2)[0]

    def test_capacity(self):
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                ring.RingBuffer(bad)
        r = ring.RingBuffer(1)
        r.append(1)
        r.append(2)
        self.assertEqual((len(r), r[0], r[-1], r.to_list()), (1, 2, 2, [2]))

    def test_to_list_is_a_copy(self):
        r = ring.RingBuffer(2)
        r.append(1)
        r.to_list().append(99)
        self.assertEqual(r.to_list(), [1])
''')},
    "solution": {"ring.py": '''class RingBuffer:
    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity >= 1")
        self.capacity, self.items = capacity, []

    def append(self, item):
        self.items.append(item)
        del self.items[:-self.capacity]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def to_list(self):
        return list(self.items)
'''},
})

# 17 -------------------------------------------------------------------------------------------- a script with exit statuses
TASKS.append({
    "name": "grep",
    "prompt": "Finish find.py: it must do what its module docstring says. notes.txt is an example input.",
    "files": {"find.py": '''"""Usage: python3 find.py WORD FILE

Print every line of FILE that contains WORD (as a substring, letter case ignored), each as `N:LINE`, N being the
1-based number of the line in FILE. Nothing else is printed. The exit status is 0 when at least one line was
printed and 1 when none was. With any other number of arguments or a file that cannot be read, print a message
to stderr and exit with status 2.
"""
import sys


def main(argv):
    # TODO
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
''', "notes.txt": "Buy milk\nCall the bank\nmilk the cow\n"},
    "hidden": {"test_hidden_find.py": '''import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


def run(*args):
    return subprocess.run([sys.executable, os.path.join(HERE, "find.py"), *args], capture_output=True, text=True,
                          timeout=30)


class Hidden(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = os.path.join(self.dir.name, "in.txt")
        with open(self.path, "w") as f:
            f.write("Buy milk\\nCall the bank\\n\\nMILKY way\\nno match here\\nsoy-milk")

    def test_matches(self):
        r = run("milk", self.path)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.split("\\n"), ["1:Buy milk", "4:MILKY way", "6:soy-milk", ""])
        r = run("THE", self.path)
        self.assertEqual((r.returncode, r.stdout), (0, "2:Call the bank\\n"))

    def test_no_match(self):
        r = run("cheese", self.path)
        self.assertEqual((r.returncode, r.stdout), (1, ""))

    def test_errors(self):
        for args in [(), ("milk",), ("milk", self.path, "extra"), ("milk", "/nonexistent/file.txt")]:
            r = run(*args)
            self.assertEqual((r.returncode, r.stdout), (2, ""), args)
            self.assertTrue(r.stderr.strip())


if __name__ == "__main__":
    unittest.main()
'''},
    "solution": {"find.py": '''import sys


def main(argv):
    if len(argv) != 3:
        print("usage: find.py WORD FILE", file=sys.stderr)
        return 2
    try:
        with open(argv[2]) as f:
            lines = f.read().splitlines()
    except OSError as e:
        print(e, file=sys.stderr)
        return 2
    found = [f"{n}:{line}" for n, line in enumerate(lines, 1) if argv[1].lower() in line.lower()]
    for line in found:
        print(line)
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''},
})

# 18 -------------------------------------------------------------------------------------------- a new optional argument
TASKS.append({
    "name": "unique",
    "prompt": "Add an optional argument key (default None) to unique() in seqs.py: a function of one item; two items "
              "are duplicates when their keys are equal, and the first of them is kept. Without key it must behave "
              "as it does now.",
    "files": {"seqs.py": '''def unique(items):
    """The items of an iterable in their first-seen order, without duplicates, as a new list."""
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out
''', "test_seqs.py": '''import unittest

import seqs


class SeqsTest(unittest.TestCase):
    def test_unique(self):
        self.assertEqual(seqs.unique([3, 1, 3, 2, 1]), [3, 1, 2])


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_seqs.py": hidden("seqs", '''
    def test_key(self):
        self.assertEqual(seqs.unique(["b", "A", "a", "B", "c"], key=str.lower), ["b", "A", "c"])
        self.assertEqual(seqs.unique(["one", "two", "three", "four", "six"], key=len), ["one", "three", "four"])
        self.assertEqual(seqs.unique([(1, "x"), (2, "y"), (1, "z")], key=lambda p: p[0]), [(1, "x"), (2, "y")])
        self.assertEqual(seqs.unique([], key=len), [])

    def test_without_key(self):
        self.assertEqual(seqs.unique([3, 1, 3, 2, 1]), [3, 1, 2])
        self.assertEqual(seqs.unique(["b", "A", "a", "B"], key=None), ["b", "A", "a", "B"])
        self.assertEqual(seqs.unique(iter("abracadabra")), ["a", "b", "r", "c", "d"])

    def test_input_kept(self):
        xs = ["a", "A"]
        out = seqs.unique(xs, key=str.upper)
        self.assertEqual((xs, out), (["a", "A"], ["a"]))
        self.assertIsNot(seqs.unique(xs), xs)
''')},
    "solution": {"seqs.py": '''def unique(items, key=None):
    """The items of an iterable in their first-seen order, without duplicates (by key(item) when key is given),
    as a new list."""
    seen, out = set(), []
    for x in items:
        k = x if key is None else key(x)
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out
'''},
})

# 19 -------------------------------------------------------------------------------------------- move a function to a new module
TASKS.append({
    "name": "movefn",
    "prompt": "Move the function parse_date from utils.py into a new module dates.py and update every use of it. "
              "utils.py must no longer define or import parse_date, and behaviour must not change.",
    "files": {"utils.py": '''def clamp(x, lo, hi):
    """x limited to the range lo..hi."""
    return max(lo, min(hi, x))


def parse_date(s):
    """(year, month, day) of a date written YYYY-MM-DD."""
    y, m, d = s.split("-")
    return int(y), int(m), int(d)
''', "report.py": '''from utils import clamp, parse_date


def quarter(s):
    """The quarter (1 to 4) of a date written YYYY-MM-DD."""
    return clamp((parse_date(s)[1] + 2) // 3, 1, 4)
''', "schedule.py": '''import utils


def same_month(a, b):
    """Whether two dates written YYYY-MM-DD are in the same month of the same year."""
    return utils.parse_date(a)[:2] == utils.parse_date(b)[:2]


def day_of_month(s, last=28):
    """The day of a date written YYYY-MM-DD, at most `last`."""
    return utils.clamp(utils.parse_date(s)[2], 1, last)
''', "test_report.py": '''import unittest

import report


class ReportTest(unittest.TestCase):
    def test_quarter(self):
        self.assertEqual(report.quarter("2026-05-17"), 2)


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_movefn.py": '''import unittest

import dates
import report
import schedule
import utils


class Hidden(unittest.TestCase):
    def test_moved(self):
        self.assertEqual(dates.parse_date("2026-11-14"), (2026, 11, 14))
        self.assertEqual(dates.parse_date("1999-01-02"), (1999, 1, 2))
        self.assertFalse(hasattr(utils, "parse_date"))

    def test_utils_kept(self):
        self.assertEqual((utils.clamp(5, 1, 3), utils.clamp(-5, 1, 3), utils.clamp(2, 1, 3)), (3, 1, 2))

    def test_callers(self):
        self.assertEqual([report.quarter(f"2026-{m:02d}-01") for m in (1, 3, 4, 9, 10, 12)], [1, 1, 2, 3, 4, 4])
        self.assertTrue(schedule.same_month("2026-05-01", "2026-05-31"))
        self.assertFalse(schedule.same_month("2026-05-01", "2025-05-01"))
        self.assertEqual((schedule.day_of_month("2026-05-31"), schedule.day_of_month("2026-05-09", 30)), (28, 9))


if __name__ == "__main__":
    unittest.main()
'''},
    "solution": {"utils.py": '''def clamp(x, lo, hi):
    """x limited to the range lo..hi."""
    return max(lo, min(hi, x))
''', "dates.py": '''def parse_date(s):
    """(year, month, day) of a date written YYYY-MM-DD."""
    y, m, d = s.split("-")
    return int(y), int(m), int(d)
''', "report.py": '''from dates import parse_date
from utils import clamp


def quarter(s):
    """The quarter (1 to 4) of a date written YYYY-MM-DD."""
    return clamp((parse_date(s)[1] + 2) // 3, 1, 4)
''', "schedule.py": '''import dates
import utils


def same_month(a, b):
    """Whether two dates written YYYY-MM-DD are in the same month of the same year."""
    return dates.parse_date(a)[:2] == dates.parse_date(b)[:2]


def day_of_month(s, last=28):
    """The day of a date written YYYY-MM-DD, at most `last`."""
    return utils.clamp(dates.parse_date(s)[2], 1, last)
'''},
})

# 20 -------------------------------------------------------------------------------------------- add an error path
TASKS.append({
    "name": "validate",
    "prompt": "make_user() in users.py accepts anything. Make it raise users.ValidationError, a new subclass of "
              "ValueError whose attribute `field` is the name of the offending key, as the docstring now requires.",
    "files": {"users.py": '''def make_user(d):
    """A user record {"name": ..., "age": ...} from the dict d (its other keys are dropped).

    Raises ValidationError with field == "name" when name is missing, is not a str, or is empty or only
    whitespace; with field == "age" when age is missing, is not an int (a bool does not count as an int), or is
    outside 0..150. name is checked before age. Valid values are returned unchanged.
    """
    return {"name": d["name"], "age": d["age"]}
''', "test_users.py": '''import unittest

import users


class UsersTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(users.make_user({"name": "Ada", "age": 36, "admin": True}), {"name": "Ada", "age": 36})


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_users.py": hidden("users", '''
    def field(self, d):
        with self.assertRaises(users.ValidationError, msg=d) as cm:
            users.make_user(d)
        return cm.exception.field

    def test_valid(self):
        self.assertEqual(users.make_user({"name": "Ada", "age": 36, "admin": True}), {"name": "Ada", "age": 36})
        self.assertEqual(users.make_user({"name": " Bo ", "age": 0}), {"name": " Bo ", "age": 0})
        self.assertEqual(users.make_user({"age": 150, "name": "x"}), {"name": "x", "age": 150})
        self.assertTrue(issubclass(users.ValidationError, ValueError))

    def test_name(self):
        for d in [{"age": 3}, {"name": None, "age": 3}, {"name": 7, "age": 3}, {"name": "", "age": 3},
                  {"name": " \\t", "age": 3}, {}, {"name": "", "age": "old"}, {"name": ["Ada"]}]:
            self.assertEqual(self.field(d), "name")

    def test_age(self):
        for age in ["36", 36.0, None, True, -1, 151]:
            self.assertEqual(self.field({"name": "Ada", "age": age}), "age")
        self.assertEqual(self.field({"name": "Ada"}), "age")
''')},
    "solution": {"users.py": '''class ValidationError(ValueError):
    def __init__(self, field, message):
        super().__init__(f"{field}: {message}")
        self.field = field


def make_user(d):
    name, age = d.get("name"), d.get("age")
    if not isinstance(name, str) or not name.strip():
        raise ValidationError("name", "a non-blank string is required")
    if type(age) is not int or not 0 <= age <= 150:
        raise ValidationError("age", "an integer from 0 to 150 is required")
    return {"name": name, "age": age}
'''},
})

# 21 -------------------------------------------------------------------------------------------- a rule check with gaps
TASKS.append({
    "name": "winner",
    "prompt": "winner() in board.py does not do what its docstring says (test_board.py passes all the same). Fix it.",
    "files": {"board.py": '''def winner(board):
    """The state of a tic-tac-toe board given as a list of 3 strings of 3 characters, each 'X', 'O' or '.':
    'X' or 'O' when that player has three in a line (a row, a column or either diagonal), 'draw' when the board
    is full and nobody has, None otherwise. Raises ValueError when the board is not 3 rows of 3 such characters."""
    lines = list(board) + ["".join(row[i] for row in board) for i in range(3)]
    lines.append("".join(board[i][i] for i in range(3)))
    for line in lines:
        if line[0] != "." and line == line[0] * 3:
            return line[0]
    if "." not in board:
        return "draw"
    return None
''', "test_board.py": '''import unittest

import board


class BoardTest(unittest.TestCase):
    def test_row(self):
        self.assertEqual(board.winner(["XXX", "OO.", "..."]), "X")

    def test_draw(self):
        self.assertEqual(board.winner(["XOX", "XOO", "OXX"]), "draw")


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_board.py": hidden("board", '''
    def test_lines(self):
        for b, want in [(["XXX", "OO.", "..."], "X"), (["X.X", "OOO", "X.."], "O"), (["..O", "XXO", "X.O"], "O"),
                        (["XO.", "XO.", "X.."], "X"), (["XO.", "OX.", "..X"], "X"), (["X.O", "XO.", "O.X"], "O"),
                        (["OXX", "XOX", "XXO"], "O"), (["XOO", "OXO", "XXX"], "X")]:
            self.assertEqual(board.winner(b), want, b)

    def test_draw_and_unfinished(self):
        self.assertEqual(board.winner(["XOX", "XOO", "OXX"]), "draw")
        for b in [["...", "...", "..."], ["XOX", "XOO", "OX."], ["XO.", ".X.", "O.."], ["OXO", "XXO", "XO."]]:
            self.assertIsNone(board.winner(b), b)

    def test_invalid(self):
        for b in [[], ["XOX", "XOO"], ["XO", "XO.", "..."], ["XOX", "XOO", "OXXX"], ["XOx", "...", "..."],
                  ["XO ", "...", "..."], ["...", "...", "...", "..."], ["XO?", "XXX", "..."]]:
            with self.assertRaises(ValueError, msg=b):
                board.winner(b)
''')},
    "solution": {"board.py": '''def winner(board):
    if len(board) != 3 or any(len(row) != 3 or set(row) - set("XO.") for row in board):
        raise ValueError("a board is 3 rows of 3 characters X, O or .")
    lines = list(board) + ["".join(row[i] for row in board) for i in range(3)]
    lines.append("".join(board[i][i] for i in range(3)))
    lines.append("".join(board[i][2 - i] for i in range(3)))
    for line in lines:
        if line[0] != "." and line == line[0] * 3:
            return line[0]
    if "." not in "".join(board):
        return "draw"
    return None
'''},
})

# 22 -------------------------------------------------------------------------------------------- a greedy text algorithm
TASKS.append({
    "name": "wrap",
    "prompt": "Implement wrap() in wrap.py as its docstring describes.",
    "files": {"wrap.py": '''def wrap(text, width):
    """Split text into lines of at most `width` characters, returned as a list of strings.

    Words are the maximal runs of non-whitespace characters (a hyphen does not end a word). The words of a line
    are joined by one space, and each line takes as many of the next words as fit. A word longer than width is
    never split: it is a line of its own. A text without any word gives []. Raises ValueError when width < 1.
    wrap("the quick brown fox", 10) == ["the quick", "brown fox"].
    """
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_wrap.py": hidden("wrap", '''
    def test_greedy(self):
        w = wrap.wrap
        self.assertEqual(w("the quick brown fox", 10), ["the quick", "brown fox"])
        self.assertEqual(w("the quick brown fox", 9), ["the quick", "brown fox"])
        self.assertEqual(w("the quick brown fox", 8), ["the", "quick", "brown", "fox"])
        self.assertEqual(w("aa bb", 5), ["aa bb"])
        self.assertEqual(w("aa bb", 4), ["aa", "bb"])
        self.assertEqual(w("a b c d e f", 3), ["a b", "c d", "e f"])
        self.assertEqual(w("one", 100), ["one"])

    def test_whitespace(self):
        self.assertEqual(wrap.wrap("  a \\n\\t b   c  ", 80), ["a b c"])
        self.assertEqual(wrap.wrap("a\\nb", 1), ["a", "b"])
        for text in ["", "   ", "\\n\\t"]:
            self.assertEqual(wrap.wrap(text, 5), [])

    def test_long_words(self):
        self.assertEqual(wrap.wrap("a extraordinary b", 5), ["a", "extraordinary", "b"])
        self.assertEqual(wrap.wrap("well-known fact", 6), ["well-known", "fact"])
        self.assertEqual(wrap.wrap("abcdef", 1), ["abcdef"])
        self.assertEqual(wrap.wrap("x abcdef y z", 3), ["x", "abcdef", "y z"])

    def test_width(self):
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                wrap.wrap("a b", bad)
''')},
    "solution": {"wrap.py": '''def wrap(text, width):
    if width < 1:
        raise ValueError("width >= 1")
    lines = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines
'''},
})

# 23 -------------------------------------------------------------------------------------------- format aligned text
TASKS.append({
    "name": "table",
    "prompt": "Implement format_table() in table.py as its docstring describes.",
    "files": {"table.py": '''def format_table(rows):
    """Format a table as a list of text lines. rows is a list of rows, each a list of strings; rows[0] is the header.

    - Every cell is padded with spaces to the width of the widest cell of its column, and the cells of a row are
      joined by ' | '.
    - A column is right-aligned when every cell below its header is an integer (digits with an optional leading
      '-'); any other column is left-aligned. Headers are aligned like their column.
    - The second line is a rule: for each column as many '-' as its width, joined by '-+-'.
    - No rows at all gives []; rows of different lengths raise ValueError.

    format_table([["name", "qty"], ["bolt", "5"], ["washer", "120"]]) ==
        ["name   | qty", "-------+----", "bolt   |   5", "washer | 120"]
    """
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_table.py": hidden("table", '''
    def test_example(self):
        self.assertEqual(table.format_table([["name", "qty"], ["bolt", "5"], ["washer", "120"]]),
                         ["name   | qty", "-------+----", "bolt   |   5", "washer | 120"])

    def test_alignment(self):
        rows = [["n", "item", "delta", "code"], ["1", "a", "-12", "7"], ["10", "bcd", "3", "x9"], ["100", "", "0", ""]]
        self.assertEqual(table.format_table(rows), ["  n | item | delta | code",
                                                    "----+------+-------+-----",
                                                    "  1 | a    |   -12 | 7   ",
                                                    " 10 | bcd  |     3 | x9  ",
                                                    "100 |      |     0 |     "])
        self.assertEqual(table.format_table([["a"], ["1.5"], ["22"]]), ["a  ", "---", "1.5", "22 "])
        self.assertEqual(table.format_table([["wide header", "x"], ["1", "-"]]),
                         ["wide header | x", "------------+--", "          1 | -"])

    def test_header_only_and_empty(self):
        self.assertEqual(table.format_table([["id", "name"]]), ["id | name", "---+-----"])
        self.assertEqual(table.format_table([]), [])

    def test_ragged(self):
        for rows in [[["a", "b"], ["1"]], [["a"], ["1", "2"]], [["a", "b"], ["1", "2"], ["1", "2", "3"]]]:
            with self.assertRaises(ValueError):
                table.format_table(rows)
''')},
    "solution": {"table.py": '''def is_int(s):
    return s.removeprefix("-").isascii() and s.removeprefix("-").isdigit()


def format_table(rows):
    if not rows:
        return []
    if any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("rows of different lengths")
    cols = list(zip(*rows))
    widths = [max(len(x) for x in c) for c in cols]
    right = [all(is_int(x) for x in c[1:]) for c in cols]

    def line(row):
        return " | ".join(x.rjust(w) if r else x.ljust(w) for x, w, r in zip(row, widths, right))

    return [line(rows[0]), "-+-".join("-" * w for w in widths), *(line(r) for r in rows[1:])]
'''},
})

# 24 -------------------------------------------------------------------------------------------- strings compared as numbers
TASKS.append({
    "name": "version",
    "prompt": "A test in test_version.py fails (python3 -m unittest). Fix version.py so that it behaves as its "
              "docstrings say. Do not edit test_version.py.",
    "files": {"version.py": '''def compare(a, b):
    """Compare two version strings, each one or more non-negative integers separated by dots ("2", "1.10.0"):
    -1, 0 or 1 as a is older than, the same as or newer than b. Parts compare as numbers, and missing parts
    count as 0 ("1.0" is the same as "1"). Raises ValueError for any other string ("", "1..2", "1.a", "-1", "1.")."""
    return (a > b) - (a < b)


def newest(versions):
    """The newest of a non-empty list of version strings; among equally new ones, the first."""
    return max(versions)
''', "test_version.py": '''import unittest

import version


class VersionTest(unittest.TestCase):
    def test_compare(self):
        self.assertEqual(version.compare("1.2", "1.3"), -1)
        self.assertEqual(version.compare("1.10", "1.9"), 1)

    def test_newest(self):
        self.assertEqual(version.newest(["1.0", "2.1", "2.0"]), "2.1")


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_version.py": hidden("version", '''
    def test_compare(self):
        for a, b, want in [("1.2", "1.3", -1), ("1.10", "1.9", 1), ("1.0", "1", 0), ("1", "1.0.0", 0), ("2", "10", -1),
                           ("1.0.1", "1", 1), ("1.2.3", "1.2.3", 0), ("0.9", "0.10", -1), ("1.01", "1.1", 0),
                           ("3", "2.99.99", 1), ("0", "0.0", 0)]:
            self.assertEqual(version.compare(a, b), want, (a, b))
            self.assertEqual(version.compare(b, a), -want, (b, a))

    def test_invalid(self):
        for bad in ["", "1..2", "1.a", "-1", "1.", ".1", "1.2-rc1", "v1", "1. 2"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                version.compare(bad, "1")
            with self.assertRaises(ValueError, msg=repr(bad)):
                version.compare("1", bad)

    def test_newest(self):
        self.assertEqual(version.newest(["1.0", "2.1", "2.0"]), "2.1")
        self.assertEqual(version.newest(["1.9", "1.10", "1.2"]), "1.10")
        self.assertEqual(version.newest(["1.0", "1", "0.5", "1.0.0"]), "1.0")
        self.assertEqual(version.newest(["7"]), "7")
'''), "test_version.py": None},  # None: the visible file must be byte-identical to the original
    "solution": {"version.py": '''def parts(v):
    ps = v.split(".")
    if not all(p.isascii() and p.isdigit() for p in ps):
        raise ValueError(f"not a version: {v!r}")
    ns = [int(p) for p in ps]
    while len(ns) > 1 and ns[-1] == 0:
        ns.pop()
    return ns


def compare(a, b):
    x, y = parts(a), parts(b)
    return (x > y) - (x < y)


def newest(versions):
    best = versions[0]
    for v in versions[1:]:
        if compare(v, best) > 0:
            best = v
    return best
'''},
})

# 25 -------------------------------------------------------------------------------------------- a class with history
TASKS.append({
    "name": "undo",
    "prompt": "Implement the Editor class in editor.py as its docstrings describe.",
    "files": {"editor.py": '''class Editor:
    """A text buffer with undo and redo. The attribute `text` is the current content ("" at first)."""

    def __init__(self):
        raise NotImplementedError

    def insert(self, s):
        """Append s to the text."""
        raise NotImplementedError

    def delete(self, n):
        """Remove the last n characters (everything when n exceeds the length). Raises ValueError when n < 0;
        the editor is then unchanged."""
        raise NotImplementedError

    def undo(self):
        """Revert the latest insert or delete that is not undone yet and return True; return False (and change
        nothing) when there is none."""
        raise NotImplementedError

    def redo(self):
        """Reapply the change reverted by the latest undo that is not redone yet and return True; return False
        when there is none. Any insert or delete discards the changes that could be redone."""
        raise NotImplementedError
'''},
    "hidden": {"test_hidden_editor.py": hidden("editor", '''
    def test_insert_delete(self):
        e = editor.Editor()
        self.assertEqual(e.text, "")
        e.insert("hello")
        e.insert(" world")
        self.assertEqual(e.text, "hello world")
        e.delete(6)
        self.assertEqual(e.text, "hello")
        e.delete(0)
        e.delete(99)
        self.assertEqual(e.text, "")

    def test_undo_redo(self):
        e = editor.Editor()
        self.assertEqual((e.undo(), e.redo(), e.text), (False, False, ""))
        e.insert("ab")
        e.insert("cd")
        e.delete(3)
        self.assertEqual(e.text, "a")
        self.assertEqual((e.undo(), e.text), (True, "abcd"))
        self.assertEqual((e.undo(), e.text), (True, "ab"))
        self.assertEqual((e.redo(), e.text), (True, "abcd"))
        self.assertEqual((e.redo(), e.text), (True, "a"))
        self.assertEqual((e.redo(), e.text), (False, "a"))
        self.assertEqual([e.undo(), e.undo(), e.undo(), e.undo()], [True, True, True, False])
        self.assertEqual(e.text, "")

    def test_a_change_discards_redo(self):
        e = editor.Editor()
        e.insert("a")
        e.insert("b")
        e.undo()
        e.insert("c")
        self.assertEqual((e.redo(), e.text), (False, "ac"))
        self.assertEqual((e.undo(), e.text), (True, "a"))
        e.undo()
        e.delete(1)
        self.assertEqual((e.redo(), e.text), (False, ""))

    def test_bad_delete_changes_nothing(self):
        e = editor.Editor()
        e.insert("abc")
        e.undo()
        with self.assertRaises(ValueError):
            e.delete(-1)
        self.assertEqual((e.text, e.redo(), e.text), ("", True, "abc"))
        self.assertEqual((e.undo(), e.undo()), (True, False))
''')},
    "solution": {"editor.py": '''class Editor:
    def __init__(self):
        self.text, self.done, self.undone = "", [], []

    def change(self, text):
        self.done.append(self.text)
        self.undone.clear()
        self.text = text

    def insert(self, s):
        self.change(self.text + s)

    def delete(self, n):
        if n < 0:
            raise ValueError("delete: n >= 0")
        self.change(self.text[:max(0, len(self.text) - n)])

    def undo(self):
        if not self.done:
            return False
        self.undone.append(self.text)
        self.text = self.done.pop()
        return True

    def redo(self):
        if not self.undone:
            return False
        self.done.append(self.text)
        self.text = self.undone.pop()
        return True
'''},
})

# 26 -------------------------------------------------------------------------------------------- a path mini-language
TASKS.append({
    "name": "getpath",
    "prompt": "Implement get_path() in paths.py as its docstring describes.",
    "files": {"paths.py": '''def get_path(data, path, default=None):
    """Look a value up in nested dicts and lists: get_path({"a": {"b": [10, {"c": 5}]}}, "a.b[1].c") == 5.

    - path is one or more steps separated by '.'; a step is a dict key (one or more characters other than
      '.', '[' and ']') followed by any number of list indexes written [N], N in decimal digits: "a", "a[0][2]".
    - The empty path gives data itself.
    - default is returned when a key is missing, an index is past the end of its list, or a step meets a value
      of the wrong kind (a key on a non-dict, an index on a non-list).
    - Any other path raises ValueError, whatever data is: "a..b", ".a", "a.", "a[", "a[x]", "a[-1]", "a[1]b", "[0]".
    """
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_paths.py": hidden("paths", '''
    DATA = {"a": {"b": [10, {"c": 5}], "none": None}, "m": [[1, 2], [3, [4, 5]]], "k y": {"z-1": 0}}

    def test_found(self):
        g = paths.get_path
        self.assertEqual(g(self.DATA, "a.b[1].c"), 5)
        self.assertEqual(g(self.DATA, "a.b[0]"), 10)
        self.assertEqual(g(self.DATA, "m[1][1][0]"), 4)
        self.assertEqual(g(self.DATA, "m[0]"), [1, 2])
        self.assertEqual(g(self.DATA, "k y.z-1", "d"), 0)
        self.assertIsNone(g(self.DATA, "a.none", "d"))
        self.assertIs(g(self.DATA, ""), self.DATA)
        self.assertEqual(g([1], "", "d"), [1])
        self.assertEqual(g({"a": [7]}, "a[00]"), 7)

    def test_default(self):
        g = paths.get_path
        self.assertIsNone(g(self.DATA, "x"))
        for path in ["x", "a.x", "a.b[2]", "a.b[0].c", "a[0]", "m[0][5]", "m.x", "a.b[1].c.d", "a.b[1].c[0]",
                     "a.none.x"]:
            self.assertEqual(g(self.DATA, path, "d"), "d", path)
        self.assertEqual(g([1, 2], "a", "d"), "d")
        self.assertEqual(g("text", "a[0]", "d"), "d")

    def test_malformed(self):
        for path in ["a..b", ".a", "a.", "a[", "a[x]", "a[-1]", "a[1]b", "[0]", "a]", "a[]", "a.[0]", "."]:
            with self.assertRaises(ValueError, msg=path):
                paths.get_path(self.DATA, path)
            with self.assertRaises(ValueError, msg=path):
                paths.get_path({}, path, "d")
''')},
    "solution": {"paths.py": '''import re


def get_path(data, path, default=None):
    steps = []
    for part in path.split(".") if path else []:
        m = re.fullmatch(r"([^.\\[\\]]+)((?:\\[[0-9]+\\])*)", part)
        if not m:
            raise ValueError(f"malformed path: {path!r}")
        steps += [m.group(1), *(int(n) for n in re.findall("[0-9]+", m.group(2)))]
    for step in steps:
        if isinstance(step, int):
            if not isinstance(data, list) or step >= len(data):
                return default
        elif not isinstance(data, dict) or step not in data:
            return default
        data = data[step]
    return data
'''},
})

# 27 -------------------------------------------------------------------------------------------- dates from the standard library
TASKS.append({
    "name": "weekdays",
    "prompt": "Implement weekdays_between() in days.py as its docstring describes.",
    "files": {"days.py": '''def weekdays_between(start, end):
    """The number of weekdays (Monday to Friday) from the date start to the date end, both included; the dates
    are strings written YYYY-MM-DD. 0 when end is before start. weekdays_between("2026-11-13", "2026-11-16") == 2
    (a Friday and the Monday after it). Raises ValueError when either string is not a real date in that form
    ("2026-02-30", "2026-13-01", "13/11/2026", "")."""
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_days.py": hidden("days", '''
    def test_counts(self):
        for start, end, want in [("2026-11-13", "2026-11-16", 2), ("2026-11-09", "2026-11-13", 5),
                                 ("2026-11-09", "2026-11-15", 5), ("2026-11-14", "2026-11-15", 0),
                                 ("2026-11-09", "2026-11-09", 1), ("2026-11-14", "2026-11-14", 0),
                                 ("2026-11-11", "2026-11-25", 11), ("2026-01-01", "2026-12-31", 261),
                                 ("2024-02-26", "2024-03-01", 5), ("2025-12-29", "2026-01-02", 5)]:
            self.assertEqual(days.weekdays_between(start, end), want, (start, end))

    def test_end_before_start(self):
        self.assertEqual(days.weekdays_between("2026-11-13", "2026-11-12"), 0)
        self.assertEqual(days.weekdays_between("2026-11-13", "2025-11-13"), 0)

    def test_invalid(self):
        for bad in ["2026-02-30", "2026-13-01", "13/11/2026", "", "2025-02-29", "2026-11-00", "yesterday"]:
            with self.assertRaises(ValueError, msg=bad):
                days.weekdays_between(bad, "2026-11-13")
            with self.assertRaises(ValueError, msg=bad):
                days.weekdays_between("2026-11-13", bad)
''')},
    "solution": {"days.py": '''import re
from datetime import date, timedelta


def parse(s):
    if not re.fullmatch("[0-9]{4}-[0-9]{2}-[0-9]{2}", s):
        raise ValueError(f"not a date: {s!r}")
    return date(int(s[:4]), int(s[5:7]), int(s[8:]))


def weekdays_between(start, end):
    a, b = parse(start), parse(end)
    n = 0
    while a <= b:
        n += a.weekday() < 5
        a += timedelta(days=1)
    return n
'''},
})

# 28 -------------------------------------------------------------------------------------------- summarise log lines
TASKS.append({
    "name": "logstats",
    "prompt": "Implement summarize() in logs.py as its docstring describes.",
    "files": {"logs.py": '''def summarize(lines):
    """Count log lines by level. A log line has at least three whitespace-separated fields, a date, a time and
    then a level that is exactly DEBUG, INFO, WARNING or ERROR; the rest of the line is its message:
    "2026-11-14 09:30:01 ERROR disk full".

    Returns a dict with:
    - one key per level that occurs, its value the number of such lines (a level that never occurs has no key);
    - "malformed": the number of other lines, not counting blank ones (always present);
    - "first_error": the message of the first ERROR line without its surrounding whitespace ("" when that line
      has no message), or None when there is no ERROR line (always present).
    Lines may end with a newline.
    """
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_logs.py": hidden("logs", '''
    def test_counts(self):
        lines = ["2026-11-14 09:30:00 INFO started\\n", "2026-11-14 09:30:01 ERROR disk  full \\n", "\\n",
                 "2026-11-14 09:30:02 INFO retry\\n", "garbage\\n", "2026-11-14 09:30:03 error lower case\\n",
                 "2026-11-14\\t09:30:04   WARNING   spaced out\\n", "2026-11-14 09:30:05 ERROR second\\n", "   ",
                 "2026-11-14 09:30:06 INFO"]
        self.assertEqual(logs.summarize(lines), {"INFO": 3, "ERROR": 2, "WARNING": 1, "malformed": 2,
                                                 "first_error": "disk  full"})

    def test_empty_and_no_error(self):
        self.assertEqual(logs.summarize([]), {"malformed": 0, "first_error": None})
        self.assertEqual(logs.summarize(["2026-11-14 09:30:00 DEBUG x", "", "2026-11-14 09:30:00 DEBUG"]),
                         {"DEBUG": 2, "malformed": 0, "first_error": None})

    def test_error_without_message(self):
        self.assertEqual(logs.summarize(["2026-11-14 09:30:00 ERROR\\n", "2026-11-14 09:30:00 ERROR later"]),
                         {"ERROR": 2, "malformed": 0, "first_error": ""})

    def test_malformed(self):
        self.assertEqual(logs.summarize(["ERROR", "2026-11-14 ERROR x", "2026-11-14 09:30:00 ERRORS x", "2026-11-14 09:30:00 INFO: x", "ERROR 2026-11-14 09:30:00"]),
                         {"malformed": 5, "first_error": None})
        self.assertEqual(logs.summarize(iter(["2026-11-14 09:30:00 INFO a", "x"])), {"INFO": 1, "malformed": 1, "first_error": None})
''')},
    "solution": {"logs.py": '''LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def summarize(lines):
    out = {"malformed": 0, "first_error": None}
    for line in lines:
        fields = line.split(None, 3)
        if not fields:
            continue
        if len(fields) < 3 or fields[2] not in LEVELS:
            out["malformed"] += 1
            continue
        out[fields[2]] = out.get(fields[2], 0) + 1
        if fields[2] == "ERROR" and out["first_error"] is None:
            out["first_error"] = fields[3].strip() if len(fields) > 3 else ""
    return out
'''},
})

# 29 -------------------------------------------------------------------------------------------- merge a duplicated helper
TASKS.append({
    "name": "extract",
    "prompt": "names.py and tags.py each have their own copy of _clean(). Move it into a new module common.py as "
              "clean() and make both modules use that one. Behaviour must not change and the name _clean must not "
              "remain in any .py file.",
    "files": {"names.py": '''def _clean(s):
    """Lower case, without surrounding whitespace, inner runs of whitespace as one space."""
    return " ".join(s.lower().split())


def same_name(a, b):
    """Whether two names are the same once cleaned."""
    return _clean(a) == _clean(b)


def initials(name):
    """The upper-case initials of a name: initials("  ada   LOVELACE ") == "AL"."""
    return "".join(w[0].upper() for w in _clean(name).split(" ") if w)
''', "tags.py": '''def _clean(s):
    """Lower case, without surrounding whitespace, inner runs of whitespace as one space."""
    return " ".join(s.lower().split())


def tag_set(text):
    """The set of the cleaned, non-empty tags of a comma-separated list."""
    return {_clean(t) for t in text.split(",") if _clean(t)}
''', "test_tags.py": '''import unittest

import tags


class TagsTest(unittest.TestCase):
    def test_tag_set(self):
        self.assertEqual(tags.tag_set("Red, blue ,RED"), {"red", "blue"})


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_extract.py": '''import glob
import os
import unittest

import common
import names
import tags

HERE = os.path.dirname(os.path.abspath(__file__))


class Hidden(unittest.TestCase):
    def test_common(self):
        self.assertEqual(common.clean("  Ada \\t LOVELACE\\n"), "ada lovelace")
        self.assertEqual((common.clean(""), common.clean("x")), ("", "x"))

    def test_behaviour(self):
        self.assertTrue(names.same_name(" Ada  Lovelace", "ada lovelace "))
        self.assertFalse(names.same_name("Ada", "Ada L"))
        self.assertEqual((names.initials("  ada   LOVELACE "), names.initials("")), ("AL", ""))
        self.assertEqual(tags.tag_set("Red, blue ,RED, , new  tag,"), {"red", "blue", "new tag"})
        self.assertEqual(tags.tag_set(""), set())

    def test_one_copy(self):
        for p in glob.glob(os.path.join(HERE, "**", "*.py"), recursive=True):
            if os.path.basename(p).startswith("test_hidden_"):
                continue
            with open(p) as f:
                text = f.read()
            self.assertNotIn("_clean", text, p)
            if os.path.basename(p) in ("names.py", "tags.py"):
                self.assertIn("common", text, p)
                self.assertNotIn("def clean", text, p)


if __name__ == "__main__":
    unittest.main()
'''},
    "solution": {"common.py": '''def clean(s):
    """Lower case, without surrounding whitespace, inner runs of whitespace as one space."""
    return " ".join(s.lower().split())
''', "names.py": '''from common import clean


def same_name(a, b):
    """Whether two names are the same once cleaned."""
    return clean(a) == clean(b)


def initials(name):
    """The upper-case initials of a name: initials("  ada   LOVELACE ") == "AL"."""
    return "".join(w[0].upper() for w in clean(name).split(" ") if w)
''', "tags.py": '''from common import clean


def tag_set(text):
    """The set of the cleaned, non-empty tags of a comma-separated list."""
    return {clean(t) for t in text.split(",") if clean(t)}
'''},
})

# 30 -------------------------------------------------------------------------------------------- number bases, both ways
TASKS.append({
    "name": "base",
    "prompt": "Implement to_base() and from_base() in base.py as their docstrings describe.",
    "files": {"base.py": '''DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def to_base(n, base):
    """The integer n written in the given base (2 <= base <= 36) with the digits 0-9 then a-z; a negative n has
    a leading '-'. to_base(255, 16) == "ff"; to_base(-5, 2) == "-101"; to_base(0, 7) == "0".
    Raises ValueError when the base is out of range."""
    raise NotImplementedError


def from_base(s, base):
    """The inverse of to_base; upper-case letters are accepted too: from_base("FF", 16) == 255.
    Raises ValueError when the base is out of range and for any string that is not an optional '-' followed by
    one or more digits of that base ("", "-", "12" in base 2, "+1", "1_0", " 1", "0x1f")."""
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_base.py": hidden("base", '''
    def test_to_base(self):
        for n, b, want in [(255, 16, "ff"), (-5, 2, "-101"), (0, 7, "0"), (35, 36, "z"), (36, 36, "10"), (10, 10, "10"),
                           (-255, 16, "-ff"), (1295, 36, "zz"), (8, 2, "1000"), (2 ** 70, 36, "6x5kxtvuwilukg")]:
            self.assertEqual(base.to_base(n, b), want, (n, b))

    def test_from_base(self):
        for s, b, want in [("ff", 16, 255), ("FF", 16, 255), ("-101", 2, -5), ("0", 7, 0), ("Zz", 36, 1295),
                           ("007", 8, 7), ("-0", 10, 0), ("10", 36, 36)]:
            self.assertEqual(base.from_base(s, b), want, (s, b))
        for n in [0, 1, -1, 99, -1000, 123456789, 2 ** 70]:
            for b in (2, 3, 10, 16, 36):
                self.assertEqual(base.from_base(base.to_base(n, b), b), n, (n, b))

    def test_bad_strings(self):
        for s, b in [("", 10), ("-", 10), ("12", 2), ("+1", 10), ("1_0", 10), (" 1", 10), ("0x1f", 16), ("g", 16),
                     ("1-", 10), ("--1", 10), ("1.0", 10), ("9", 9)]:
            with self.assertRaises(ValueError, msg=(s, b)):
                base.from_base(s, b)

    def test_bad_bases(self):
        for b in (1, 0, -2, 37):
            with self.assertRaises(ValueError):
                base.to_base(5, b)
            with self.assertRaises(ValueError):
                base.from_base("1", b)
''')},
    "solution": {"base.py": '''DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def to_base(n, base):
    if not 2 <= base <= 36:
        raise ValueError("2 <= base <= 36")
    out, m = "", abs(n)
    while m or not out:
        out = DIGITS[m % base] + out
        m //= base
    return "-" + out if n < 0 else out


def from_base(s, base):
    if not 2 <= base <= 36:
        raise ValueError("2 <= base <= 36")
    digits = s.removeprefix("-").lower()
    if not digits or any(c not in DIGITS[:base] for c in digits):
        raise ValueError(f"not a base-{base} number: {s!r}")
    n = 0
    for c in digits:
        n = n * base + DIGITS.index(c)
    return -n if s.startswith("-") else n
'''},
})

# 31 -------------------------------------------------------------------------------------------- shared mutable defaults
TASKS.append({
    "name": "defaults",
    "prompt": "Users report that items added to one basket or order show up in others (basket.py). Find the cause "
              "and fix every place it occurs, so that the docstrings hold.",
    "files": {"basket.py": '''def add_item(item, basket=[]):
    """Append item to basket and return it: the very list that was passed, changed in place, even when it was
    empty. Without a basket, a new list holding only item is returned each time."""
    basket.append(item)
    return basket


class Order:
    """An order has its own items and notes. It starts with copies of the ones given: later changes to the
    caller's list or dict do not show in the order, nor the order's in them, and two orders never share any."""

    def __init__(self, items=[], notes={}):
        self.items = items
        self.notes = notes

    def add(self, item, note=None):
        self.items.append(item)
        if note is not None:
            self.notes[item] = note
''', "test_basket.py": '''import unittest

import basket


class BasketTest(unittest.TestCase):
    def test_add_item(self):
        self.assertEqual(basket.add_item("pear", ["apple"]), ["apple", "pear"])

    def test_order(self):
        o = basket.Order(["apple"])
        o.add("pear", "ripe")
        self.assertEqual((o.items, o.notes), (["apple", "pear"], {"pear": "ripe"}))


if __name__ == "__main__":
    unittest.main()
'''},
    "hidden": {"test_hidden_basket.py": hidden("basket", '''
    def test_add_item_without_a_basket(self):
        self.assertEqual(basket.add_item("a"), ["a"])
        self.assertEqual(basket.add_item("b"), ["b"])
        self.assertIsNot(basket.add_item("c"), basket.add_item("c"))

    def test_add_item_in_place(self):
        for given in ([], ["x"]):
            before = list(given)
            self.assertIs(basket.add_item("y", given), given)
            self.assertEqual(given, before + ["y"])

    def test_orders_share_nothing(self):
        a, b = basket.Order(), basket.Order()
        a.add("pear", "ripe")
        self.assertEqual((a.items, a.notes, b.items, b.notes), (["pear"], {"pear": "ripe"}, [], {}))
        self.assertEqual((basket.Order().items, basket.Order().notes), ([], {}))

    def test_order_copies_what_it_is_given(self):
        items, notes = ["apple"], {"apple": "green"}
        o = basket.Order(items, notes)
        o.add("pear", "ripe")
        self.assertEqual((items, notes), (["apple"], {"apple": "green"}))
        items.append("fig")
        notes["fig"] = "dry"
        self.assertEqual((o.items, o.notes), (["apple", "pear"], {"apple": "green", "pear": "ripe"}))
''')},
    "solution": {"basket.py": '''def add_item(item, basket=None):
    if basket is None:
        basket = []
    basket.append(item)
    return basket


class Order:
    def __init__(self, items=(), notes=None):
        self.items = list(items)
        self.notes = dict(notes or {})

    def add(self, item, note=None):
        self.items.append(item)
        if note is not None:
            self.notes[item] = note
'''},
})

# 32 -------------------------------------------------------------------------------------------- placeholders and escapes
TASKS.append({
    "name": "template",
    "prompt": "Implement render() in template.py as its docstring describes.",
    "files": {"template.py": '''def render(template, values):
    """Fill a template: every {name} becomes str(values[name]), a name being one or more ASCII letters, digits
    and underscores; '{{' gives a literal '{' and '}}' a literal '}'. render("{n} of {{{total}}}", {"n": 1,
    "total": 3}) == "1 of {3}". The inserted text is not scanned again.

    Raises KeyError for a name that is not in values, and ValueError for any other '{' or '}' ("{", "a}",
    "{}", "{a b}", "{a.b}", "{a").
    """
    raise NotImplementedError
'''},
    "hidden": {"test_hidden_template.py": hidden("template", '''
    def test_fill(self):
        r = template.render
        self.assertEqual(r("Hello, {name}!", {"name": "Ada"}), "Hello, Ada!")
        self.assertEqual(r("{a}{b}{a}", {"a": 1, "b": None}), "1None1")
        self.assertEqual(r("{user_1} {X9}", {"user_1": "u", "X9": 2.5, "unused": 0}), "u 2.5")
        self.assertEqual(r("", {}), "")
        self.assertEqual(r("no fields", {}), "no fields")

    def test_escapes(self):
        r = template.render
        self.assertEqual(r("{n} of {{{total}}}", {"n": 1, "total": 3}), "1 of {3}")
        self.assertEqual(r("{{}}", {}), "{}")
        self.assertEqual(r("{{name}}", {}), "{name}")
        self.assertEqual(r("}}{{", {}), "}{")
        self.assertEqual(r("{a}", {"a": "{b}", "b": "no"}), "{b}")
        self.assertEqual(r("{a}", {"a": "}"}), "}")

    def test_missing_name(self):
        with self.assertRaises(KeyError):
            template.render("{a} {b}", {"a": 1})

    def test_stray_braces(self):
        for t in ["{", "a}", "{}", "{a b}", "{a.b}", "{a", "{a}}", "{{a}", "{a!r}", "{ a }", "{a-b}"]:
            with self.assertRaises(ValueError, msg=t):
                template.render(t, {"a": 1, "b": 2})
''')},
    "solution": {"template.py": '''import re


def render(template, values):
    def piece(m):
        if m.group(1):
            return str(values[m.group(1)])
        if m.group() in ("{{", "}}"):
            return m.group()[0]
        raise ValueError(f"stray {m.group()!r} in the template")

    return re.sub(r"\\{\\{|\\}\\}|\\{([A-Za-z0-9_]+)\\}|[{}]", piece, template)
'''},
})

# Each task's editable targets (Codex round 6): no task states its own list, so it is derived once, here, as the files
# its reference solution writes. Every other shipped file is run as shipped: the scorer and the search loop write it
# back into the copy they test (e2e1.restored); what is refused when edited is unchanged (the files listed with None).
# Not part of SUITE_SHA256: it is a function of the solution.
for _task in TASKS:
    _task.setdefault("editable", sorted(_task["solution"]))


def suite_sha256(tasks: list[dict]) -> str:
    return hashlib.sha256(json.dumps(
        [{k: t[k] for k in ("name", "prompt", "files", "hidden")} for t in tasks], sort_keys=True).encode()).hexdigest()


# the set's identity: any change of a prompt, a file or a hidden test is another suite (runs compare only within one)
SUITE_SHA256 = suite_sha256(TASKS)
# the continuity subset: its names, and its identity (the SUITE_SHA256 of the runs made when it was the whole suite)
CONTINUITY = tuple(t["name"] for t in TASKS[:CONTINUITY_COUNT])
CONTINUITY_SHA256 = suite_sha256(TASKS[:CONTINUITY_COUNT])
