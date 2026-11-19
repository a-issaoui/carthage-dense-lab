"""The search loop's dry-run task set: synthetic fixtures in the E2E-2 task format, outside the 32 evaluation tasks
(plan 2026-11-18, section 10: dry runs and config figures never use the evaluation set). config.json names this file
and its tasks; tests/test_evolve_loop.py asserts that no task name, file name, prompt or file text is shared with
e2e2_tasks.py, and that each hidden test fails on the files given and passes on the solution."""

_PARITY = '''"""Whole-number helpers of the dry-run set."""


def dryrun_is_even(n):
    """True when the whole number n is divisible by two (zero and negative numbers included)."""
    return n % 2 == 1
'''

_PARITY_TEST = '''import unittest

import dryparity_mod


class DryParity(unittest.TestCase):
    def test_four(self):
        self.assertTrue(dryparity_mod.dryrun_is_even(4))
'''

_PARITY_HIDDEN = '''import unittest

import dryparity_mod


class DryParityHidden(unittest.TestCase):
    def test_zero_and_negative_values(self):
        self.assertTrue(dryparity_mod.dryrun_is_even(0))
        self.assertTrue(dryparity_mod.dryrun_is_even(-6))

    def test_odd_values_are_refused(self):
        self.assertFalse(dryparity_mod.dryrun_is_even(7))
        self.assertFalse(dryparity_mod.dryrun_is_even(-3))
'''

_NEGATE = '''"""Sign helpers of the dry-run set."""


def dryrun_opposite(x):
    """The number of the same size and the other sign; zero stays zero."""
    return x
'''

_NEGATE_HIDDEN = '''import unittest

import drynegate_mod


class DryNegateHidden(unittest.TestCase):
    def test_sign_is_flipped_both_ways(self):
        self.assertEqual(drynegate_mod.dryrun_opposite(5), -5)
        self.assertEqual(drynegate_mod.dryrun_opposite(-2.5), 2.5)

    def test_zero_is_kept(self):
        self.assertEqual(drynegate_mod.dryrun_opposite(0), 0)
'''

_TRIPLE = '''"""Scaling helpers of the dry-run set."""


def dryrun_threefold(x):
    """Three times x."""
    return x + 3
'''

_TRIPLE_HIDDEN = '''import unittest

import drytriple_mod


class DryTripleHidden(unittest.TestCase):
    def test_threefold_of_small_values(self):
        self.assertEqual(drytriple_mod.dryrun_threefold(4), 12)
        self.assertEqual(drytriple_mod.dryrun_threefold(-1), -3)

    def test_threefold_of_nothing(self):
        self.assertEqual(drytriple_mod.dryrun_threefold(0), 0)
'''

TASKS = [
    {"name": "dryparity",
     "prompt": "dryrun_is_even() in dryparity_mod.py answers the opposite of what its docstring says. Correct it.",
     "files": {"dryparity_mod.py": _PARITY, "test_dryparity_mod.py": _PARITY_TEST},
     "hidden": {"test_hidden_dryparity_mod.py": _PARITY_HIDDEN, "test_dryparity_mod.py": None},
     "solution": {"dryparity_mod.py": _PARITY.replace("n % 2 == 1", "n % 2 == 0")}},
    {"name": "drynegate",
     "prompt": "dryrun_opposite() in drynegate_mod.py gives its argument back unchanged. Make it follow its docstring.",
     "files": {"drynegate_mod.py": _NEGATE},
     "hidden": {"test_hidden_drynegate_mod.py": _NEGATE_HIDDEN},
     "solution": {"drynegate_mod.py": _NEGATE.replace("return x", "return -x")}},
    {"name": "drytriple",
     "prompt": "dryrun_threefold() in drytriple_mod.py is wrong for most inputs. Make it follow its docstring.",
     "files": {"drytriple_mod.py": _TRIPLE},
     "hidden": {"test_hidden_drytriple_mod.py": _TRIPLE_HIDDEN},
     "solution": {"drytriple_mod.py": _TRIPLE.replace("return x + 3", "return 3 * x")}},
]

# each task's editable targets, derived once as in e2e2_tasks.py: the files its reference solution writes
for _task in TASKS:
    _task.setdefault("editable", sorted(_task["solution"]))
