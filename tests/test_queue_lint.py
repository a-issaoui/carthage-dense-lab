"""tools/queue_lint.py (N5 E38): a queue script must not hand one of its shell functions to timeout or the measuring
lock (they exec it: rc 127). Queue 23's sweep is the recorded case; every other queue script passes. CPU only."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import queue_lint  # noqa: E402

SCRIPT = """bench() { "$@"; echo done; }
step() { local n=$1; shift; "$@"; }
step "a" a.log $L timeout "$(T "a" --default 60)" \\
  bench python3 x.py
step "b" b.log bench $L timeout "$(T "b")" python3 x.py
step "c" c.log $L bench python3 x.py
step "d" d.log $L timeout 60 python3 x.py  # bench in a comment is not a command
"""


def test_a_function_after_timeout_or_the_lock_is_refused_and_one_outside_is_not():
    assert queue_lint.problems(SCRIPT) == [(3, "bench"), (6, "bench")]


def test_queue_23_is_the_only_queue_script_with_the_fault():
    flagged = {p.name for p in sorted(ROOT.glob("research/*/gpu_queue*.sh")) if queue_lint.problems(p.read_text())}
    assert flagged == {"gpu_queue23.sh"}  # its sweep step, the case E38 records
