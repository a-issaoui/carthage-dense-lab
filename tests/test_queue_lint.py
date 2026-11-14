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


def test_a_build_into_a_results_directory_is_refused():
    """FIXES G336: compiler outputs go to build/ (ignored), never into research/*/results."""
    text = """step "b" b.log nvcc -O2 -o "$R/alloc_probe" research/x5/alloc_probe.cu
g++ -O2 -o research/n5/results/g190_dp4a/score_bench x.cpp
nvcc -O2 -o build/probes/alloc_probe research/x5/alloc_probe.cu
python3 x.py -o "$R/out.json"  # not a compiler
nvcc x.cu -o "$R"/quoted_probe
/usr/bin/g++ x.cpp -o "$R/abs_compiler"
nvcc x.cu \\
  -O2 -o "${R}/continued"
# nvcc x.cu -o "$R/commented"
true # g++ x.cpp -o "$R/after_a_comment"
true # a comment ending in a backslash \\
nvcc x.cu -o "$R/after_backslash_comment"
clang x.c -o "$R/clang_probe"
g++-13 x.cpp -o "$R/versioned"
"""
    assert queue_lint.builds_into_results(text) == [
        (1, "$R/alloc_probe"), (2, "research/n5/results/g190_dp4a/score_bench"), (5, "$R/quoted_probe"),
        (6, "$R/abs_compiler"), (7, "${R}/continued"), (12, "$R/after_backslash_comment"), (13, "$R/clang_probe"),
        (14, "$R/versioned")]


def test_queue_63_is_the_only_queue_script_that_builds_into_results():
    flagged = {p.name for p in sorted(ROOT.glob("research/*/gpu_queue*.sh")) if queue_lint.builds_into_results(p.read_text())}
    assert flagged == {"gpu_queue63.sh"}  # its alloc_probe build (FIXES G336), kept as recorded history
