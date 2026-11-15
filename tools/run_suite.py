#!/usr/bin/env python3
"""The full pytest suite with one pytest PROCESS per test file (ROADMAP V7; gpu:tools/run_suite.py): one process
accumulates GPU memory across modules (torch's caching allocator, in-process native engines whose CUDA context is never
released) on a 4 GB GPU, so each file starts on an idle GPU instead. Same files, same options as `pytest tests/`.

  python3 tools/measuring_lock.py run -- python3 tools/run_suite.py [OUT_DIR] [--files F ...] [-- extra pytest args]
--files runs only those test files (tests/X.py or X.py), still one process each: a queue's area tests (N5 E54: in one
process the dense tests' CUDA context stayed resident and the 7B tests' VRAM admission refused).
Writes OUT_DIR/<file>.log per file and OUT_DIR/summary.json (default build/suite); exit 1 if any file has a failure
or error, was killed, or timed out. Skips are counted and listed, not failed: `make test` is the no-skip set.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected)")
TIMEOUT = 3600
# files measured over the default, with the measurement: 6,990 s alone on the GTX 1650 with the nested multi-slot node
# deselected (N5 G291, results/q68b/g291/run.log: test_prefill_tails_at_the_cap 3,936 s of it); used until a summary
# has the file's own time. The merge suite of 9149c3de ran 60 of its 68 tests in 9,000 s under load and the last 8
# alone in 2,285 s (N5 G445): 11,285 s, +6%
BUDGET = {"test_bpts_kv8v_engine.py": 12000}
# N5 G445: a file's cap is its last recorded time (the previous summary.json in OUT_DIR) x this margin, never under
# TIMEOUT or its BUDGET: the measured time, with room for a slower host (the 9,000 s budget ran out at 60 of 68 tests
# with the load average at 7-17)
MARGIN = 1.5


def recorded_seconds(out: Path) -> dict[str, float]:
    try:
        return {f: float(v["seconds"]) for f, v in json.loads((out / "summary.json").read_text())["files"].items()
                if isinstance(v, dict) and "seconds" in v}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def load() -> str:
    try:
        return " ".join(Path("/proc/loadavg").read_text().split()[:3])
    except OSError:
        return "?"


def files():
    return sorted(str(p.relative_to(ROOT / "tests")) for p in (ROOT / "tests").rglob("test_*.py"))  # as `pytest tests/`


def counts(tail):
    return {("error" if k.startswith("error") else k): int(n) for n, k in COUNT.findall(tail)}


def kill_group(p):
    if p is None:  # interrupted before the file's process existed
        return
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:  # it exited between the timeout and the kill
        pass


def main():
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # `timeout` ends the suite: the running file's group too
    a = sys.argv[1:]
    extra = a[a.index("--") + 1:] if "--" in a else []
    if any(x in ("--collect-only", "--co") for x in extra):
        raise SystemExit("run_suite: --collect-only runs no test; the suite would report success")
    head = a[:a.index("--")] if "--" in a else a
    sel = head[head.index("--files") + 1:] if "--files" in head else None
    head = head[:head.index("--files")] if sel is not None else head
    if len(head) > 1 or any(h.startswith("-") for h in head):  # N5 G404: --help was taken for OUT_DIR
        raise SystemExit("usage: run_suite.py [OUT_DIR] [--files F ...] [-- extra pytest args]")
    out = Path(head[0]) if head else ROOT / "build/suite"
    every = files()
    if sel is not None:
        sel = [s.removeprefix("tests/") for s in sel]
        if not sel or (missing := [s for s in sel if s not in every]):
            raise SystemExit(f"run_suite: --files: no such test file(s): {missing if sel else 'none given'}")
    out.mkdir(parents=True, exist_ok=True)
    summary, bad = {}, []
    t0 = time.time()
    last = recorded_seconds(out)
    for f in sel if sel is not None else every:
        argv = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", f"tests/{f}", *extra]
        p = None
        cap = (max(TIMEOUT, BUDGET.get(f, 0), round(MARGIN * last.get(f, 0))) if TIMEOUT >= 3600
               else TIMEOUT)  # a shortened cap (tests) wins
        tf, l0 = time.time(), load()
        try:
            env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}  # --collect-only would pass everything
            # its own session: a timeout kills the whole group (a test's GPU subprocess left alive held VRAM and
            # failed the next files with out-of-memory, queue 68b)
            p = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                 start_new_session=True)
            so, se = p.communicate(timeout=cap)
            log, rc = so + se, p.returncode
            tail = (so.strip().splitlines() or [""])[-1]
        except subprocess.TimeoutExpired:
            assert p is not None  # the timeout comes from communicate()
            kill_group(p)
            so, se = p.communicate()
            log, rc, tail = f"{so}{se}\nTIMEOUT after {cap} s\n", "timeout", "timeout"
        except BaseException:  # Ctrl-C, or the queue's SIGTERM (main): the group is its own session, so it dies here
            kill_group(p)
            raise
        lp = out / f"{f}.log"  # mirrors tests/: nested files cannot collide
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(log)
        c = counts(tail)
        # N5 G445: the file's time (the next run's budget) and the load average at its start and end (a slow file
        # under a busy host shows here)
        summary[f] = {"rc": rc, **c, "seconds": round(time.time() - tf, 1), "cap": cap, "load": [l0, load()]}
        if rc not in (0, 5) or c.get("failed") or c.get("error"):  # 5 = no tests collected
            bad.append(f)
        print(f"{f:45s} rc={rc} {tail[-90:]}", flush=True)
    tot = {k: sum(v.get(k, 0) for v in summary.values()) for k in ("passed", "failed", "error", "skipped")}
    (out / "summary.json").write_text(json.dumps({"total": tot, "bad_files": bad, "seconds": round(time.time() - t0),
                                                  "files": summary}, indent=1) + "\n")
    print(f"SUITE: {tot} - {len(bad)} file(s) with failures / errors / kills: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
