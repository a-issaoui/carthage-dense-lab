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
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COUNT = re.compile(r"(\d+) (passed|failed|skipped|errors?|xfailed|xpassed|deselected)")
TIMEOUT = 3600


def files():
    return sorted(str(p.relative_to(ROOT / "tests")) for p in (ROOT / "tests").rglob("test_*.py"))  # as `pytest tests/`


def counts(tail):
    return {("error" if k.startswith("error") else k): int(n) for n, k in COUNT.findall(tail)}


def main():
    a = sys.argv[1:]
    extra = a[a.index("--") + 1:] if "--" in a else []
    if any(x in ("--collect-only", "--co") for x in extra):
        raise SystemExit("run_suite: --collect-only runs no test; the suite would report success")
    head = a[:a.index("--")] if "--" in a else a
    sel = head[head.index("--files") + 1:] if "--files" in head else None
    head = head[:head.index("--files")] if sel is not None else head
    out = Path(head[0]) if head else ROOT / "build/suite"
    every = files()
    if sel is not None:
        sel = [s.removeprefix("tests/") for s in sel]
        if not sel or (missing := [s for s in sel if s not in every]):
            raise SystemExit(f"run_suite: --files: no such test file(s): {missing if sel else 'none given'}")
    out.mkdir(parents=True, exist_ok=True)
    summary, bad = {}, []
    t0 = time.time()
    for f in sel if sel is not None else every:
        argv = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", f"tests/{f}", *extra]
        try:
            env = {k: v for k, v in os.environ.items() if k != "PYTEST_ADDOPTS"}  # --collect-only would pass everything
            r = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT)
            log, rc = r.stdout + r.stderr, r.returncode
            tail = (r.stdout.strip().splitlines() or [""])[-1]
        except subprocess.TimeoutExpired as e:
            text = lambda b: b.decode(errors="replace") if isinstance(b, bytes) else (b or "")  # bytes in 3.12
            log, rc, tail = f"{text(e.stdout)}{text(e.stderr)}\nTIMEOUT after {TIMEOUT} s\n", "timeout", "timeout"
        lp = out / f"{f}.log"  # mirrors tests/: nested files cannot collide
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(log)
        c = counts(tail)
        summary[f] = {"rc": rc, **c}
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
