#!/usr/bin/env python3
"""N5 E29: a queue step's timeout, sized from its last measured duration (x2), never a guess.

  python3 tools/step_timeout.py PATTERN [--default SECONDS] [--log research/n5/results/gpu_queue.log]

Every queue stamps each step into the queue log ("== DATE TIME NAME | git ..."), then "   rc=N ..." when it ends; a
step's duration is the time to the next stamp. The completed steps whose names contain PATTERN set the timeout: 2 x the
longest of them, in whole seconds, and never less than --default (N5 E47: queue 26's 'decodebench 128' matched queue 25's
smaller 'decodebench 128: ... 3 rounds' at 113 s and killed a 4x larger step at 226 s; a queue's stated default is its
own calculation for this workload, so a shorter match never lowers it). A measured bound is at least 60 s: a step that
ran under 30 s is not given a bound that process start-up jitter could hit. A step killed by its timeout (rc 124), refused by it (125-127: no bound, no command) or
killed by a signal (rc >= 128) did not run to its end, so its duration is skipped. With no completed step, --default is printed (stated by the queue, e.g.
2 x a calculated duration) and the source is said on stderr; with neither, it exits 1 rather than invent a bound."""
import argparse
import math
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAMP = re.compile(r"^== (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (.*?) \| git ")
RC = re.compile(r"^\s+rc=(-?\d+)")
FACTOR = 2


def durations(text):
    """[(name, seconds, rc)] of every step that has an rc line and a following stamp, in log order."""
    out, cur = [], None
    for line in text.splitlines():
        s = STAMP.match(line)
        if s:
            t = datetime.strptime(s.group(1), "%Y-%m-%d %H:%M:%S")
            if cur and cur[2] is not None:
                out.append((cur[0], (t - cur[1]).total_seconds(), cur[2]))
            cur = [s.group(2), t, None]
            continue
        r = RC.match(line)
        if r and cur and cur[2] is None:
            cur[2] = int(r.group(1))
    return out


def timeout(text, pattern, default=None):
    """(seconds, source) for the step PATTERN, or (default, 'default') when no completed run is logged."""
    done = [(n, d) for n, d, rc in durations(text) if pattern in n and 0 <= rc < 124]
    if done:
        name, d = max(done, key=lambda nd: nd[1])  # E47: the longest matching run, not the last
        measured = max(60, math.ceil(FACTOR * d))
        if default is not None and default > measured:
            return default, f"default {default} s (above {FACTOR} x {d:.0f} s measured for {name}: E47)"
        return measured, f"{FACTOR} x {d:.0f} s measured ({name})"
    if default is None:
        raise LookupError(f"no completed step matching {pattern!r} and no --default")
    return default, "default (no completed step logged)"


def main(argv=None):
    ap = argparse.ArgumentParser(description="a queue step's timeout: 2 x its last measured duration (N5 E29)")
    ap.add_argument("pattern")
    ap.add_argument("--default", type=int)
    ap.add_argument("--log", default=str(ROOT / "research/n5/results/gpu_queue.log"))
    a = ap.parse_args(argv)
    try:
        s, src = timeout(Path(a.log).read_text(), a.pattern, a.default)
    except LookupError as e:
        print(f"step_timeout: {e}", file=sys.stderr)
        return 1
    print(s)
    print(f"step_timeout {a.pattern!r}: {s} s ({src})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
