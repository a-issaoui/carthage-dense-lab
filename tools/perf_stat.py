#!/usr/bin/env python3
"""FIXES G328: the CPU counter level of hierarchical tracing. Runs a command under `perf stat` (counting mode) and
writes one JSON object: the command's own stdout lines that are JSON, plus cycles, instructions, IPC, LLC and dTLB
load misses, page-walk cycles and their shares.

    python3 tools/perf_stat.py --out OUT.json -- COMMAND [ARGS ...]
    python3 tools/perf_stat.py --pid PID --seconds 10 --out OUT.json      (a running process, e.g. a served engine)

Events that the CPU does not count are reported as null (perf prints "<not supported>"). Exit status: the command's.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

EVENTS = ["cycles", "instructions", "LLC-loads", "LLC-load-misses", "dTLB-loads", "dTLB-load-misses",
          "dtlb_load_misses.walk_active", "task-clock"]


def name_of(field: str) -> str:
    """perf's event field -> the requested name: 'cycles:u' -> 'cycles'; hybrid PMUs' 'cpu_core/cycles/' -> 'cycles'."""
    ev = field.split(":")[0]
    if "/" in ev:
        ev = [p for p in ev.split("/") if p][-1]
    return ev


def parse(csv_text: str) -> dict[str, float | None]:
    """perf stat -x, output: value,unit,event,run-time,percentage,... -> {event: value or None}; a hybrid CPU's
    per-PMU rows of one event are summed (review r1 #3)."""
    out: dict[str, float | None] = {}
    for line in csv_text.splitlines():
        f = line.split(",")
        if len(f) < 3 or line.startswith("#"):
            continue
        ev = name_of(f[2])
        try:
            v = float(f[0])
        except ValueError:  # <not supported> / <not counted>
            out.setdefault(ev, None)
            continue
        out[ev] = (out.get(ev) or 0.0) + v
    return out


def supported(events: list[str]) -> list[str]:
    """The events this host's perf counts (review r1 #1: an unknown event makes perf refuse the whole list; r3: no
    perf binary, or an event that perf accepts but does not count, is unusable)."""
    if shutil.which("perf") is None:
        return []
    ok = []
    for e in events:
        r = subprocess.run(["perf", "stat", "-x,", "-e", e, "--", "true"], capture_output=True, text=True)
        if r.returncode == 0 and parse(r.stderr).get(name_of(e)) is not None:
            ok.append(e)
    return ok


def derived(c: dict[str, float | None]) -> dict[str, float | None]:
    def ratio(a: str, b: str) -> float | None:
        x, y = c.get(a), c.get(b)
        return None if x is None or not y else x / y
    return {"ipc": ratio("instructions", "cycles"), "llc_miss_rate": ratio("LLC-load-misses", "LLC-loads"),
            "dtlb_miss_rate": ratio("dTLB-load-misses", "dTLB-loads"),
            "walk_share": ratio("dtlb_load_misses.walk_active", "cycles")}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pid", type=int)
    ap.add_argument("--seconds", type=float, default=10.0)
    a = ap.parse_args(argv)
    if bool(cmd) == bool(a.pid):
        print("perf_stat.py: give a command after -- or --pid, not both", file=sys.stderr)
        return 2
    with tempfile.NamedTemporaryFile("r", suffix=".csv") as tmp:
        events = supported(EVENTS)
        perf = ["perf", "stat", "-x,", "-o", tmp.name, "-e", ",".join(events)]
        if not events:  # review r2 #1: no usable counter (no perf access): run the command itself, counters null
            perf = []
        if a.pid and not perf:  # review r4: no external sleep either
            time.sleep(a.seconds)
            alive = Path(f"/proc/{a.pid}").exists()  # review r5: a missing process is not a measurement
            r = subprocess.CompletedProcess([], 0 if alive else 1, "", "" if alive else f"no process {a.pid}")
        elif a.pid:
            r = subprocess.run([*perf, "-p", str(a.pid), "--", "sleep", str(a.seconds)], capture_output=True, text=True)
        else:
            r = subprocess.run([*perf, "--", *cmd] if perf else cmd, capture_output=True, text=True)
        counters = {e: None for e in EVENTS} | parse(Path(tmp.name).read_text())  # unsupported events: null
    lines = []
    for ln in r.stdout.splitlines():
        try:
            lines.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    res = {"command": cmd or None, "pid": a.pid, "rc": r.returncode, "counters": counters, **derived(counters),
           "output": lines, "stderr_tail": r.stderr[-500:] if r.returncode else ""}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
