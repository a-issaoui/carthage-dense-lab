#!/usr/bin/env python3
"""N35 P12 (N5 G589): launch and wait counts of a `carthage-native session` run under nsys, kept with the queue.

    python3 -P nsys_counts.py --rep <scratch>/name [--stdin "G 9 11"] [--env K=V ...] -- <carthage-native session ...>
    python3 -P nsys_counts.py --count <scratch>/name.nsys-rep

The first form traces one run (`nsys profile --trace=cuda`, no sampling) and prints its counts as JSON; the second
counts a trace already taken. q35_p12_queue.py builds the same commands (profile_argv, stats_argv) and parses with the
same functions (counts, per_token), so the queue and a hand run count alike. The P11 method: a decoded token is
(G 33 - G 9) / 24 on a one-row prompt, the load and the prompt pass cancelling.

The load's own launches (`session` with no command): the one-row GEMV choice of G191 2b (kernels/carthage_qlinear.cu
gemv_tune) times every candidate on the file's linears when the per-GPU cache holds no entry for this binary, and
prints one line per shape and band, "(timed)", "(cached)" or "(timing failed: ...)". gemv_tune_calc turns those lines into the launches and
waits that tuning issues [calc]; a trace whose load tuned differs from a cached one by exactly that.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

GC_N, G8_N, ROUNDS, BAND8_ROWS = 10, 3, 7, 3  # gemv_tune: one-row candidates, 5-7-row candidates, rounds, M = 5, 6, 7
REPORTS = ("cuda_api_sum", "cuda_gpu_kern_sum")


def profile_argv(rep: str, cmd: Sequence[str]) -> List[str]:
    return ["nice", "-n", "19", "nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
            "--force-overwrite=true", "--output", rep, *cmd]


def stats_argv(rep_file: str, report: str) -> List[str]:
    return ["nsys", "stats", "--force-export=true", "--report", report, "--format", "csv", rep_file]


def _csv_rows(text: str) -> List[Dict[str, str]]:
    lines = text.splitlines()
    i = next((j for j, ln in enumerate(lines) if ln.startswith("Time (%)")), None)  # nsys prints progress lines first
    if i is None:
        raise ValueError("no CSV header ('Time (%)...') in the nsys stats output")
    return list(csv.DictReader(lines[i:]))


def api_counts(text: str) -> Dict[str, int]:
    """{runtime API name without its _vNNNN suffix: calls} of `nsys stats --report cuda_api_sum --format csv`."""
    return {re.sub(r"_v\d+$", "", r["Name"]): int(r.get("Num Calls") or r["Instances"]) for r in _csv_rows(text)}


def kernel_instances(text: str) -> Dict[str, int]:
    """{kernel base name: launches} of `nsys stats --report cuda_gpu_kern_sum --format csv` (tools/token_split.py base)."""
    out: Dict[str, int] = {}
    for r in _csv_rows(text):
        n = r["Name"].replace("(anonymous namespace)::", "").replace("<unnamed>::", "").strip()
        n = (n[5:] if n.startswith("void ") else n)
        n = re.split(r"[<(]", n, maxsplit=1)[0].strip().split("::")[-1]
        out[n] = out.get(n, 0) + int(r["Instances"])
    return out


def counts(api_csv: str, kern_csv: str, allow_none: bool = False) -> Dict[str, int]:
    """The counts the queue holds. A run that launches nothing (a cached load) has no cudaLaunchKernel row: refused
    unless allow_none, since a traced pass always launches."""
    api = api_counts(api_csv)
    if "cudaLaunchKernel" not in api and not allow_none:
        raise ValueError("no cudaLaunchKernel row in cuda_api_sum: the trace holds no launch")
    kern = kernel_instances(kern_csv) if api.get("cudaLaunchKernel") else {}
    return {"launches": api.get("cudaLaunchKernel", 0), "kernel_instances": sum(kern.values()),
            "event_syncs": api.get("cudaEventSynchronize", 0), "stream_syncs": api.get("cudaStreamSynchronize", 0),
            "memcpy_async": api.get("cudaMemcpyAsync", 0)}


def per_token(short: Dict[str, int], long: Dict[str, int], tokens: int) -> Dict[str, float]:
    """(the longer run - the shorter) / the tokens between them: the load and the prompt pass cancel."""
    if tokens < 1 or long["launches"] <= short["launches"]:
        raise ValueError("per_token: the second run must hold more tokens than the first")
    return {k: (long[k] - short[k]) / tokens for k in short}


_TUNE = re.compile(r"carthage: GEMV W(\d+) (\d+) x (\d+) \(group (\d+)\)(, 5-7 rows)?: \S+ [\d.]+ us \(([^)]*)\)")


def gemv_tune_calc(stderr: str, instances: Optional[Dict[str, int]] = None) -> Dict[str, object]:
    """What the load's GEMV tuning issued, from its stderr lines [calc]. Per timed shape with I instances: the one-row
    band warms each of GC_N candidates once, then ROUNDS rounds of them, an event wait per (round, candidate) and one
    stream sync after the warm pass: GC_N * I * (1 + ROUNDS) launches, ROUNDS * GC_N waits; the 5-7-row band likewise
    at M = 5, 6, 7: G8_N * I * (1 + ROUNDS * 3) launches, ROUNDS * 3 * G8_N waits, one stream sync. Every candidate is
    one kernel (bits 4 and 8, the only tuned ones). A timing that failed midway had launched candidates: it counts
    as tuned, its full count an upper bound (`failed_shapes`); only "cached" adds nothing. `instances` maps "bits:n:k:group" to I (the linears of that shape,
    from the model); without it each shape counts one, and `instances_assumed` says so."""
    timed: Dict[str, List[str]] = {"band0": [], "band8": []}
    cached = failed = 0
    for m in _TUNE.finditer(stderr):
        key = ":".join(m.group(i) for i in (1, 2, 3, 4))
        if m.group(6) == "cached":
            cached += 1
            continue
        timed["band8" if m.group(5) else "band0"].append(key)
        failed += m.group(6) != "timed"
    inst = instances or {}
    n = {k: inst.get(k, 1) for k in set(timed["band0"]) | set(timed["band8"])}
    b0 = sum(GC_N * n[k] * (1 + ROUNDS) for k in timed["band0"])
    b8 = sum(G8_N * n[k] * (1 + ROUNDS * BAND8_ROWS) for k in timed["band8"])
    return {"timed_shapes": len(timed["band0"]), "timed_band8_shapes": len(timed["band8"]), "cached_lines": cached,
            "failed_shapes": failed, "launches": b0 + b8,
            "event_syncs": ROUNDS * GC_N * len(timed["band0"]) + ROUNDS * BAND8_ROWS * G8_N * len(timed["band8"]),
            "stream_syncs": len(timed["band0"]) + len(timed["band8"]),
            "memset_async": 3 if timed["band8"] else 0, "instances": n,
            "instances_assumed": [k for k in n if k not in inst]}


def count_report(rep_file: str, allow_none: bool = True) -> Dict[str, int]:
    out = [subprocess.run(stats_argv(rep_file, r), capture_output=True, text=True, check=True).stdout for r in REPORTS]
    return counts(out[0], out[1], allow_none=allow_none)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rep", help="trace this run to <rep>.nsys-rep, then count it")
    ap.add_argument("--count", help="count an existing .nsys-rep")
    ap.add_argument("--stdin", action="append", default=[], help="a session line (repeatable)")
    ap.add_argument("--env", action="append", default=[], help="K=V for the traced run (repeatable)")
    ap.add_argument("cmd", nargs="*", help="the traced command, after --")
    a = ap.parse_args(argv)
    if bool(a.rep) == bool(a.count):
        ap.error("exactly one of --rep or --count")
    if a.count:
        print(json.dumps(count_report(a.count)))
        return 0
    if not a.cmd:
        ap.error("--rep needs the command to trace after --")
    import os
    env = dict(os.environ)
    for kv in a.env:
        k, sep, v = kv.partition("=")
        if not sep or not k:
            ap.error(f"--env takes K=V, got {kv!r}")
        env[k] = v
    res = subprocess.run(profile_argv(a.rep, a.cmd), input="".join(ln + "\n" for ln in a.stdin), env=env,
                         capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(res.stderr[-4000:])
        return res.returncode
    c = count_report(a.rep + ".nsys-rep")
    print(json.dumps({**c, "gemv_tune": gemv_tune_calc(res.stderr)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
