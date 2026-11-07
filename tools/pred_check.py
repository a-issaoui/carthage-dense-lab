"""Predicted vs measured, side by side (N5 E12): a queue's last step, so a model miss cannot go unnoticed.

  python3 tools/pred_check.py research/n5/predictions/qNN.json     exit 1 if any row is a MODEL BUG or unmeasured

A predictions file is a JSON list. Each row:
  key        a name ("A1 decode 1.5B 32k")
  source     the register row it comes from ("FIXES A1")
  unit       for the report
  predicted  a number, or [lo, hi] (a predicted range: the miss is measured from the nearer end)
  tol        relative tolerance (default 0.15, the CLAUDE.md rule); 0 means exact (equality, D9's exact class)
  bound      instead of predicted: "<= x" or ">= x" (a gate-style bound, e.g. an NLL delta's upper CI)
  measure    where the measurement is:
    {"kind": "wlong_tps", "run": DIR}         median over runs of 1 / median inter-token time (driver.jsonl)
    {"kind": "wlong_ttft", "run": DIR}        median first-token time in seconds
    {"kind": "ratio", "run": A, "base": B, "row": "w1" | "w128" | "wlong" | "w2", "n": 4}
                                              decode rate of A / B (w2: the batch's decode_agg for n requests)
    {"kind": "delta_upper", "file": LOG}      the largest upper CI bound in a long_nll delta log (one line per corpus)
    {"kind": "regex", "file": F, "re": R}     the first group of the first match, as a float
    {"kind": "pytest", "file": F, "field": W} one count ("failed", "passed", "error"...) from pytest's last summary line;
                                              pytest omits a zero count, so an absent one is 0 (N5 E33);
                                              a tools/run_suite.py log is read from its 'SUITE: {...}' total (N5 E74)
    {"kind": "json_diff", "file": F, "key": K, "file2": F2, "key2": K2}
                                              json(F, K) - json(F2, K2): a difference of two measured values
    {"kind": "json_ratio", ...}                same fields: json(F, K) / json(F2, K2), a paired A/B's ratio (G164)
    {"kind": "json", "file": F, "key": K}     a number in a JSON file (K: dotted path; a key that itself holds dots,
                                              e.g. an ncu metric name, matches whole: N5 E42), e.g. tools/token_split.py's
  drill      optional: the next trace level to run when this row misses (N5 D11: a miss drills down one level, e.g.
             "nsys: tools/profile_decode.py MODEL --tool nsys --mode decodeprof --context N" or "ncu: ..."); printed
             under the table for every MODEL BUG, so the next planned queue carries it
Paths are relative to the repository root. A missing file or an unparsable value is UNMEASURED, which also fails:
a queue cannot pass by losing its evidence."""
import ast
import itertools
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.15
SUMMARY = re.compile(r"^=*\s*((\d+ \w+(, )?)+|no tests ran) in [\d.]+s\b")  # pytest's final line, with or without -q


def _wlong(run, field, kind="wlong", n=None):
    rows = [json.loads(line) for line in (ROOT / run / "driver.jsonl").read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("kind") == kind and (n is None or r.get("n") == n)]
    if not rows:
        raise ValueError(f"no {kind} rows" + (f" with n = {n}" if n else ""))
    if kind == "w2":  # closed batch: aggregate decode rate once every request has its first token
        return statistics.median(r["decode_agg"] for r in rows)
    if field == "ttft":
        return statistics.median(r["t"][0] for r in rows)
    return statistics.median(1.0 / statistics.median(b - a for a, b in itertools.pairwise(r["t"])) for r in rows)


def measure(m):
    kind = m["kind"]
    if kind == "wlong_tps":
        return _wlong(m["run"], "tps")
    if kind == "wlong_ttft":
        return _wlong(m["run"], "ttft")
    if kind == "ratio":  # candidate / base decode rate of two runs of one workload (a paired A/B in one queue)
        row, n = m.get("row", "wlong"), m.get("n")
        return _wlong(m["run"], "tps", row, n) / _wlong(m["base"], "tps", row, n)
    if kind == "delta_upper":
        ups = re.findall(r"delta [-+]?[\d.]+ \[[-+]?[\d.]+, ([-+]?[\d.]+)\]", (ROOT / m["file"]).read_text())
        if not ups:
            raise ValueError("no delta line")
        return max(float(u) for u in ups)  # one line per corpus (wt2, src): the bound holds on every one
    if kind == "json_ratio":  # N5 G164: candidate over base of one workload measured twice in one queue
        return (measure({"kind": "json", "file": m["file"], "key": m["key"]})
                / measure({"kind": "json", "file": m["file2"], "key": m["key2"]}))
    if kind == "json_diff":  # N5 D18d: e.g. one kernel's time in two runs
        return (measure({"kind": "json", "file": m["file"], "key": m["key"]})
                - measure({"kind": "json", "file": m["file2"], "key": m["key2"]}))
    if kind == "json":
        v = json.loads((ROOT / m["file"]).read_text())
        rest = m["key"]
        while rest:  # N5 E42: the longest dotted prefix that is a key ("dt1.gpu__time_duration.sum": dt1, then the metric)
            parts = rest.split(".")
            n = next((i for i in range(len(parts), 0, -1) if ".".join(parts[:i]) in v), None) if isinstance(v, dict) else None
            if n is None:
                raise KeyError(rest)
            v, rest = v[".".join(parts[:n])], ".".join(parts[n:])
        return float(v)
    if kind == "regex":
        g = re.search(m["re"], (ROOT / m["file"]).read_text())
        if not g:
            raise ValueError(f"no match for {m['re']!r}")
        return float(g.group(1))
    if kind == "pytest":  # N5 E33: "190 passed in 69.85s" carries no "0 failed", so a regex cannot measure a zero
        text = (ROOT / m["file"]).read_text().splitlines()
        suite = [s for s in text if s.startswith("SUITE: {")]
        if suite:  # N5 E74: run_suite.py's total, every count present
            return float(ast.literal_eval(suite[-1][len("SUITE: "):].split("}")[0] + "}")[m["field"]])
        lines = [s for s in text if SUMMARY.match(s)]
        if not lines:
            raise ValueError("no pytest summary line")
        counts = {w.rstrip("s"): int(n) for n, w in re.findall(r"(\d+) (\w+)", lines[-1].split(" in ")[0])}
        return float(counts.get(m["field"].rstrip("s"), 0))
    raise ValueError(f"unknown measure kind {kind!r}")


def judge(row, got):
    """(verdict, miss): miss is the relative distance from the prediction (signed), None for bounds."""
    if "bound" in row:
        op, x = row["bound"].split()
        ok = got <= float(x) if op == "<=" else got >= float(x)
        return ("OK" if ok else "MODEL BUG"), None
    p = row["predicted"]
    lo, hi = (p, p) if isinstance(p, (int, float)) else p
    tol = row.get("tol", TOL)  # tol 0: exact, only the predicted value (or range) passes
    if lo <= got <= hi:
        miss = 0.0
    else:  # N5 E30: a bound of 0 has no relative distance; the absolute one is used (queue 19b: suite failed 1 vs 0)
        edge = hi if got > hi else lo
        miss = got - edge if edge == 0 else got / edge - 1
    return ("OK" if abs(miss) <= tol else "MODEL BUG"), miss


def check(rows):
    out, bad = [], 0
    for row in rows:
        try:
            got = measure(row["measure"])
        except (OSError, ValueError, KeyError, ZeroDivisionError, json.JSONDecodeError) as e:
            out.append((row, None, "UNMEASURED", None, str(e)))
            bad += 1
            continue
        verdict, miss = judge(row, got)
        bad += verdict != "OK"
        out.append((row, got, verdict, miss, ""))
    return out, bad


def fmt_pred(row):
    if "bound" in row:
        return row["bound"]
    p = row["predicted"]
    return f"{p:g}" if isinstance(p, (int, float)) else f"{p[0]:g}-{p[1]:g}"


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    rows = json.loads(Path(argv[1]).read_text())
    out, bad = check(rows)
    print("| key | source | predicted | measured | miss | verdict |\n|---|---|---|---|---|---|")
    for row, got, verdict, miss, why in out:
        m = "-" if got is None else f"{got:.4g} {row.get('unit', '')}".strip()
        d = "-" if miss is None else f"{miss:+.1%}"
        print(f"| {row['key']} | {row.get('source', '')} | {fmt_pred(row)} | {m} | {d} | {verdict}{' (' + why + ')' if why else ''} |")
    print(f"\n{len(out) - bad} / {len(out)} OK" + (f", {bad} to explain (MODEL BUG or UNMEASURED)" if bad else ""))
    drills = [(row["key"], row["drill"]) for row, _, verdict, _, _ in out if verdict == "MODEL BUG" and row.get("drill")]
    if drills:  # D11: the next trace level for each miss, for the next planned queue
        print("\ndrill down (next level, next planned queue):")
        for key, cmd in drills:
            print(f"- {key}: {cmd}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
