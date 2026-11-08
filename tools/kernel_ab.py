#!/usr/bin/env python3
"""N5 H8: per-kernel paired A/B from nsys kernel summaries (PREFIX.kernels.csv, tools/profile_decode.py --tool nsys):
the same workload captured with a base binary and a candidate binary, interleaved (base, cand, base, cand, ...).

  python3 tools/kernel_ab.py --kernel REGEX --base A1 A2 ... --cand B1 B2 ... [--out FILE.json]

For each kernel name matching REGEX: its time per launch (Total Time / Instances) in each capture, and per pair the
candidate / base ratio; the summary is the median ratio with its min / max over the pairs, and under "total" the same
for the matching kernels' summed time (the time-weighted ratio, what a prediction is stated on). The instance counts
must agree in every capture (the same launches, or the comparison is refused).

The kernels the regex does not select are the control: SASS-identical in an H8 A/B, so their time-weighted ratio
measures what moved between the captures (clocks, temperature). total.vs_rest_* is the selected kernels' ratio over
the control's in the same pair (N5 E87: queue 48's identical kernels moved 0.984 [0.955, 1.014], as much as the
prediction's tolerance)."""
import argparse
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path


def per_launch(prefix: str, pattern: re.Pattern, select: bool = True) -> dict[str, tuple[float, int]]:
    """{kernel name: (ns per launch, instances)} for the kernels of PREFIX.kernels.csv matching pattern (with select
    False, those not matching it)."""
    lines = Path(f"{prefix}.kernels.csv").read_text().splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith("Time (%),"))  # nsys prints its progress lines first
    out = {}
    for row in csv.DictReader(lines[head:]):
        if bool(pattern.search(row["Name"])) == select:
            n = int(row["Instances"])
            out[row["Name"]] = (float(row["Total Time (ns)"]) / n, n)
    return out


def compare(base: list[str], cand: list[str], pattern: re.Pattern) -> dict:
    if len(base) != len(cand) or not base:
        raise SystemExit("kernel_ab: one candidate capture per base capture, at least one pair")
    pairs = [(per_launch(b, pattern), per_launch(c, pattern)) for b, c in zip(base, cand, strict=True)]
    names = sorted(set().union(*(set(b) | set(c) for b, c in pairs)))
    if not names:
        raise SystemExit(f"kernel_ab: no kernel matches {pattern.pattern!r}")
    out = {}
    for name in names:
        ratios = []
        for (b, c), pb in zip(pairs, base, strict=True):
            if name not in b or name not in c or b[name][1] != c[name][1] or b[name][1] != pairs[0][0].get(name, (0, -1))[1]:
                # the same launches in every capture, not only within a pair (Codex q48 #3: one workload)
                raise SystemExit(f"kernel_ab: {name}: launches differ at pair {pb} ({b.get(name)} vs {c.get(name)})")
            ratios.append(c[name][0] / b[name][0])
        out[name] = {"ratio_median": st.median(ratios), "ratio_min": min(ratios), "ratio_max": max(ratios),
                     "base_ns": st.median(b[name][0] for b, _ in pairs), "instances": pairs[0][0][name][1]}
    tot = [sum(t * n for t, n in c.values()) / sum(t * n for t, n in b.values()) for b, c in pairs]
    out["total"] = {"ratio_median": st.median(tot), "ratio_min": min(tot), "ratio_max": max(tot), "kernels": len(names)}
    rest = [(per_launch(b, pattern, False), per_launch(c, pattern, False)) for b, c in zip(base, cand, strict=True)]
    if all(b and c for b, c in rest):
        counts = {k: n for k, (_, n) in rest[0][0].items()}
        if any({k: n for k, (_, n) in x.items()} != counts for pair in rest for x in pair):
            # the control is the same launches too, or its ratio is a count ratio (Codex E87 r1 #1)
            raise SystemExit("kernel_ab: the control kernels' launches differ between captures")
        ctl = [sum(t * n for t, n in c.values()) / sum(t * n for t, n in b.values()) for b, c in rest]
        vs = [t / r for t, r in zip(tot, ctl, strict=True)]
        out["total"].update({"rest_ratio_median": st.median(ctl), "vs_rest_median": st.median(vs),
                             "vs_rest_min": min(vs), "vs_rest_max": max(vs)})
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, help="regex on the kernel name")
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--cand", nargs="+", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = compare(a.base, a.cand, re.compile(a.kernel))
    for name, r in rep.items():
        if name == "total":
            print(f"{r['ratio_median']:.4f} [{r['ratio_min']:.4f}, {r['ratio_max']:.4f}]  total over {r['kernels']} kernels")
            if "vs_rest_median" in r:
                print(f"{r['vs_rest_median']:.4f} [{r['vs_rest_min']:.4f}, {r['vs_rest_max']:.4f}]  over the other kernels"
                      f" (they moved {r['rest_ratio_median']:.4f})")
            continue
        print(f"{r['ratio_median']:.4f} [{r['ratio_min']:.4f}, {r['ratio_max']:.4f}]  {r['base_ns']:9.0f} ns x {r['instances']}"
              f"  {name[:100]}")
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
