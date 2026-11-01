"""X5 Track L 3: per-class decode-time ratio, self-only blocks vs a hybrid config, paired by request index within
adjacent blocks. Prints per class the median ratio time(self) / time(hybrid) (> 1 = the hybrid is faster) per block
pair, the median over pairs and the copy-pass statistics; checks the gate (code edit >= +25% and no class < -2%,
both on the median over pairs) and that every request's tokens equal the recorded greedy output. --gate=CODE,FLOOR
(first) replaces the thresholds (TL4 vs KC3: --gate=1.05,0.99).
  python3 research/x5/l1_copy_analyze.py [--gate=CODE,FLOOR] RESULTS.jsonl BASE_TAG:NEW_TAG [BASE_TAG:NEW_TAG ...]
"""
import json
import statistics as st
import sys
from collections import defaultdict


def main(path, pairs, code_min=1.25, floor=0.98):
    rows = [json.loads(line) for line in open(path)]
    by = defaultdict(dict)
    for r in rows:
        by[r["tag"]][r["i"]] = r
    bad = [r for r in rows if not r["same_as_gen"]]
    print(f"{len(rows)} requests; tokens != the recorded greedy output: {len(bad)}")
    gains = defaultdict(list)
    for pr in pairs:
        a, b = pr.split(":")
        per = defaultdict(list)
        for i, ra in by[a].items():
            rb = by[b].get(i)
            if rb:
                per[ra["cls"]].append(ra["decode_s"] / rb["decode_s"])
        for c, v in per.items():
            gains[c].append(st.median(v))
    ok = True
    for c, g in sorted(gains.items()):
        med = st.median(g)
        hyb = [r for t in {p.split(":")[1] for p in pairs} for r in by[t].values() if r["cls"] == c]
        cp = sum(r["copy_passes"] for r in hyb) / max(1, sum(r["passes"] for r in hyb))
        acc = sum(r["copy_accepted"] for r in hyb) / max(1, sum(r["copy_passes"] for r in hyb))
        print(f"{c:10s} speedup per pair {[round(x, 3) for x in g]} median x{med:.3f} | copy passes {cp:.2f} of all, "
              f"{acc:.2f} accepted per copy pass")
        if c == "code_edit" and med < code_min:
            ok = False
        if med < floor:
            ok = False
    print("GATE", "PASS" if ok and not bad else "FAIL")


if __name__ == "__main__":
    a = sys.argv[1:]
    g = [1.25, 0.98]
    if a[0].startswith("--gate="):
        g = [float(x) for x in a.pop(0)[7:].split(",")]
    main(a[0], a[1:], *g)
