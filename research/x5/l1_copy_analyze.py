"""X5 Track L 3: per-class decode-time ratio, self-only blocks vs a hybrid config, paired by request index within
adjacent blocks. Prints per class the median ratio time(self) / time(hybrid) (> 1 = the hybrid is faster) per block
pair, the median over pairs and the copy-pass statistics; checks the gate (code edit >= +25% and no class < -2%,
both on the median over pairs) and that every request's tokens equal the recorded greedy output.
  python3 research/x5/l1_copy_analyze.py RESULTS.jsonl SELF_TAG:HYB_TAG [SELF_TAG:HYB_TAG ...]
"""
import json
import statistics as st
import sys
from collections import defaultdict


def main(path, pairs):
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
        if c == "code_edit" and med < 1.25:
            ok = False
        if med < 0.98:
            ok = False
    print("GATE", "PASS" if ok and not bad else "FAIL")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
