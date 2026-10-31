import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import trackb as T
from b1_replay_copy import Index
from collections import defaultdict
rows = json.load(open(sys.argv[1]))["rows"]

class Flat(T.Cost):
    def __init__(self, rel):
        self.kind = "flat"; self.rel = rel
for name, rel in (("target 1+0.02(R-1)", {r: 1.0 + 0.02 * (r - 1) for r in range(1, 17)}),
                  ("target-sum 1+0.075(R-1)", {r: 1.0 + 0.075 * (r - 1) for r in range(1, 17)})):
    cost = Flat(rel)
    print("==", name)
    for h in (False, True):
        for pol in ["P1", "ORc-16", "CA-m-probe", "DP-P1", "DP-W4", "DP-ALL2", "DP-COPY4"]:
            hist = Index() if h else None
            per = defaultdict(lambda: [0, 0.0, 0.0, 0])
            state = [T.Hazard(), [1.0, 1.0], [0] * 17, 0] if pol.startswith("CA") else None
            for r in rows:
                if pol.startswith("DP-"):
                    n, tp, ts, ps = T.dp_ceiling(r["prompt"], r["out"], pol[3:], cost, hist)
                else:
                    n, tp, ts, ps = T.simulate(r["prompt"], r["out"], pol, cost, hist, state)
                p = per[r["cls"]]; p[0] += n; p[1] += tp; p[2] += ts; p[3] += ps
                if hist is not None:
                    for t in r["prompt"] + r["out"]:
                        hist.push(t)
            print(f"{pol + (' +h' if h else ''):14s} " + " ".join(f"{c}:{per[c][0]/per[c][3]:.2f}/x{per[c][1]/per[c][2]:.2f}" for c in ["code_edit","rag","json","math","chat","agent"]), flush=True)
