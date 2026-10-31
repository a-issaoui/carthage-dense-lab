"""Hostile review: CA-m sensitivity to request order and state sharing (interp curve, no history)."""
import json, random, sys
from collections import defaultdict
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import trackb as T
rows = json.load(open("/home/anarchy/Dev/nvidia/research/x5/results/b1_traces_q15.json"))["rows"]
cost = T.Cost("interp:qwen2.5-1.5b-m0")
def go(order, mode, pol="CA-m"):
    per = defaultdict(lambda: [0.0, 0.0])
    state = None
    for r in order:
        if pol.startswith("CA") and (state is None or mode == "reset"):
            state = [T.Hazard(), [1.0, 1.0], [0]*17, 0]
        n, tp, ts, ps = T.simulate(r["prompt"], r["out"], pol, cost, None, state if pol.startswith("CA") else None)
        per[r["cls"]][0] += tp; per[r["cls"]][1] += ts
    return {c: round(v[0]/v[1], 3) for c, v in per.items()}
cls = ["code_edit","rag","json","math","chat","agent"]
def show(name, d): print(f"{name:28s}", " ".join(f"{c[:6]}={d[c]:.3f}" for c in cls)); sys.stdout.flush()
if __name__ == "__main__":
    show("P1 (orig order)", go(rows, "shared", "P1"))
    show("CA-m shared, orig order", go(rows, "shared"))
    show("CA-m reset per request", go(rows, "reset"))
    show("CA-m shared, reversed", go(rows[::-1], "shared"))
    for s in range(3):
        o = rows[:]; random.Random(s).shuffle(o)
        show(f"CA-m shared, shuffle {s}", go(o, "shared"))
