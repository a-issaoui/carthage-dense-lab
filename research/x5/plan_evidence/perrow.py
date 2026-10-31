import json, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import trackb as T
from b1_replay_copy import Index
rows = json.load(open(sys.argv[1]))["rows"]
cost = T.Cost("interp:qwen2.5-1.5b-m0")
hist = Index()
print(f"{'cls':9s} {'name':24s} t  {'P1':>12s} {'P1+h':>12s} {'DP-P1':>6s} {'DP-W4h':>6s} {'COPY4':>6s} {'COPY4h':>6s}")
for r in rows:
    a = T.simulate(r["prompt"], r["out"], "P1", cost)
    b = T.simulate(r["prompt"], r["out"], "P1", cost, hist)
    c = T.dp_ceiling(r["prompt"], r["out"], "P1", cost)
    d = T.dp_ceiling(r["prompt"], r["out"], "W4", cost, hist)
    e = T.dp_ceiling(r["prompt"], r["out"], "COPY4", cost)
    f = T.dp_ceiling(r["prompt"], r["out"], "COPY4", cost, hist)
    sp = lambda x: x[1] / x[2]
    print(f"{r['cls']:9s} {r['name'][:24]:24s} {r['turn']}  {a[0]/a[3]:5.2f} x{sp(a):4.2f} {b[0]/b[3]:5.2f} x{sp(b):4.2f} {sp(c):6.2f} {sp(d):6.2f} {sp(e):6.2f} {sp(f):6.2f}")
    for t in r["prompt"] + r["out"]:
        hist.push(t)
