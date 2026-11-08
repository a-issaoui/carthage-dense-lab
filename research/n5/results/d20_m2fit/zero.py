import sys, collections
sys.path.insert(0, "tools")
from carthage_cost import data, fit
caps = [data.rows(c) for c in data.captures()]
m1 = [c for c in caps if c["rows_m"] == 1]; mm = [c for c in caps if c["rows_m"] > 1]
f = fit.fit(m1, "d19blk")
agg = collections.defaultdict(lambda: [0.0, 0.0])
for c in mm:
    pr = fit.predict(c, f)
    unk = sum(l["us"] for l, t, _ in pr if t is None)
    tot = sum(t for _, t, _ in pr if t is not None) + f["gap"] * len(c["launches"])
    g = sum(l["us"] for l, t, lv in pr if lv == "gemv"); gp = sum(t for l, t, lv in pr if lv == "gemv")
    print(f"{c['capture']:16s} M {c['rows_m']:2d} span {c['span']:8.1f} pred {tot:8.1f} err {tot/(c['span']-unk)-1:+7.1%} cover {1-unk/c['span']:.0%}  gemv {gp/g-1:+6.1%}")
    for l, t, _lv in pr:
        if t is not None: a = agg[(l["algo"], c["rows_m"])]; a[0] += l["us"]; a[1] += t
print({k: f"{v[1]/v[0]-1:+.0%}" for k, v in sorted(agg.items())})
