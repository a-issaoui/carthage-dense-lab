import sys, statistics as st, numpy as np
sys.path.insert(0, "tools")
from carthage_cost import data, fit, terms
VAR = sys.argv[1]
_gf, _size = terms.gemv_features, terms.size
def gf(cap, l): return _gf(cap, l) | {"m": float(cap["rows_m"])}
def size(l, cap): return _size(l, cap) * cap["rows_m"]
terms.gemv_features, terms.size = gf, size
base = terms.gemv_d19blk
def blk_m(f, p):       # issue work per byte x M: r0 / M (no new constant)
    return base(f | {"bits": f["bits"] / f["m"]}, p)
def blk_ma(f, p):      # r0 / M^a
    t0, bwp, r0, a = p
    return base(f | {"bits": f["bits"] / np.power(f["m"], a)}, (t0, bwp, r0))
def blk_mc(f, p):      # bytes term unchanged + an additive per-row compute term c x (M-1) x b/grid per block-wave
    t0, bwp, r0, c = p
    return base(f, (t0, bwp, r0)) + c * (f["m"] - 1) * f["b"] / 1e6
terms.GEMV["v"] = {"m": (blk_m, (3.0, 185.0, 90.0)), "ma": (blk_ma, (3.0, 185.0, 90.0, 0.7)),
                   "mc": (blk_mc, (3.0, 185.0, 90.0, 5.0)), "none": (base, (3.0, 185.0, 90.0))}[VAR]
caps = [data.rows(c) for c in data.captures()]
errs = {}
for held in caps:
    train = [c for c in caps if c["shape"] != held["shape"]]
    f = fit.fit(train, "v"); pr = fit.predict(held, f)
    tot = sum(t for _, t, _ in pr if t is not None) + f["gap"] * len(held["launches"])
    unk = sum(l["us"] for l, t, _ in pr if t is None)
    errs[held["capture"]] = (held["rows_m"], tot / (held["span"] - unk) - 1)
m1 = [abs(e) for m, e in errs.values() if m == 1]; mm = [(k, m, e) for k, (m, e) in errs.items() if m > 1]
print(VAR, "M=1 mean %.2f%% worst %.2f%% | M>1 mean %.1f%% worst %.1f%%" % (100*st.mean(m1), 100*max(m1), 100*st.mean(abs(e) for _, _, e in mm), 100*max(abs(e) for _, _, e in mm)))
print("  ", " ".join(f"{k.split('/')[1]}:{e:+.1%}" for k, m, e in mm))
print("   consts", [round(x, 3) for x in fit.fit(caps, "v")["gemv"]])
