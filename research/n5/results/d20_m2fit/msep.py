import sys, statistics as st, numpy as np
sys.path.insert(0, "tools")
from carthage_cost import data, fit, terms
VAR = sys.argv[1]
_gf, _size = terms.gemv_features, terms.size
terms.gemv_features = lambda cap, l: _gf(cap, l) | {"m": float(cap["rows_m"])}
terms.size = lambda l, cap: _size(l, cap) * cap["rows_m"]
base = terms.gemv_d19blk
terms.GEMV["m"] = (lambda f, p: base(f | {"bits": f["bits"] / f["m"]}, p), (3.0, 185.0, 90.0))
terms.GEMV["ma"] = (lambda f, p: base(f | {"bits": f["bits"] / np.power(f["m"], p[3])}, p[:3]), (3.0, 185.0, 90.0, 0.7))
caps = [data.rows(c) for c in data.captures() if c["rows"] > 1]
out = []
for held in caps:
    train = [c for c in caps if c["shape"] != held["shape"]]
    f = fit.fit(train, VAR)
    eager = held["graph"] is False
    gtrain = [c for c in train if c["graph"] == held["graph"]]
    gap = sum(c["gap"] for c in gtrain) / sum(len(c["launches"]) for c in gtrain)
    pr = fit.predict(held, f)
    unk = sum(l["us"] for l, t, _ in pr if t is None)
    tot = sum(t for _, t, _ in pr if t is not None) + gap * len(held["launches"])
    out.append((held["capture"].split("/")[1], tot / (held["span"] - unk) - 1, 1 - unk / held["span"]))
print(VAR, "M>1 by shape: mean %.1f%% worst %.1f%%" % (100*st.mean(abs(e) for _, e, _ in out), 100*max(abs(e) for _, e, _ in out)))
print("  ", " ".join(f"{k}:{e:+.1%}" + ("" if c > 0.999 else f"(cov {c:.0%})") for k, e, c in out))
