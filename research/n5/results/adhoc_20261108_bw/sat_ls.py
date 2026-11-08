import sys, numpy as np
sys.path.insert(0, "tools")
from scipy.optimize import least_squares
from carthage_cost import data, fit, terms
caps = [data.rows(c) for c in data.captures()]
rows = fit.gemv_rows([c for c in caps if c["rows_m"] == 1])
b = np.array([r["b"] for _, r in rows]) / 1e6; t = np.array([l["us"] for l, _ in rows])
kern = [l["kernel"] for l, _ in rows]; op = [l["op"] for l, _ in rows]; cap = [None]*len(rows)
f = lambda p: p[0] * b / (b + p[2]) + b * 1e3 / p[1]
for bh in (0.0, 0.1, 0.29, 0.6):
    r = least_squares(lambda p: (f([p[0], p[1], bh]) - t) / t, [3, 180])
    e = (f([r.x[0], r.x[1], bh]) - t) / t
    print("bh %.2f t0 %.3f BW %.1f  sum e^2 %.3f  rms %.2f%%" % (bh, r.x[0], r.x[1], (e**2).sum(), 100*np.sqrt((e**2).mean())))
# residual pattern at the toy's parameters, by size bucket and kernel
p = [3.347, 184.343, 0.289]; e = (f(p) - t) / t
import collections
g = collections.defaultdict(list)
for i in range(len(t)):
    key = (kern[i].split("<")[0], op[i].split("+")[0] if op[i] in ("lm_head","embed") else ("small" if b[i] < 1 else "mid" if b[i] < 10 else "big"))
    g[key].append(e[i])
print("toy parameters on the captures (pred - meas) / meas:")
for k, v in sorted(g.items()): print("  %-34s %-8s n %4d mean %+.1f%% min %+.1f%% max %+.1f%%" % (k[0], k[1], len(v), 100*np.mean(v), 100*min(v), 100*max(v)))
print(len(t), "launches")
