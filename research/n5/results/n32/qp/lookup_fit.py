"""lookup_fit.py RECORD.json: the lookup pass histogram of an E2E row and the measured cost of an M-row pass.

Per turn: tokens = 1 + plain steps + sum over passes (accepted + 1) (capi_dense.cpp), so plain = out - 1 - sum(acc + 1).
Fit decode_s = c_plain x plain + sum_b c_b x passes in rows bucket b (rows = drafted + 1), least squares over turns.
"""
import json
import sys
from collections import Counter

import numpy as np

BUCKETS = ((2, 2), (3, 4), (5, 8), (9, 16))
rec = json.load(open(sys.argv[1]))
hist: Counter = Counter()
X, y, kinds = [], [], []
for t in rec["tasks"]:
    for x in t.get("turns", []):
        out, ttft, wall = x.get("output_tokens"), x.get("ttft_client_s"), x.get("wall_s")
        if not out or ttft is None or wall is None:
            continue
        passes = x.get("lookup_passes", [])
        for d, a, n in passes:
            hist[(d, a)] += n
        plain = out - 1 - sum((a + 1) * n for _, a, n in passes)
        row = [plain] + [sum(n for d, _, n in passes if lo <= d + 1 <= hi) for lo, hi in BUCKETS]
        X.append(row)
        y.append(wall - ttft)
        kinds.append("edit" if any(u["name"] in ("Edit", "Write") for u in x.get("tool_uses", [])) else "other")
P = sum(hist.values())
D = sum(d * n for (d, _), n in hist.items())
A = sum(a * n for (_, a), n in hist.items())
print(f"turns {len(y)}  passes {P}  drafted {D}  accepted {A}  accepted/pass {A / P:.2f}  accepted/drafted {A / D:.2f}")
print(f"passes with 0 accepted: {sum(n for (_, a), n in hist.items() if a == 0)} ({sum(n for (_, a), n in hist.items() if a == 0) / P:.0%})")
print("rows  passes  accepted/pass  full-accept share")
for lo, hi in BUCKETS:
    sel = {k: n for k, n in hist.items() if lo <= k[0] + 1 <= hi}
    n = sum(sel.values())
    if n:
        print(f"{lo:2d}-{hi:<2d} {n:6d}  {sum(a * c for (_, a), c in sel.items()) / n:12.2f}  "
              f"{sum(c for (d, a), c in sel.items() if a == d) / n:8.0%}")
Xa, ya = np.array(X, float), np.array(y, float)
plain_all, tok_all = Xa[:, 0].sum(), sum(r[0] for r in X)
coef, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
res = ya - Xa @ coef
print("fit [ms]: plain token %.1f; pass at rows " % (1e3 * coef[0])
      + ", ".join(f"{lo}-{hi}: {1e3 * c:.0f}" for (lo, hi), c in zip(BUCKETS, coef[1:], strict=True))
      + f"; residual rms {1e3 * res.std():.0f} ms per turn of mean {ya.mean():.1f} s")
print(f"decode total {ya.sum():.1f} s; plain steps {int(plain_all)}; time in passes [fit] {(Xa[:, 1:] @ coef[1:]).sum():.1f} s")
for k in ("edit", "other"):
    idx = [i for i, v in enumerate(kinds) if v == k]
    p = Xa[idx, 1:].sum()
    print(f"{k}: turns {len(idx)}, decode {ya[idx].sum():.1f} s, passes {int(p)}")
