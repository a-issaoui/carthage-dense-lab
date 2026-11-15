"""rows_model.py ROUTE.bin...: G385's per-expert cost model on a routing dump ([M, k, M * k ids] per MoE layer call).
CPU ms per pass = sum over layer calls and distinct experts of f(rows of that expert), f from cpuexp fixed with the
rows function (384 experts, uniform rows; results/n32/qr/rows_fixed_r*.json), linear between the measured points."""
import struct
import sys
from collections import Counter

import numpy as np

PTS = {1: 56.4748 / 384, 2: 56.4748 / 384, 4: 62.9337 / 384, 8: 85.3529 / 384, 16: 149.3656 / 384}
xs = sorted(PTS)
for path in sys.argv[1:]:
    raw = open(path, "rb").read()
    v = struct.unpack(f"<{len(raw) // 4}i", raw)
    i, calls, tot, blocks, erows, hist = 0, 0, 0.0, 0, 0, Counter()
    while i + 2 <= len(v):
        m, k = v[i], v[i + 1]
        ids = np.array(v[i + 2:i + 2 + m * k]).reshape(m, k)
        i += 2 + m * k
        calls += 1
        for e in np.unique(ids):
            r = int((ids == e).any(1).sum())
            tot += float(np.interp(r, xs, [PTS[x] for x in xs]))
            blocks += 1
            erows += r
            hist[r] += 1
    passes = calls / 48
    top = ", ".join(f"{r}: {n / blocks:.0%}" for r, n in sorted(hist.items()))
    print(f"{path.split('/')[-1]}: {blocks / calls:.1f} blocks and {erows / calls:.1f} expert-rows per layer; "
          f"model {tot / passes:.1f} ms per pass; rows per expert {top}")
