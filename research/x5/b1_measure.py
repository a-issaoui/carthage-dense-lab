"""X5 B1 step 3: measure the shipped S6 lookup (P0, adaptive k <= 8) and the P1 suffix proposer (ngram 0, adaptive
k <= 16) against plain greedy on the recorded traces, to
check b1_replay.py's calculated cost model against the GPU. Every output must equal the recorded plain greedy trace.
One warm-up, then 2 timed runs per mode per trace; decode tok/s per class = tokens / summed decode time.

  python3 tools/measuring_lock.py run -- python3 research/x5/b1_measure.py TRACES.json OUT.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402

T = json.loads(Path(sys.argv[1]).read_text())
e = native_dense.NativeDense(str(ROOT / T["cbin"]), 4096)
agg = defaultdict(lambda: {"plain": [0, 0.0], "lookup": [0, 0.0], "suffix16": [0, 0.0]})
for r in T["rows"]:
    for mode, lk, ng in (("plain", 0, 3), ("lookup", -8, 3), ("suffix16", -16, 0)):
        e.set_lookup(lk, ng)
        for rep in range(3):
            out = []
            _, s = e.stream(r["prompt"], len(r["out"]), T["eos"], on_token=lambda t, out=out: out.append(t) or True)
            if out != r["out"]:
                raise SystemExit(f"{r['cls']} {r['name']} t{r['turn']} {mode}: output differs from the recorded trace")
            if rep:
                a = agg[r["cls"]][mode]
                a[0] += len(out) - 1
                a[1] += s["decode_ms"] / 1e3
e.set_lookup(0)
e.close()
res = {}
for c, v in agg.items():
    p, lk, sx = (v[k][0] / v[k][1] for k in ("plain", "lookup", "suffix16"))
    res[c] = {"plain_tok_s": round(p, 1), "lookup_tok_s": round(lk, 1), "suffix16_tok_s": round(sx, 1),
              "lookup_x": round(lk / p, 2), "suffix16_x": round(sx / p, 2)}
    print(f"{c:10s} plain {p:7.1f}  lookup {lk:7.1f} x{lk / p:.2f}  suffix16 {sx:7.1f} x{sx / p:.2f}", flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
