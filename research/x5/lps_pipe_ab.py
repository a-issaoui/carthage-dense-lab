"""Net pipeline gain from research/x5/lps_pipe_ab.sh: blocks b1..b8 (orders 2 0 0 2 / 0 2 2 0); each depth-2 block is
paired with its adjacent depth-0 block (b1-b2, b4-b3, b6-b5, b7-b8); within a block pair, values are paired by (run,
passage) and the pair's gain is the median of its 9 ratios tps(d2) / tps(d0) - 1. The block pair is the unit: the
interval is a cluster bootstrap over the 4 block pairs (the 9 values inside a block are not independent hardware
sessions), so it is wide; each pair's gain is printed too. Per-block median decode and the GPU clocks / temperature /
power recorded by the harness (gpu.csv)."""
import csv
import json
import random
import statistics as st
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/w1"


PREFIX = sys.argv[1] if len(sys.argv) > 1 else "pipe"  # pipe: the first (contaminated) run; pipe2: the quiet rerun


def block(n, d):
    p = R / f"{PREFIX}_d{d}_b{n}"
    vals = {(r["run"], r["passage"]): r["decode"] for r in map(json.loads, open(p / "driver.jsonl")) if "decode" in r}
    gpu = list(csv.reader(open(p / "gpu.csv"))) if (p / "gpu.csv").exists() else []
    return vals, gpu


def main():
    order = {1: 2, 2: 0, 3: 0, 4: 2, 5: 0, 6: 2, 7: 2, 8: 0}
    for n, d in order.items():
        v, g = block(n, d)
        x = list(v.values())
        rows = max(0, len(g) - 1)
        print(f"b{n} depth {d}: decode median {st.median(x):.2f} [{min(x):.2f}, {max(x):.2f}]  gpu.csv rows {rows}")
    gains = []
    for a, b in ((1, 2), (4, 3), (6, 5), (7, 8)):  # (depth-2 block, its adjacent depth-0 block)
        va, vb = block(a, 2)[0], block(b, 0)[0]
        raw = [(k, va[k], vb[k], va[k] / vb[k] - 1) for k in sorted(va) if k in vb]  # matched: depth 2 / depth 0
        g = st.median(r[3] for r in raw)
        gains.append(g)
        print(f"pair b{a}/b{b}: gain {g * 100:+.1f}%  raw (run, passage): d2 / d0 tok/s ->",
              "; ".join(f"{k}: {x:.2f} / {y:.2f} ({r * 100:+.1f}%)" for k, x, y, r in raw))
    rng = random.Random(0)
    boot = sorted(st.median(rng.choices(gains, k=len(gains))) for _ in range(10000))
    print(f"net pipeline gain (depth 2 vs 0): median of the {len(gains)} pair gains {st.median(gains) * 100:+.1f}% "
          f"[{boot[250] * 100:+.1f}, {boot[9750] * 100:+.1f}] (cluster bootstrap over pairs: coarse with 4 clusters, "
          f"read the pair gains)")


if __name__ == "__main__":
    main()
