"""Net pipeline gain from research/x5/lps_pipe_ab.sh: blocks b1..b8 (orders 2 0 0 2 / 0 2 2 0); each depth-2 block is
paired with its adjacent depth-0 block (b1-b2, b4-b3, b5-b6, b8-b7), values paired by (run, passage); gain = median
over pairs of tps(d2) / tps(d0) - 1, with a bootstrap 95% interval over the pairs; per-block median decode and the
GPU clocks / temperature / power recorded by the harness (gpu.csv)."""
import csv
import json
import random
import statistics as st
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "reports/baselines/runs/carthage-bpts-q25-7b/qwen2.5-7b/w1"


def block(n, d):
    p = R / f"pipe_d{d}_b{n}"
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
    pairs = []
    for a, b in ((1, 2), (4, 3), (6, 5), (7, 8)):  # (depth-2 block, its adjacent depth-0 block)
        va, vb = block(a, 2)[0], block(b, 0)[0]
        pairs += [va[k] / vb[k] - 1 for k in va if k in vb]
    rng = random.Random(0)
    boot = sorted(st.median(rng.choices(pairs, k=len(pairs))) for _ in range(10000))
    print(f"net pipeline gain (depth 2 vs 0): {st.median(pairs) * 100:+.1f}% "
          f"[{boot[250] * 100:+.1f}, {boot[9750] * 100:+.1f}] over {len(pairs)} paired values")


if __name__ == "__main__":
    main()
