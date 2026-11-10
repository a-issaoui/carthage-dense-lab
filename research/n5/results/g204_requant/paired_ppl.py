"""Paired per-chunk perplexity ratio A / B from two running-ppl logs (N5 G204).

Reads Carthage's "[chunk i/N] ppl so far P" lines or llama-perplexity's "[i]P," list, recovers each chunk's mean NLL
from the running values (equal-size chunks: nll_i = i ln P_i - (i - 1) ln P_{i-1}), and bootstraps the ratio
exp(mean(nll_A - nll_B)) over chunks (seed 0, 10,000 resamples, 95% two-sided).

    python3 paired_ppl.py A.txt B.txt
"""
import math
import re
import sys

import numpy as np


def chunk_nll(path):
    text = open(path).read()
    run = [float(p) for p in re.findall(r"\[chunk \d+/\d+\] ppl so far ([0-9.]+)", text)]
    if not run:
        run = [float(p) for p in re.findall(r"\[\d+\]([0-9.]+),", text)]
    s = np.array([(i + 1) * math.log(p) for i, p in enumerate(run)])
    return np.diff(s, prepend=0.0)


def main():
    a, b = chunk_nll(sys.argv[1]), chunk_nll(sys.argv[2])
    if len(a) != len(b):
        sys.exit(f"chunk counts differ: {len(a)} vs {len(b)}")
    d = a - b
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), size=(10000, len(d)))].mean(axis=1)
    lo, hi = np.exp(np.percentile(boot, [2.5, 97.5]))
    print(f"{len(d)} chunks: ppl A {math.exp(a.mean()):.4f}, B {math.exp(b.mean()):.4f}, "
          f"ratio A / B {math.exp(d.mean()):.4f} [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
