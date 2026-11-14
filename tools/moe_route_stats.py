#!/usr/bin/env python3
"""Routing statistics of a MoE trace (N5 G354, trace M0): what the cost model needs and what a static placement gets.

Input: a CARTHAGE_ROUTE_DUMP / `carthage-native routedump` file: per MoE layer call two int32 [M, k] and M * k expert
ids (native/engine_moe.cu), the layers of a pass in order. Output (JSON):
  touched       distinct experts per layer per pass (mean / max): prefill_pass's `touched`
  rows_hist     rows per touched expert, pooled (count per row count): prefill_pass's `counts`
  top_share     share of all picks going to the most used 1 / 5 / 10 / 20 / 50% of the (layer, expert) blocks
  placement     for each block budget: the share of picks served by the most used blocks, chosen on the first half of
                the passes and scored on the second half (held out), and in sample (the upper bound)
    python3 tools/moe_route_stats.py ROUTE.bin LAYERS [--blocks N,N,...] [--place OUT.txt --place-blocks N]
--place writes the N most used blocks (whole trace) as "layer expert" lines, most used first.
"""
import argparse
import json
import sys
from collections import Counter

import numpy as np


def read_calls(path: str) -> list[np.ndarray]:
    """Every layer call's picks as an [M, k] array, in file order."""
    raw = np.fromfile(path, dtype=np.int32)
    calls, i = [], 0
    while i < raw.size:
        if i + 2 > raw.size:
            raise ValueError(f"{path}: truncated header at word {i}")
        m, k = int(raw[i]), int(raw[i + 1])
        if m < 1 or k < 1 or i + 2 + m * k > raw.size:
            raise ValueError(f"{path}: bad call [M {m}, k {k}] at word {i}")
        calls.append(raw[i + 2:i + 2 + m * k].reshape(m, k))
        i += 2 + m * k
    return calls


def passes(calls: list[np.ndarray], layers: int) -> list[list[np.ndarray]]:
    if layers < 1 or len(calls) % layers:
        raise ValueError(f"{len(calls)} layer calls are not whole passes of {layers} layers")
    out = [calls[i:i + layers] for i in range(0, len(calls), layers)]
    for p in out:
        if len({c.shape for c in p}) != 1:
            raise ValueError("a pass whose layers differ in rows or k: wrong LAYERS?")
    if len({p[0].shape[1] for p in out}) > 1:
        raise ValueError("passes with different k: not one model's trace")
    return out


def block_counts(ps: list[list[np.ndarray]]) -> Counter:
    c: Counter = Counter()
    for p in ps:
        for layer, picks in enumerate(p):
            ids, n = np.unique(picks, return_counts=True)
            for e, v in zip(ids.tolist(), n.tolist(), strict=True):
                c[(layer, e)] += v
    return c


def served(chosen: set, c: Counter) -> float:
    total = sum(c.values())
    return sum(v for b, v in c.items() if b in chosen) / total if total else 0.0


def top(c: Counter, n: int, layers: int = 0, experts: int = 0) -> list:
    """The n most used blocks, ties by (layer, expert): the same trace gives the same placement. With the block
    universe given, blocks the trace never used fill what is left of the budget (a placement leaves no slot empty)."""
    seen = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    rest = ((layer, e) for layer in range(layers) for e in range(experts) if (layer, e) not in c)
    return ([b for b, _ in seen] + list(rest))[:n]


def stats(ps: list[list[np.ndarray]], blocks: list[int], experts: int) -> dict:
    layers = len(ps[0])
    touched = [len(np.unique(picks)) for p in ps for picks in p]
    rows_hist: Counter = Counter()
    for p in ps:
        for picks in p:
            rows_hist.update(np.unique(picks, return_counts=True)[1].tolist())
    allc = block_counts(ps)
    total, ranked = sum(allc.values()), sorted(allc.values(), reverse=True)
    n_blocks = layers * experts
    half = len(ps) // 2
    fit, held = block_counts(ps[:half]), block_counts(ps[half:])
    return {
        "passes": len(ps), "layers": layers, "rows_per_pass": sorted({int(p[0].shape[0]) for p in ps}),
        "k": int(ps[0][0].shape[1]), "picks": total, "blocks_used": len(allc), "blocks": n_blocks,
        "touched": {"mean": float(np.mean(touched)), "max": int(np.max(touched))},
        "rows_hist": {str(r): n for r, n in sorted(rows_hist.items())},
        "top_share": {str(pc): sum(ranked[:max(1, n_blocks * pc // 100)]) / total for pc in (1, 5, 10, 20, 50)},
        "placement": {str(n): {"held_out": served(set(top(fit, n, layers, experts)), held) if half else None,
                               "in_sample": served(set(top(allc, n, layers, experts)), allc)} for n in blocks},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("route")
    ap.add_argument("layers", type=int)
    ap.add_argument("--experts", type=int, default=0, help="experts per layer (default: the largest id seen + 1)")
    ap.add_argument("--blocks", default="", help="block budgets, comma separated")
    ap.add_argument("--place", default=None)
    ap.add_argument("--place-blocks", type=int, default=0)
    a = ap.parse_args()
    ps = passes(read_calls(a.route), a.layers)
    if not ps:
        raise SystemExit("empty trace")
    experts = a.experts or 1 + max(int(c.max()) for p in ps for c in p)
    json.dump(stats(ps, [int(b) for b in a.blocks.split(",") if b], experts), sys.stdout, indent=1)
    sys.stdout.write("\n")
    if a.place:
        if a.place_blocks < 1:
            raise SystemExit("--place needs --place-blocks N")
        with open(a.place, "w") as f:
            f.writelines(f"{layer} {e}\n" for layer, e in top(block_counts(ps), a.place_blocks, a.layers, experts))


if __name__ == "__main__":
    main()
