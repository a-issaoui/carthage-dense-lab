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
    python3 tools/moe_route_stats.py ROUTE.bin LAYERS --adaptive BLOCKS [--margin N] [--half-life TOKENS] [--initial F]
--place writes the N most used blocks (whole trace) as "layer expert" lines, most used first. --adaptive replays the
engine's session-adaptive cache (G359) on the trace's one-row calls: picks, hits, uploads.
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


def rows_as_tokens(ps: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Every row of every pass as a decoded token's one-row calls (a `routedump` of generated tokens scores them in
    multi-row passes; the routing of a row is the same in both)."""
    return [picks[r:r + 1] for p in ps for r in range(p[0].shape[0]) for picks in p]


def last_layers(layers: int, experts: int, blocks: int) -> list:
    """The engine's default cache content (ne1_setup): the last layers first, experts ascending."""
    return [(layer, e) for layer in range(layers - 1, -1, -1) for e in range(experts)][:blocks]


def adaptive(calls: list[np.ndarray], layers: int, experts: int, initial: list, blocks: int, margin: int,
             half_life: int, *, per_token: bool = False) -> dict:
    """The engine's session-adaptive expert cache (N5 G359, native/engine_moe.cu ne1_adapt) replayed on a trace: the
    engine's hits and uploads on the same tokens must equal these. Only one-row layer calls count (batched passes
    neither count nor promote); a call's layer is its position in its pass. Per call: the hits are scored on the
    cache as it stands, each pick adds 1 to its (layer, expert) count, then the call's non-resident picks, in
    descending count (ties: ascending id), each replace the resident block with the smallest count (ties: the lowest
    block; an empty block counts -1) when their count exceeds it by at least margin, the victim looked up again after
    every replacement over the whole cache. After every half_life * layers one-row calls every count is halved.
    per_token: also "per_token": {hits, picks, uploads, n1 (layers with a resident block)} per token, as arrays (the
    cost replay's input, N5 G453: one implementation of the policy)."""
    if not (1 <= margin <= 1000000 and 1 <= half_life <= 1000000) or blocks < 0 or len(initial) > blocks:
        raise ValueError("margin and half_life in 1..1,000,000 (the engine's bounds), blocks >= 0, an initial "
                         "placement within the blocks")
    if any(not (0 <= layer < layers and 0 <= e < experts) for layer, e in initial):
        raise ValueError("initial placement: a (layer, expert) outside the model")
    cnt = np.zeros(layers * experts, dtype=np.int64)
    owner = np.full(blocks, -1, dtype=np.int64)
    where = np.full(layers * experts, -1, dtype=np.int64)
    layer_n = np.zeros(layers, dtype=np.int64)  # resident blocks per layer
    for b, (layer, e) in enumerate(initial):
        if where[layer * experts + e] >= 0:
            raise ValueError(f"initial placement: ({layer}, {e}) twice")
        owner[b], where[layer * experts + e] = layer * experts + e, b
        layer_n[layer] += 1
    picks = hits = uploads = one_row = 0
    hit_tokens: list[int] = []  # hits per token (a token = layers one-row calls)
    tok: dict[str, list[int]] = {"hits": [], "picks": [], "uploads": [], "n1": []}
    for i, c in enumerate(calls):
        if c.shape[0] != 1:
            continue
        li = i % layers
        ids = li * experts + c[0].astype(np.int64)
        res = where[ids] >= 0
        if one_row % layers == 0:
            hit_tokens.append(0)
            for v in tok.values():
                v.append(0)
        picks, hits = picks + ids.size, hits + int(res.sum())
        hit_tokens[-1] += int(res.sum())
        tok["hits"][-1] += int(res.sum())
        tok["picks"][-1] += ids.size
        tok["n1"][-1] += int(layer_n[li] > 0)
        cnt[ids] += 1
        for x in sorted(ids[~res].tolist(), key=lambda x: (-cnt[x], x)) if blocks else ():
            key = np.where(owner >= 0, cnt[np.maximum(owner, 0)], -1)
            v = int(np.argmin(key))
            if cnt[x] - key[v] < margin:
                break  # the candidates' counts only fall from here
            if owner[v] >= 0:
                where[owner[v]] = -1
                layer_n[owner[v] // experts] -= 1
            owner[v], where[x] = x, v
            layer_n[li] += 1
            uploads += 1
            tok["uploads"][-1] += 1
        one_row += 1
        if one_row % (half_life * layers) == 0:
            cnt >>= 1
    q = max(1, len(hit_tokens) // 4)
    k = int(calls[0].shape[1]) if calls else 0
    extra = {"per_token": {k: np.array(v, dtype=np.int64) for k, v in tok.items()}} if per_token else {}
    return {**extra, "blocks": blocks, "margin": margin, "half_life": half_life, "tokens": one_row // layers, "picks": picks,
            "hits": hits, "uploads": uploads, "hit_share": hits / picks if picks else 0.0,
            "hit_share_by_quarter": [sum(hit_tokens[j:j + q]) / (len(hit_tokens[j:j + q]) * layers * k)
                                     for j in range(0, 4 * q, q) if hit_tokens[j:j + q]]}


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
    ap.add_argument("--experts", type=int, default=0, help="experts per layer (default: the largest id seen + 1; "
                    "--adaptive needs the model's)")
    ap.add_argument("--first-layer", type=int, default=0, help="the model layer of the trace's first MoE layer: "
                    "placement files (--place, --initial) name model layers, as CARTHAGE_NE1_PLACEMENT (a model whose "
                    "first layers are dense)")
    ap.add_argument("--blocks", default="", help="block budgets, comma separated")
    ap.add_argument("--place", default=None)
    ap.add_argument("--place-blocks", type=int, default=0)
    ap.add_argument("--adaptive", type=int, default=None, metavar="BLOCKS",
                    help="replay the adaptive cache with this many blocks instead of the statistics")
    ap.add_argument("--rows-as-tokens", action="store_true", help="--adaptive: replay every row of a multi-row trace "
                    "as a decoded token")
    ap.add_argument("--margin", type=int, default=1)
    ap.add_argument("--half-life", type=int, default=128)
    ap.add_argument("--initial", default=None, help="the cache's first content, 'layer expert' lines (default: the "
                    "last layers, as the engine)")
    a = ap.parse_args()
    ps = passes(read_calls(a.route), a.layers)
    if not ps:
        raise SystemExit("empty trace")
    experts = a.experts or 1 + max(int(c.max()) for p in ps for c in p)
    if a.adaptive is not None:
        if not a.experts:
            raise SystemExit("--adaptive needs --experts (the default placement depends on the model's count)")
        if a.initial:
            with open(a.initial) as f:
                first = [(int(x) - a.first_layer, int(y)) for x, y in (ln.split() for ln in f if ln.strip())][:a.adaptive]
        else:
            first = last_layers(a.layers, experts, a.adaptive)
        calls = rows_as_tokens(ps) if a.rows_as_tokens else [c for p in ps for c in p]
        json.dump(adaptive(calls, a.layers, experts, first, a.adaptive, a.margin, a.half_life), sys.stdout, indent=1)
        sys.stdout.write("\n")
        return
    json.dump(stats(ps, [int(b) for b in a.blocks.split(",") if b], experts), sys.stdout, indent=1)
    sys.stdout.write("\n")
    if a.place:
        if a.place_blocks < 1:
            raise SystemExit("--place needs --place-blocks N")
        with open(a.place, "w") as f:
            f.writelines(f"{layer + a.first_layer} {e}\n" for layer, e in top(block_counts(ps), a.place_blocks, a.layers, experts))


if __name__ == "__main__":
    main()
