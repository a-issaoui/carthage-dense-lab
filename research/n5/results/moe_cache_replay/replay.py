#!/usr/bin/env python3
"""LRU replay of recorded MoE routing traces (N5 G428): is the engine's 45% expert-cache hit share a policy gap
against the published 66% (arXiv 2608.18261, Qwen3-30B, LRU over 13.4% of the experts) or a different definition?

Input: CARTHAGE_ROUTE_DUMP / `routedump` files (per MoE layer call two int32 [M, k] then M * k expert ids, layers of a
pass in order; read by tools/moe_route_stats.py). Policies, each from an empty cache:
  global     one LRU over all (layer, expert) blocks, capacity C
  per_layer  one LRU per layer, capacity C // layers each
Counting, per call class (decode = one-row calls, multi = M > 1 calls; both update the cache):
  pick       each of the k picks of each row: hit if its block was resident when the call started
  request    each row of a layer call (a token's layer call): hit only if all k picks were resident
A multi-row call looks up all its rows against the cache at the call start, then touches its distinct experts in
first-use order (the engine's batched pass). --rows-as-tokens replays every row of a multi-row trace as a decoded
token instead. The engine's adaptive cache (tools/moe_route_stats.py adaptive(), one-row calls only) is the
comparison column.
    python3 -P replay.py TRACE.bin [TRACE.bin ...] [--layers 48] [--experts 128] [--blocks 823,1021] [--rows-as-tokens]
"""
import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import moe_route_stats as mrs  # noqa: E402


def _zero() -> dict:
    return {"rows": 0, "picks": 0, "pick_hits": 0, "request_hits": 0}


def lru(calls: list, layers: int, capacity: int, per_layer: bool) -> dict:
    """Replay the calls through a global or per-layer LRU; counters per call class ("decode", "multi")."""
    if capacity < 0 or layers < 1:
        raise ValueError("capacity >= 0 and layers >= 1")
    cap = capacity // layers if per_layer else capacity
    caches = [OrderedDict() for _ in range(layers)] if per_layer else [OrderedDict()]
    out = {"decode": _zero(), "multi": _zero()}
    for i, c in enumerate(calls):
        layer = i % layers
        cache = caches[layer] if per_layer else caches[0]
        rows = c.tolist()
        o = out["decode" if len(rows) == 1 else "multi"]
        for row in rows:
            hit = sum((layer, e) in cache for e in row)
            o["rows"] += 1
            o["picks"] += len(row)
            o["pick_hits"] += hit
            o["request_hits"] += hit == len(row)
        if cap == 0:
            continue
        for e in dict.fromkeys(e for row in rows for e in row):  # distinct, in first-use order
            key = (layer, e)
            if key in cache:
                cache.move_to_end(key)
            else:
                cache[key] = None
                if len(cache) > cap:
                    cache.popitem(last=False)
    return out


def shares(o: dict) -> dict:
    return {"rows": o["rows"], "picks": o["picks"],
            "pick": o["pick_hits"] / o["picks"] if o["picks"] else None,
            "request": o["request_hits"] / o["rows"] if o["rows"] else None}


def both(out: dict) -> dict:
    a = {k: out["decode"][k] + out["multi"][k] for k in out["decode"]}
    return {"all": shares(a), "decode": shares(out["decode"])}


def replay(calls: list, layers: int, experts: int, blocks: list, adaptive: bool = True) -> dict:
    res = {}
    for b in blocks:
        r = {"global": both(lru(calls, layers, b, False)), "per_layer": both(lru(calls, layers, b, True)),
             "per_layer_blocks": (b // layers) * layers}
        if adaptive and any(c.shape[0] == 1 for c in calls):
            a = mrs.adaptive(calls, layers, experts, mrs.last_layers(layers, experts, b), b, 1, 128)
            r["adaptive_pick_decode"] = a["hit_share"]
        res[str(b)] = r
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("route", nargs="+")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--blocks", default="823,1021", help="capacities in blocks (13.4%% and 16.6%% of 6,144)")
    ap.add_argument("--rows-as-tokens", action="store_true")
    ap.add_argument("--no-adaptive", action="store_true")
    a = ap.parse_args()
    blocks = [int(x) for x in a.blocks.split(",") if x]
    report = {}
    for path in a.route:
        ps = mrs.passes(mrs.read_calls(path), a.layers)
        calls = mrs.rows_as_tokens(ps) if a.rows_as_tokens else [c for p in ps for c in p]
        rows = sum(int(p[0].shape[0]) for p in ps)
        report[path] = {"passes": len(ps), "tokens": rows, "calls": len(calls), "rows_as_tokens": a.rows_as_tokens,
                        "results": replay(calls, a.layers, a.experts, blocks, not a.no_adaptive)}
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
