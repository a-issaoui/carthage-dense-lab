#!/usr/bin/env python3
"""N35 KAT routing study, step 3: the statistics of routes.npz (q35_route.py) -> summary.json. numpy only.

    python3 -P q35_route_stats.py ROUTES.npz OUT.json [ROUTE_DUMP.bin]

Reused from tools/moe_route_stats.py (written for the 30B's traces): its trace format (ROUTE_DUMP.bin is written in
it when asked: one [1, 8] call per layer per token, so its CLI runs on this study's routing), stats() (top_share,
placement held out on the second half) and adaptive() (the engine's session-adaptive cache, G359).

Tokens. The prefix (tools + system prompt) is the same text in every sequence and the model is causal, so its routing
is the same in each (checked here): every statistic over "distinct tokens" counts the prefix once (from the first
sequence) and every conversation once. Cache replays run on whole sequences (prefix then conversation).
Parts: prefix / input (user turn, tool results, chat markers) / output (what the model wrote) / conversation (both).
A cache slot holds one (layer, expert) block of the 40 x 256 = 10,240; a token touches 40 x 8 = 320 slots.
  lru      least recently used, demand loading
  belady   farthest next use (the offline optimum for demand loading), within the replayed stream
  static   the N most used blocks of a fitting set, scored on a held-out set, never updated
Replays: "cold" = each sequence alone from an empty cache, summed; "session" = the sequences one after the other
through one cache (the prefix is then replayed once per task, as a server without a kept prefix would).
Bytes: a miss copies one expert = 3 matrices of 2048 x 512 weights at 4 bits = 1,572,864 bytes [calc] (Q4_K_M files
are nearer 4.8 bits per weight; scale accordingly).
"""
import heapq
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tools"))
import moe_route_stats as mrs  # noqa: E402

SIZES = (512, 1024, 1069, 2048, 4096)
EXPERT_BYTES = 3 * 2048 * 512 * 4 // 8
PARTS = {"prefix": (0,), "input": (1,), "output": (2,), "conversation": (1, 2)}


def q(x: np.ndarray, ps=(1, 5, 25, 50, 75, 95)) -> dict:  # noqa: ANN001
    return {"mean": float(x.mean()), **{f"p{p}": float(v) for p, v in zip(ps, np.percentile(x, ps), strict=True)}}


def usage(idx: np.ndarray, experts: int = 256) -> dict:
    """idx [tokens, k] of one layer."""
    c = np.sort(np.bincount(idx.ravel(), minlength=experts))[::-1].astype(np.float64)
    p = c[c > 0] / c.sum()
    return {"distinct": int((c > 0).sum()), "entropy_bits": float(-(p * np.log2(p)).sum()),
            **{f"top{n}_share": float(c[:n].sum() / c.sum()) for n in (16, 32, 64)}}


def lru(stream: np.ndarray, n: int) -> np.ndarray:
    """stream [tokens, accesses] of block ids; hits per token."""
    cache: OrderedDict = OrderedDict()
    hits = np.zeros(len(stream), np.int32)
    for t, row in enumerate(stream.tolist()):
        h = 0
        for b in row:
            if b in cache:
                cache.move_to_end(b)
                h += 1
            else:
                cache[b] = None
                if len(cache) > n:
                    cache.popitem(last=False)
        hits[t] = h
    return hits


def belady(stream: np.ndarray, n: int) -> np.ndarray:
    flat = stream.ravel()
    nxt, last = np.empty(flat.size, np.int64), {}
    for i in range(flat.size - 1, -1, -1):
        b = int(flat[i])
        nxt[i] = last.get(b, flat.size + i)                       # never again: beyond the stream, distinct per access
        last[b] = i
    cur: dict[int, int] = {}                                       # resident block -> its next use
    heap: list[tuple[int, int]] = []
    hits = np.zeros(len(stream), np.int32)
    width = stream.shape[1]
    for i, (b, nu) in enumerate(zip(flat.tolist(), nxt.tolist(), strict=True)):
        if b in cur:
            hits[i // width] += 1
        elif len(cur) >= n:
            while True:
                far, victim = heapq.heappop(heap)
                if cur.get(victim) == -far:
                    del cur[victim]
                    break
        cur[b] = nu
        heapq.heappush(heap, (-nu, b))
    return hits


def passes_of(idx: np.ndarray) -> list:
    """idx [layers, tokens, k] -> one pass per token of [1, k] layer calls (moe_route_stats' trace in memory)."""
    return [[idx[li, t:t + 1].astype(np.int32) for li in range(idx.shape[0])] for t in range(idx.shape[1])]


def by_part(hits: np.ndarray, part: np.ndarray, per_token: int) -> dict:
    out = {}
    for name, codes in {**PARTS, "all": (0, 1, 2)}.items():
        m = np.isin(part, codes)
        if m.any():
            miss = per_token - hits[m].astype(np.float64)
            out[name] = {"tokens": int(m.sum()), "hit_rate": float(hits[m].sum() / (m.sum() * per_token)),
                         "misses_per_token": float(miss.mean()), "misses_per_token_p95": float(np.percentile(miss, 95)),
                         "bytes_per_token": float(miss.mean() * EXPERT_BYTES)}
    return out


def main() -> int:
    z = np.load(sys.argv[1])
    idx, w, seq, part, names = z["idx"], z["w"], z["seq"], z["part"], [str(n) for n in z["names"]]
    L, T, K = idx.shape
    E = 256
    assert bool((np.diff(w, axis=-1) <= 0).all()), "weights are not in descending order"
    assert float(np.abs(w.sum(-1) - 1).max()) < 1e-4, "weights are not renormalised"
    assert all(len(set(r)) == K for r in idx[:, :: max(1, T // 500)].reshape(-1, K).tolist()), "an expert twice in a row"
    # the prefix routes the same in every sequence
    npre = int(((seq == 0) & (part == 0)).sum())
    starts = [int(np.flatnonzero(seq == s)[0]) for s in range(len(names))]
    prefix_same = {names[s]: {"idx_identical": bool(np.array_equal(idx[:, a:a + npre], idx[:, :npre])),
                              "weights_max_abs_diff": float(np.abs(w[:, a:a + npre] - w[:, :npre]).max())}
                   for s, a in enumerate(starts) if s}
    for s_, a in enumerate(starts):  # how far one flipped near-tie carries: the same tokens, run in a longer batch
        if s_:
            d = (np.sort(idx[:, a:a + npre], -1) != np.sort(idx[:, :npre], -1)).any(-1)  # [L, prefix] the set differs
            row = prefix_same[names[s_]]
            row.update(layer_rows=int(d.size), layer_rows_with_another_set=int(d.sum()), tokens_affected=int(d.any(0).sum()))
            if d.any():
                li, t = (int(v[0]) for v in np.nonzero(d))
                row["first"] = {"layer": li, "position": t, "logit_gap_8_9_there": float(z["gap_logit"][li, t]),
                                "position_first_affected": int(np.flatnonzero(d.any(0))[0])}
    uniq = (part > 0) | (seq == 0)
    sel = {"distinct_tokens": uniq, "prefix": uniq & (part == 0), "input": part == 1, "output": part == 2, "conversation": part > 0}
    out: dict = {
        "what": "expert-routing statistics of KAT-Coder-V2.5-Dev (40 layers x 256 experts, top-8) on rebuilt E2E-2 "
                "agent conversations, float oracle fp32", "label": "measured unless marked calc",
        "tokens": {"sequences": {n: {"tokens": int((seq == s).sum()), **{p: int(((seq == s) & np.isin(part, c)).sum()) for p, c in PARTS.items()}}
                                 for s, n in enumerate(names)},
                   "run": T, "distinct": int(uniq.sum()), **{k: int(v.sum()) for k, v in sel.items() if k != "distinct_tokens"}},
        "prefix_routing_same_across_sequences": prefix_same}
    out["tokens"]["share_of_distinct"] = {k: float(v.sum() / uniq.sum()) for k, v in sel.items() if k != "distinct_tokens"}

    # 1. usage
    u = {}
    for name, m in sel.items():
        rows = [usage(idx[li][m]) for li in range(L)]
        blocks = np.sort(np.bincount((np.arange(L)[:, None, None] * E + idx[:, m]).ravel(), minlength=L * E))[::-1].astype(np.float64)
        p = blocks[blocks > 0] / blocks.sum()
        u[name] = {"per_layer": rows,
                   "mean_over_layers": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                   "min_max_distinct": [min(r["distinct"] for r in rows), max(r["distinct"] for r in rows)],
                   "pooled_blocks": {"distinct_of_10240": int((blocks > 0).sum()), "entropy_bits": float(-(p * np.log2(p)).sum()),
                                     "entropy_bits_uniform": float(np.log2(L * E)),
                                     **{f"hottest_{n}_blocks_share": float(blocks[:n].sum() / blocks.sum()) for n in (16 * L, 32 * L, 64 * L, *SIZES)}}}
    out["1_usage"] = u

    # 2. temporal locality
    same_seq = seq[1:] == seq[:-1]
    ov = np.stack([(idx[li, 1:, :, None] == idx[li, :-1, None, :]).any(-1).sum(-1) for li in range(L)])  # [L, T-1] of 0..8
    out["2_overlap_consecutive_tokens"] = {
        name: {"pairs": int((same_seq & m[1:]).sum()), "mean_shared_of_8": float(ov[:, same_seq & m[1:]].mean()),
               "per_layer_mean_shared_of_8": [float(v) for v in ov[:, same_seq & m[1:]].mean(1)]}
        for name, m in sel.items()}
    block = (np.arange(L, dtype=np.int64)[:, None, None] * E + idx).transpose(1, 0, 2).reshape(T, L * K)  # [T, 320]
    cache: dict = {"expert_bytes_calc": EXPERT_BYTES, "blocks_total": L * E, "accesses_per_token": L * K}
    for n in SIZES:
        row: dict = {"share_of_blocks": n / (L * E), "cache_bytes_calc": n * EXPERT_BYTES}
        for pol, fn in (("lru", lru), ("belady", belady)):
            cold = np.concatenate([fn(block[seq == s], n) for s in range(len(names))])
            row[pol] = {"cold_per_sequence": by_part(cold, part, L * K),
                        "cold_by_sequence": {names[s]: by_part(cold[seq == s], part[seq == s], L * K) for s in range(len(names))},
                        "session": by_part(fn(block, n), part, L * K)}
        cache[str(n)] = row
        print("cache", n, {p: round(row[p]["cold_per_sequence"]["conversation"]["hit_rate"], 4) for p in ("lru", "belady")}, flush=True)
    out["2_cache"] = cache

    # static placements: moe_route_stats on the distinct tokens (first half -> second half), and held out by task
    stat: dict = {}
    for name in ("distinct_tokens", "prefix", "conversation"):
        s = mrs.stats(passes_of(idx[:, sel[name]]), list(SIZES), E)
        stat[name] = {"tokens": s["passes"], "blocks_used": s["blocks_used"], "top_share_pct_of_blocks": s["top_share"],
                      "first_half_to_second_half": {n: v["held_out"] for n, v in s["placement"].items()},
                      "in_sample": {n: v["in_sample"] for n, v in s["placement"].items()}}
    counts = {"prefix": mrs.block_counts(passes_of(idx[:, sel["prefix"]])),
              **{n: mrs.block_counts(passes_of(idx[:, (seq == s) & (part > 0)])) for s, n in enumerate(names)}}
    conv_all = sum((counts[n] for n in names), start=type(counts["prefix"])())
    stat["fit_prefix_score_conversation"] = {str(n): mrs.served(set(mrs.top(counts["prefix"], n, L, E)), conv_all) for n in SIZES}
    stat["leave_one_task_out"] = {}
    for held in names:
        fit = sum((counts[n] for n in names if n != held), start=type(counts["prefix"])())
        stat["leave_one_task_out"][held] = {
            "fit_other_conversations": {str(n): mrs.served(set(mrs.top(fit, n, L, E)), counts[held]) for n in SIZES},
            "fit_prefix_and_other_conversations": {str(n): mrs.served(set(mrs.top(fit + counts["prefix"], n, L, E)), counts[held]) for n in SIZES}}
    stat["bytes_per_token_calc"] = "(1 - share served) x 320 x expert_bytes if every pick outside the set costs a copy"
    out["2_static"] = stat
    # the engine's own adaptive cache (G359) on the session, default first content (the last layers)
    calls = mrs.rows_as_tokens(passes_of(idx))
    out["2_engine_adaptive_session"] = {}
    for n in SIZES:
        r = mrs.adaptive(calls, L, E, mrs.last_layers(L, E, n), n, 1, 128)
        out["2_engine_adaptive_session"][str(n)] = {k: r[k] for k in ("hit_share", "uploads", "picks", "tokens", "hit_share_by_quarter")}
        out["2_engine_adaptive_session"][str(n)]["uploads_per_token"] = r["uploads"] / r["tokens"]
        out["2_engine_adaptive_session"][str(n)]["upload_bytes_per_token_calc"] = r["uploads"] / r["tokens"] * EXPERT_BYTES
        print("adaptive", n, round(r["hit_share"], 4), flush=True)

    # 3. weight mass of the 6 / 7 heaviest of the 8
    mass: dict = {}
    for name, m in sel.items():
        row = {}
        for k in (6, 7):
            s = w[:, m, :k].sum(-1, dtype=np.float64)              # [L, tokens]
            per_tok_min = s.min(0)
            row[f"top{k}"] = {"pooled": q(s.ravel()), **{f"share_ge_{t}": float((s >= t).mean()) for t in (0.9, 0.95)},
                              **{f"tokens_with_every_layer_ge_{t}": float((per_tok_min >= t).mean()) for t in (0.9, 0.95)},
                              "per_layer_mean": [float(v) for v in s.mean(1)],
                              "per_layer_share_ge_0.9": [float(v) for v in (s >= 0.9).mean(1)],
                              "per_layer_share_ge_0.95": [float(v) for v in (s >= 0.95).mean(1)]}
        row["top1"] = q(w[:, m, 0].ravel().astype(np.float64))
        row["raw_probability_mass_of_top8"] = q(z["raw_mass"][:, m].ravel().astype(np.float64))
        mass[name] = row
    out["3_weight_mass"] = mass

    # 4. margin of the selection
    marg: dict = {}
    for name, m in sel.items():
        gp, gl, p8 = z["gap_p"][:, m].astype(np.float64), z["gap_logit"][:, m].astype(np.float64), z["p8"][:, m].astype(np.float64)
        rel = gp / p8
        marg[name] = {
            "probability_gap": {"pooled": q(gp.ravel()), **{f"share_below_{t:g}": float((gp < t).mean()) for t in (1e-4, 1e-3, 1e-2)},
                                **{f"per_layer_share_below_{t:g}": [float(v) for v in (gp < t).mean(1)] for t in (1e-4, 1e-3, 1e-2)},
                                **{f"tokens_with_any_layer_below_{t:g}": float((gp < t).any(0).mean()) for t in (1e-4, 1e-3, 1e-2)}},
            "relative_gap_over_p8": {"pooled": q(rel.ravel()), **{f"share_below_{t:g}": float((rel < t).mean()) for t in (1e-3, 1e-2, 1e-1)}},
            "logit_gap": {"pooled": q(gl.ravel()), **{f"share_below_{t:g}": float((gl < t).mean()) for t in (1e-3, 1e-2, 1e-1)},
                          **{f"tokens_with_any_layer_below_{t:g}": float((gl < t).any(0).mean()) for t in (1e-3, 1e-2, 1e-1)}},
            "p8": q(p8.ravel())}
    out["4_margin"] = marg
    out["limits"] = ("three tasks of one E2E-2 run (the same client, tools and system prompt; Python edit tasks); tool "
                     "results past 300 characters are cut in the stored transcripts; the prefix is rebuilt from a capture "
                     "of the same client, not stored; fp32 float weights, not the 4-bit weights the engine will route with")
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "wb") as f:
            for t in range(T):
                for li in range(L):
                    np.array([1, K], np.int32).tofile(f)
                    idx[li, t].astype(np.int32).tofile(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
