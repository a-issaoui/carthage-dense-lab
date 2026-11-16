#!/usr/bin/env python3
"""N35 KAT routing study, step 3: the statistics of routes.npz (q35_route.py) -> summary.json. numpy only.

    Q35_MODEL_DIR=<checkpoint dir> python3 -P q35_route_stats.py ROUTES.npz OUT.json [ROUTE_DUMP.bin]

The engine's constants (G495), one source each, none typed here (engine_constants):
  bytes per expert   tools/carthage_cost/moe.py expert_raw_bytes (imported: the cost model's statement of
                     engine_load.cu's CPU layout of one expert, three W4 matrices + fp16 scales + offsets) at the
                     checkpoint's hidden_size x moe_intermediate_size (Q35_MODEL_DIR/config.json, json read only)
                     and the converter's default group (tools/convert.py --group, read from its source by a small
                     parser: importing the converter pulls its whole stack); offsets kept (not symmetric) until a
                     converted file says otherwise
  margin, half-life  native/engine.h ne1_margin_ / ne1_half_life_ (the adaptive cache's defaults; C++, so read by a
                     small parser, not imported)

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
Bytes: a miss copies one expert in the engine's stored layout [calc, engine_constants].
Decode-only rows (6_decode_only): a served decode routes one row at a time only for the tokens the model writes
(part 2); the prefix, user and tool-result tokens (prefill) go through batched passes, which the engine's adaptive
cache neither counts nor promotes on. The decode-only replays therefore run the caches on the output rows alone, in
order (session: the tasks one after the other through one cache; cold: each task from an empty cache, the adaptive
policy from the engine's default content).
"""
import heapq
import json
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "tools"))
import moe_route_stats as mrs  # noqa: E402

sys.path.insert(0, str(REPO))
from tools.carthage_cost import moe  # noqa: E402

SIZES = (512, 1024, 1069, 2048, 4096)
DECODE_SIZES = (512, 1069, 2048)
EXPERT_BYTES = 0  # set by main() from engine_constants(): no literal here (G495)
PARTS = {"prefix": (0,), "input": (1,), "output": (2,), "conversation": (1, 2), "prefill": (0, 1)}


def engine_constants(model_dir: str | os.PathLike) -> dict:
    """Bytes per expert and the adaptive cache's margin and half-life, each from its one source (module docstring)."""
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    hidden, inter = int(cfg["hidden_size"]), int(cfg["moe_intermediate_size"])
    (group,) = re.findall(r'add_argument\("--group", type=int, default=(\d+)\)', (REPO / "tools" / "convert.py").read_text())
    header = (REPO / "native" / "engine.h").read_text()
    (margin,) = re.findall(r"\bint ne1_margin_ = (\d+);", header)
    (half,) = re.findall(r"\bint ne1_half_life_ = (\d+);", header)
    return {"expert_bytes": moe.expert_raw_bytes(hidden, inter, int(group), False), "hidden": hidden, "inter": inter,
            "group": int(group), "margin": int(margin), "half_life": int(half),
            "sources": {"expert_bytes": "tools/carthage_cost/moe.py expert_raw_bytes(hidden, inter, group, symmetric=False), imported",
                        "hidden, inter": "the checkpoint's config.json (hidden_size, moe_intermediate_size)",
                        "group": "tools/convert.py --group default, parsed from its source",
                        "margin, half_life": "native/engine.h ne1_margin_, ne1_half_life_, parsed from its source"}}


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


def decode_only(idx: np.ndarray, block: np.ndarray, seq: np.ndarray, part: np.ndarray, names: list, const: dict) -> dict:
    """The caches replayed on the output rows alone (module docstring). Per size: LRU and Belady (demand loading: a
    miss is a copy) and the engine's adaptive policy at its own margin and half-life (a miss is computed on the CPU;
    its copies are its uploads), each as a session and cold per task, with the per-task rows of both."""
    L, _, K = idx.shape
    m = part == 2
    bd, sd, per = block[m], seq[m], L * K
    experts = 256

    def row(hits: np.ndarray, sel: np.ndarray, copies: np.ndarray | None = None) -> dict:
        n = int(sel.sum())
        c = (per - hits[sel]).astype(np.float64) if copies is None else copies[sel].astype(np.float64)
        return {"tokens": n, "hit_rate": float(hits[sel].sum() / (n * per)), "copies_per_token": float(c.mean()),
                "copy_mib_per_token_calc": float(c.mean() * EXPERT_BYTES / 2**20)}

    def spread(rows: dict) -> dict:
        h = np.array([r["hit_rate"] for r in rows.values()])
        return {"min": float(h.min()), "max": float(h.max()), "mean_of_tasks": float(h.mean()), "sd_of_tasks": float(h.std(ddof=1)) if h.size > 1 else 0.0}

    def adapt(i3: np.ndarray, n: int) -> tuple:
        calls = [i3[li, t:t + 1].astype(np.int32) for t in range(i3.shape[1]) for li in range(L)]
        a = mrs.adaptive(calls, L, experts, mrs.last_layers(L, experts, n), n, const["margin"], const["half_life"], per_token=True)
        return a["per_token"]["hits"], a["per_token"]["uploads"], a["per_token"]["n1"]

    out: dict = {"what": "caches replayed on the model-output rows only (one-row decode calls)", "label": "measured; bytes calc",
                 "tokens": int(m.sum()), "margin": const["margin"], "half_life": const["half_life"], "sizes": {}}
    everything = np.ones(len(bd), bool)
    for n in DECODE_SIZES:
        r: dict = {}
        for pol, fn in (("lru", lru), ("belady", belady)):
            ses = fn(bd, n)
            cold = np.concatenate([fn(bd[sd == s], n) for s in range(len(names))])
            r[pol] = {"session": row(ses, everything), "cold_per_task": row(cold, everything),
                      "session_by_task": {names[s]: row(ses, sd == s) for s in range(len(names))},
                      "cold_by_task": {names[s]: row(cold, sd == s) for s in range(len(names))}}
        h, u, n1 = adapt(idx[:, m], n)
        parts = [adapt(idx[:, m & (seq == s)], n) for s in range(len(names))]
        hc, uc = (np.concatenate([p[i] for p in parts]) for i in (0, 1))
        r["adaptive"] = {"session": {**row(h, everything, u), "ne1_layers": float(n1.mean())}, "cold_per_task": row(hc, everything, uc),
                         "session_by_task": {names[s]: row(h, sd == s, u) for s in range(len(names))},
                         "cold_by_task": {names[s]: row(hc, sd == s, uc) for s in range(len(names))}}
        for pol in r:
            r[pol]["spread_cold_by_task"] = spread(r[pol]["cold_by_task"])
            r[pol]["spread_session_by_task"] = spread(r[pol]["session_by_task"])
        out["sizes"][str(n)] = r
        print("decode-only", n, {p: round(r[p]["session"]["hit_rate"], 4) for p in r}, flush=True)
    return out


def per_task(idx: np.ndarray, w: np.ndarray, z, seq: np.ndarray, part: np.ndarray, names: list) -> dict:  # noqa: ANN001
    """The headline row statistics per task, on its conversation rows and on its output rows."""
    L = idx.shape[0]
    out = {}
    for s, name in enumerate(names):
        row = {}
        for label, m in (("conversation", (seq == s) & (part > 0)), ("output", (seq == s) & (part == 2))):
            pair = m[1:] & (seq[1:] == seq[:-1])
            ov = np.stack([(idx[li, 1:][pair][:, :, None] == idx[li, :-1][pair][:, None, :]).any(-1).sum(-1) for li in range(L)])
            gp, gl = z["gap_p"][:, m].astype(np.float64), z["gap_logit"][:, m].astype(np.float64)
            row[label] = {"tokens": int(m.sum()), "overlap_mean_shared_of_8": float(ov.mean()),
                          "top6_mass_mean": float(w[:, m, :6].sum(-1, dtype=np.float64).mean()),
                          "top7_mass_mean": float(w[:, m, :7].sum(-1, dtype=np.float64).mean()),
                          "probability_gap_share_below_0.001": float((gp < 1e-3).mean()),
                          "logit_gap_share_below_0.01": float((gl < 1e-2).mean()),
                          "logit_gap_share_below_0.1": float((gl < 1e-1).mean()),
                          "distinct_blocks_of_10240": int(np.unique(np.arange(L)[:, None, None] * 256 + idx[:, m]).size)}
        out[name] = row
    return out


def main() -> int:
    global EXPERT_BYTES
    const = engine_constants(os.environ["Q35_MODEL_DIR"])
    EXPERT_BYTES = const["expert_bytes"]
    z = np.load(sys.argv[1])
    idx, w, seq, part, names = z["idx"], z["w"], z["seq"], z["part"], [str(n) for n in z["names"]]
    L, T, K = idx.shape
    E = 256
    assert bool((np.diff(w, axis=-1) <= 0).all()), "weights are not in descending order"
    half = w.dtype == np.float16                            # q35_route_merge.py's compact store rounds the weights
    assert float(np.abs(w.sum(-1, dtype=np.float64) - 1).max()) < (2e-3 if half else 1e-4), "weights are not renormalised"
    w = w.astype(np.float32)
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
        "engine_constants": const,
        "runs": {n: str(r) for n, r in zip(names, z["runs"], strict=True)} if "runs" in z else None,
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
        r = mrs.adaptive(calls, L, E, mrs.last_layers(L, E, n), n, const["margin"], const["half_life"])
        out["2_engine_adaptive_session"][str(n)] = {"margin": r["margin"], "half_life": r["half_life"]}
        out["2_engine_adaptive_session"][str(n)].update({k: r[k] for k in ("hit_share", "uploads", "picks", "tokens", "hit_share_by_quarter")})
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
    out["5_per_task"] = per_task(idx, w, z, seq, part, names)
    out["6_decode_only"] = decode_only(idx, block, seq, part, names, const)
    runs = sorted({str(r) for r in z["runs"]}) if "runs" in z else ["one E2E-2 run"]
    out["limits"] = (f"{len(names)} tasks of {len(runs)} E2E-2 run(s) ({', '.join(runs)}; the same client, tools and system "
                     "prompt; Python edit tasks; one variant, thinking off); tool results past 300 characters are cut in the "
                     "stored transcripts, so the tool-result rows are shorter than the served ones and the output rows are "
                     "teacher-forced on that shortened context; the prefix is rebuilt from a capture of the same client, not "
                     "stored; fp32 float weights, not the 4-bit weights the engine will route with; the replays treat a "
                     "session as the tasks back to back with no other traffic")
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
