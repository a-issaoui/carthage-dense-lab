#!/usr/bin/env python3
"""N35 KAT routing study, step 4 (G493): is next-use eviction reachable in decode without knowing the future?
Eviction policies replayed on the decode-only rows (the tokens the model wrote) of routes10.npz. numpy only.

    Q35_MODEL_DIR=<checkpoint dir> python3 -P q35_route_policies.py ROUTES.npz OUT.json [LIMIT_ROWS_PER_FOLD]

Replay. A cache of n (layer, expert) blocks, demand loading: a routed block that is not resident is copied in (a
miss = one expert's bytes) and the lowest-scored resident block leaves. One step = one layer of one token (its 8
routed experts, which are resident together: the step's own blocks are never its victims). The stream is the
output rows of the scored tasks back to back through one cache that starts empty (prefill rows are batched passes
and do not touch it; the history-based policies may still learn from their routing where said).
Split by task: the first half of the tasks (routes order) is the fitting set, the second half the scored set
(fold A); fold B swaps them (1,069 blocks only). Nothing is fitted on the rows it is scored on.

Policies (score: the lowest leaves)
  lru            last use
  belady         the true next use, whole future (the bound)
  belady_hH      the true next use when it falls within the next H tokens; the blocks with no use inside the horizon
                 leave first, least recently used first (a perfect lookahead of H tokens)
  freq_tau       (i) recency-weighted frequency: every use adds 1, every token multiplies by exp(-1 / tau); tau from
                 the grid on the fitting set at 1,069 blocks (inf = plain frequency)
  tokmem         (ii) the last routing seen for the same token id (any earlier row of the scored stream, prefill
                 included): its blocks are refreshed as if used at this token, then lru. Past only: the token being
                 decoded is known when its layers run. tokmem_draftH also refreshes the blocks the memory holds
                 for the next H true tokens of the same generated run (NOT past only: a perfect draft's tokens)
  below          (iii) from the set routed at layer l of this token, the 8 experts of layer l + 1 a table fitted on
                 the fitting set ranks highest (P(expert at l + 1 | expert at l, same token)) are refreshed, then lru
  trans          (iv) freq_tau + alpha x P(expert at the next token | the experts routed at this token, same layer),
                 a 256 x 256 table per layer fitted on the fitting set; alpha from the grid on the fitting set
  adaptive       the engine's policy (tools/moe_route_stats.py adaptive, margin and half-life from native/engine.h):
                 not demand loading: a miss is computed on the CPU and the copies are its uploads
  adaptive_fit   the same policy with margin and half-life from a grid on the fitting set
  verify_layer_K (f, as an engine can run it) the output rows in batches of K inside a generated run, one batched
                 pass: layer by layer, each layer's K x 8 picks known together, a missing block copied once for the
                 whole batch; lru across steps (verify_layer_sweep_K: the sweep order instead, see simulate_batches).
                 Next use "inside the batch" is exact here only within a layer: layer l + 1's routing does not exist
                 until layer l has run. Its hit rate is 1 - copies / picks
  verify_oracle_K (f, as asked: the bound) rows one at a time, the whole batch's routing at every layer known when
                 the batch starts (exact next use to the batch's end, lru beyond): needs the routing before the
                 layers that produce it have run, so it bounds what a batch can give, it is not a design
Reported per policy: hit rate, copies and MiB copied per token [calc from the engine's bytes per expert], the share
of belady's gain over lru it recovers, per task rows. Predictor quality (how many of a row's 8 experts each
predictor names) is reported beside the replays.
"""
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("q35_route_stats", HERE / "q35_route_stats.py")
qrs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qrs)
mrs = qrs.mrs

E = 256
SIZES = (512, 1069, 2048)
MAIN = 1069
HORIZONS = (4, 16, 64)
TAUS = (2.0, 4.0, 8.0, 32.0, 128.0, 512.0, float("inf"))
ALPHAS = (0.5, 1.0, 2.0, 8.0, 32.0)
BATCHES = (4, 8, 16)
MARGINS, HALF_LIVES = (1, 2, 3, 5), (32, 128, 512)
NEVER = 1e15
INF = float("inf")


# ---- policies ---------------------------------------------------------------------------------------------------
class Lru:
    def __init__(self, st: dict) -> None:
        self.last = np.zeros(st["nb"])

    def token(self, d: int, s: int) -> None:
        pass

    def access(self, s: int, ids: np.ndarray, d: int, li: int) -> None:
        self.last[ids] = s

    def key(self, s: int) -> np.ndarray:
        return self.last


class Belady(Lru):
    """horizon None: the whole future. horizon H: H tokens. ends: per row, the step at which its batch ends."""

    def __init__(self, st: dict, horizon: int | None = None, ends: np.ndarray | None = None) -> None:
        super().__init__(st)
        self.nu, self.nxt, self.h, self.ends, self.L, self.d = np.full(st["nb"], NEVER), st["nxt"], horizon, ends, st["L"], 0

    def token(self, d: int, s: int) -> None:
        self.d = d

    def access(self, s: int, ids: np.ndarray, d: int, li: int) -> None:
        self.last[ids] = s
        self.nu[ids] = self.nxt[d, li]

    def key(self, s: int) -> np.ndarray:
        if self.h is None and self.ends is None:
            return -self.nu
        end = self.ends[self.d] if self.ends is not None else s + self.h * self.L
        return np.where(self.nu < end, 1e12 - self.nu, self.last)


class Freq(Lru):
    """(i), and (iv) when alpha > 0: + alpha x the transition table's probability for the next token."""

    def __init__(self, st: dict, tau: float, alpha: float = 0.0, table: np.ndarray | None = None) -> None:
        super().__init__(st)
        self.c, self.lam, self.alpha, self.table = np.zeros(st["nb"]), (1.0 if tau == INF else float(np.exp(-1.0 / tau))), alpha, table
        self.pn = np.zeros(st["nb"])

    def token(self, d: int, s: int) -> None:
        if self.lam != 1.0:
            self.c *= self.lam

    def access(self, s: int, ids: np.ndarray, d: int, li: int) -> None:
        self.last[ids] = s
        self.c[ids] += 1.0
        if self.alpha:
            self.pn[li * E:(li + 1) * E] = self.table[li][ids - li * E].sum(0)

    def key(self, s: int) -> np.ndarray:
        k = self.c + self.last * 1e-9                       # ties: least recently used first
        return k + self.alpha * self.pn if self.alpha else k


class TokMem(Lru):
    """(ii). st["pred"][d]: the blocks routed at the last earlier row with this row's token id (None: never seen)."""

    def __init__(self, st: dict, draft: int = 0) -> None:
        super().__init__(st)
        self.st, self.draft, self.L = st, draft, st["L"]

    def token(self, d: int, s: int) -> None:
        for j in range(self.draft, 0, -1):                  # a perfect draft's next tokens, the nearest refreshed last
            p = self.st["pred_draft"](d, j)
            if p is not None:
                self.last[p] = s + self.L - j
        p = self.st["pred"][d]
        if p is not None:
            self.last[p] = s + self.L


class Below(Lru):
    """(iii)."""

    def __init__(self, st: dict, table: np.ndarray) -> None:
        super().__init__(st)
        self.table, self.L = table, st["L"]

    def access(self, s: int, ids: np.ndarray, d: int, li: int) -> None:
        self.last[ids] = s
        if li + 1 < self.L:
            sc = self.table[li + 1][ids - li * E].sum(0)
            self.last[(li + 1) * E + np.argpartition(sc, E - 8)[E - 8:]] = s + 1


def simulate(blk: np.ndarray, n: int, pol) -> tuple:  # noqa: ANN001
    """blk [rows, layers, k] of block ids. Hits and copies per row."""
    D, L, K = blk.shape
    pen = np.full(L * E, INF)                               # 0 for a resident block
    hits, copies, count, s = np.zeros(D, np.int32), np.zeros(D, np.int32), 0, 0
    for d in range(D):
        pol.token(d, s)
        row = blk[d]
        for li in range(L):
            ids = row[li]
            miss = ids[pen[ids] != 0]
            pol.access(s, ids, d, li)
            m = miss.size
            if m:
                over = count + m - n
                if over > 0:
                    k = pol.key(s) + pen
                    k[ids] = INF
                    pen[k.argmin() if over == 1 else np.argpartition(k, over - 1)[:over]] = INF
                    count -= over
                pen[miss] = 0.0
                count += m
                copies[d] += m
            hits[d] += K - m
            s += 1
    return hits, copies


def simulate_batches(blk: np.ndarray, n: int, groups: list, sweep: bool = False) -> tuple:
    """verify_layer_K: per batch (d0, d1) and layer, the batch's picks together. Eviction lru, or with sweep=True
    the order a layer-by-layer pass makes known without any routing: a block's score is minus (steps until its layer
    is visited again + one pass per visit of its layer it went unused), so the layers just passed leave first.
    Per batch: picks whose block was resident, picks whose block was not, copies (distinct missing blocks) and
    distinct blocks (summed over the layers)."""
    _, L, _ = blk.shape
    pen, last = np.full(L * E, INF), np.zeros(L * E)
    layer_of = np.arange(L * E) // E
    hit, missed, copies, distinct, count, s = [], [], [], [], 0, 0
    for b, (d0, d1) in enumerate(groups):
        h = mp = c = u = 0
        for li in range(L):
            picks = blk[d0:d1, li].ravel()
            res = pen[picks] == 0
            uniq = np.unique(picks)
            miss = uniq[pen[uniq] != 0]
            last[uniq] = b if sweep else s
            m = miss.size
            if m:
                over = count + m - n
                if over > 0:
                    if sweep:
                        dist = (layer_of - li) % L
                        dist[dist == 0] = L
                        k = -dist - L * (b - last - (layer_of > li)) + pen
                    else:
                        k = last + pen
                    k[uniq] = INF
                    pen[k.argmin() if over == 1 else np.argpartition(k, over - 1)[:over]] = INF
                    count -= over
                pen[miss] = 0.0
                count += m
            h, mp, c, u, s = h + int(res.sum()), mp + int((~res).sum()), c + m, u + uniq.size, s + 1
        hit.append(h)
        missed.append(mp)
        copies.append(c)
        distinct.append(u)
    return np.array(hit), np.array(missed), np.array(copies), np.array(distinct)


# ---- data -------------------------------------------------------------------------------------------------------
def stream_of(z: dict, tasks: list[int], limit: int = 0) -> dict:
    """The scored stream of a set of tasks: its output rows, their blocks, next uses, generated runs, token memory."""
    idx, seq, part, token = z["idx"], z["seq"], z["part"], z["token"]
    L, _, K = idx.shape
    rows_all = np.flatnonzero(np.isin(seq, tasks))                         # every row of the tasks, in order
    rows = rows_all[part[rows_all] == 2]
    if limit:
        rows = rows[:limit]
    blk = (np.arange(L, dtype=np.int64)[:, None, None] * E + idx[:, rows]).transpose(1, 0, 2).copy()  # [D, L, K]
    D = len(rows)
    nxt, seen = np.empty((D, L, K)), np.full(L * E, NEVER)
    for d in range(D - 1, -1, -1):
        for li in range(L):
            ids = blk[d, li]
            nxt[d, li] = seen[ids]
            seen[ids] = d * L + li
    new_run = np.concatenate([[True], (np.diff(rows) != 1) | (seq[rows][1:] != seq[rows][:-1])])
    run_id = np.cumsum(new_run) - 1
    # (ii): the last earlier row (any part, the tasks' rows in order) with the same token id
    prev_same, last_row = np.full(len(z["seq"]), -1, np.int64), {}
    for t in rows_all.tolist():
        prev_same[t] = last_row.get(int(token[t]), -1)
        last_row[int(token[t])] = t

    def blocks_at(t: int) -> np.ndarray:
        return (np.arange(L, dtype=np.int64)[:, None] * E + idx[:, t]).ravel()

    pred = [blocks_at(int(prev_same[t])) if prev_same[t] >= 0 else None for t in rows.tolist()]

    def pred_draft(d: int, j: int) -> np.ndarray | None:
        if d + j >= D or run_id[d + j] != run_id[d]:
            return None
        t = int(prev_same[rows[d + j]])
        while t >= rows[d]:                                                # only what was routed before this token
            t = int(prev_same[t])
        return blocks_at(t) if t >= 0 else None

    return {"rows": rows, "blk": blk, "nxt": nxt, "L": L, "K": K, "nb": L * E, "seq": seq[rows], "run_id": run_id,
            "pred": pred, "pred_draft": pred_draft, "prev_same": prev_same}


def groups_of(st: dict, k: int) -> list:
    out, d, D = [], 0, len(st["rows"])
    while d < D:
        e = d + 1
        while e < D and e - d < k and st["run_id"][e] == st["run_id"][d]:
            e += 1
        out.append((d, e))
        d = e
    return out


def tables(z: dict, tasks: list[int]) -> tuple:
    """(iv) next[l][e, e'] = P(e' at the next token | e at this token), (iii) below[l][e, e'] = P(e' at layer l |
    e at layer l - 1, same token); fitted on every row of the tasks (the shared prefix once)."""
    idx, seq, part = z["idx"], z["seq"], z["part"]
    L = idx.shape[0]
    use = np.isin(seq, tasks) & ((part > 0) | (seq == tasks[0]))
    pair = use[1:] & use[:-1] & (seq[1:] == seq[:-1])
    nxt, below = np.zeros((L, E, E)), np.zeros((L, E, E))
    for li in range(L):
        a, b = idx[li, :-1][pair].astype(np.int64), idx[li, 1:][pair].astype(np.int64)
        np.add.at(nxt[li], (a[:, :, None], b[:, None, :]), 1.0)
        nxt[li] /= np.maximum(np.bincount(a.ravel(), minlength=E), 1)[:, None]
        if li:
            a, b = idx[li - 1][use].astype(np.int64), idx[li][use].astype(np.int64)
            np.add.at(below[li], (a[:, :, None], b[:, None, :]), 1.0)
            below[li] /= np.maximum(np.bincount(a.ravel(), minlength=E), 1)[:, None]
    return nxt, below, int(use.sum())


def predictor_quality(z: dict, st: dict, nxt_t: np.ndarray, below_t: np.ndarray) -> dict:
    """Of a scored row's 8 experts at a layer, how many each predictor names (8 guesses each; chance = 0.25)."""
    idx, seq = z["idx"], z["seq"]
    L, rows = st["L"], st["rows"]
    has_prev = (rows > 0) & (seq[rows] == seq[np.maximum(rows - 1, 0)])
    ps = st["prev_same"][rows]
    out = {"prev_token": [], "same_token_id": [], "layer_below_table": [], "transition_table": []}

    def overlap(a: np.ndarray, b: np.ndarray) -> float:
        return float((a[:, :, None] == b[:, None, :]).any(-1).sum(-1).mean())

    def top8(score: np.ndarray) -> np.ndarray:
        return np.argpartition(score, E - 8, axis=1)[:, E - 8:]

    for li in range(L):
        cur = idx[li, rows].astype(np.int64)
        prev = idx[li, rows[has_prev] - 1].astype(np.int64)
        out["prev_token"].append(overlap(cur[has_prev], prev))
        out["same_token_id"].append(overlap(cur[ps >= 0], idx[li, ps[ps >= 0]].astype(np.int64)))
        out["transition_table"].append(overlap(cur[has_prev], top8(nxt_t[li][prev].sum(1))))
        if li:
            out["layer_below_table"].append(overlap(cur, top8(below_t[li][idx[li - 1, rows].astype(np.int64)].sum(1))))
    return {"what": "mean number of a row's 8 routed experts named by 8 guesses, over the scored output rows; chance 0.25",
            "label": "measured", "rows": int(len(rows)), "same_token_id_rows_with_an_earlier_occurrence": float((ps >= 0).mean()),
            **{k: {"mean_of_8": float(np.mean(v)), "min_layer": float(np.min(v)), "max_layer": float(np.max(v))} for k, v in out.items()}}


# ---- one fold ---------------------------------------------------------------------------------------------------
def fold(z: dict, names: list, fit: list[int], score: list[int], sizes: tuple, const: dict, full: bool, limit: int) -> dict:
    t0 = time.time()
    bytes_e = const["expert_bytes"]
    st, sf = stream_of(z, score, limit), stream_of(z, fit, limit)
    nxt_t, below_t, fit_rows = tables(z, fit)
    D, per = len(st["rows"]), st["L"] * st["K"]
    out: dict = {"fitting_tasks": [names[s] for s in fit], "scored_tasks": [names[s] for s in score],
                 "fitting_output_rows": int(len(sf["rows"])), "scored_output_rows": D, "table_rows": fit_rows,
                 "predictors": predictor_quality(z, st, nxt_t, below_t), "sizes": {}}

    def rate(s: dict, n: int, pol) -> float:  # noqa: ANN001
        return float(simulate(s["blk"], n, pol)[0].sum() / (len(s["rows"]) * per))

    def row(hits: np.ndarray, copies: np.ndarray, past_only: bool | str, **extra) -> dict:  # noqa: ANN003
        return {"hit_rate": float(hits.sum() / (D * per)), "copies_per_token": float(copies.mean()),
                "copy_mib_per_token_calc": float(copies.mean() * bytes_e / 2**20), "past_only": past_only,
                "hit_by_task": {names[s]: float(hits[st["seq"] == s].sum() / ((st["seq"] == s).sum() * per)) for s in score}, **extra}

    # tau and alpha: chosen once, at the main size, on the fitting set (the transition table is in sample there: a
    # selection of alpha only), and used at every size
    grid = {tau: rate(sf, MAIN, Freq(sf, tau)) for tau in TAUS}
    tau = max(grid, key=grid.get)
    grid_a = {a: rate(sf, MAIN, Freq(sf, tau, a, nxt_t)) for a in ALPHAS}
    alpha = max(grid_a, key=grid_a.get)
    out["fit"] = {"size": MAIN, "lru": rate(sf, MAIN, Lru(sf)), "freq_tau_grid": {str(k): v for k, v in grid.items()}, "tau": tau,
                  "trans_alpha_grid": {str(k): v for k, v in grid_a.items()}, "alpha": alpha}
    print(f"fit ({time.time() - t0:.0f} s)", out["fit"], flush=True)
    for n in sizes:
        r: dict = {}
        r["lru"] = row(*simulate(st["blk"], n, Lru(st)), True)
        r["belady"] = row(*simulate(st["blk"], n, Belady(st)), False)
        for h in HORIZONS:
            r[f"belady_h{h}"] = row(*simulate(st["blk"], n, Belady(st, h)), False)
        r["freq"] = row(*simulate(st["blk"], n, Freq(st, tau)), True, tau=tau)
        r["trans"] = row(*simulate(st["blk"], n, Freq(st, tau, alpha, nxt_t)), True, tau=tau, alpha=alpha)
        r["tokmem"] = row(*simulate(st["blk"], n, TokMem(st)), True)
        r["below"] = row(*simulate(st["blk"], n, Below(st, below_t)), True)
        if full and n == MAIN:
            for h in (4, 16):
                r[f"tokmem_draft{h}"] = row(*simulate(st["blk"], n, TokMem(st, h)), "no: the next tokens' ids (a perfect draft)")
        if full:
            for k in BATCHES:
                g = groups_of(st, k)
                ends = np.empty(D)
                for d0, d1 in g:
                    ends[d0:d1] = d1 * st["L"]
                r[f"verify_oracle_{k}"] = row(*simulate(st["blk"], n, Belady(st, ends=ends)), "no: the batch's routing before its layers run")
                sizes_g = np.array([d1 - d0 for d0, d1 in g])
                fullb = sizes_g == k
                for tag, sweep in (("", False), ("_sweep", True)):
                    h, mp, c, u = simulate_batches(st["blk"], n, g, sweep)
                    r[f"verify_layer{tag}_{k}"] = {
                        "hit_rate": float(1 - c.sum() / (D * per)), "hit_rate_is": "1 - copies / picks (a block copied once serves the whole batch)",
                        "picks_on_a_block_resident_before_the_batch_step": float(h.sum() / (D * per)),
                        "copies_per_token": float(c.sum() / D), "copy_mib_per_token_calc": float(c.sum() / D * bytes_e / 2**20),
                        "past_only": "batched pass", "eviction": "sweep order" if sweep else "lru",
                        "batches": len(g), "mean_batch_rows": float(sizes_g.mean()), "share_of_rows_in_full_batches": float(sizes_g[fullb].sum() / D),
                        "full_batches": {"count": int(fullb.sum()), "picks": k * per, "picks_not_resident": float(mp[fullb].mean()) if fullb.any() else None,
                                         "copies": float(c[fullb].mean()) if fullb.any() else None,
                                         "distinct_blocks": float(u[fullb].mean()) if fullb.any() else None}}
        # the engine's adaptive policy (not demand loading)
        calls = [b[None, :].astype(np.int32) - li * E for row_ in st["blk"] for li, b in enumerate(row_)]

        def adapt(c: list, m: int, hl: int, rows_seq: np.ndarray | None = None, n: int = n) -> dict:
            a = mrs.adaptive(c, st["L"], E, mrs.last_layers(st["L"], E, n), n, m, hl, per_token=True)
            pt = a["per_token"]
            o = {"hit_rate": a["hit_share"], "copies_per_token": float(pt["uploads"].mean()),
                 "copy_mib_per_token_calc": float(pt["uploads"].mean() * bytes_e / 2**20), "ne1_layers": float(pt["n1"].mean()),
                 "margin": m, "half_life": hl, "past_only": True, "demand_loading": False}
            if rows_seq is not None:
                o["hit_by_task"] = {names[s]: float(pt["hits"][rows_seq == s].sum() / pt["picks"][rows_seq == s].sum()) for s in score}
            return o
        r["adaptive"] = adapt(calls, const["margin"], const["half_life"], st["seq"])
        if full and n == MAIN:
            calls_f = [b[None, :].astype(np.int32) - li * E for row_ in sf["blk"] for li, b in enumerate(row_)]
            g2 = {(m, hl): adapt(calls_f, m, hl)["hit_rate"] for m in MARGINS for hl in HALF_LIVES}
            m, hl = max(g2, key=g2.get)
            r["adaptive_fit"] = {**adapt(calls, m, hl, st["seq"]), "fit_grid": {f"margin{a}_half{b}": v for (a, b), v in g2.items()}}
        gap = r["belady"]["hit_rate"] - r["lru"]["hit_rate"]
        for v in r.values():
            v["share_of_belady_gap"] = (v["hit_rate"] - r["lru"]["hit_rate"]) / gap
        out["sizes"][str(n)] = r
        print(f"n={n} ({time.time() - t0:.0f} s)", {k: (round(v["hit_rate"], 4), round(v["share_of_belady_gap"], 3)) for k, v in r.items()}, flush=True)
    return out


def main() -> int:
    t0 = time.time()
    const = qrs.engine_constants(os.environ["Q35_MODEL_DIR"])
    zf = np.load(sys.argv[1])
    z = {k: zf[k] for k in ("idx", "seq", "part", "token")}
    names = [str(n) for n in zf["names"]]
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    half = len(names) // 2
    first, second = list(range(half)), list(range(half, len(names)))
    # the replay against q35_route_stats' access-level LRU and Belady on the same stream (fold A's scored rows)
    st = stream_of(z, second, limit)
    flat = st["blk"].reshape(len(st["rows"]), -1)
    check = {}
    for name, mine, ref in (("lru", Lru(st), qrs.lru), ("belady", Belady(st), qrs.belady)):
        a, b = simulate(st["blk"], MAIN, mine)[0], ref(flat, MAIN)
        check[name] = {"this_replay_hits": int(a.sum()), "q35_route_stats_hits": int(b.sum()), "identical_per_row": bool(np.array_equal(a, b))}
    print("check", check, flush=True)
    for name, c in check.items():                           # the step replay never evicts one of the step's own 8 blocks
        assert abs(c["this_replay_hits"] / c["q35_route_stats_hits"] - 1) < 0.01, f"the step replay's {name} is not q35_route_stats'"
    out = {
        "what": "eviction policies on the decode-only rows of KAT-Coder-V2.5-Dev's routing (G493): hit rate, copies per "
                "token, share of the next-use (Belady) gain over LRU", "label": "measured on " + Path(sys.argv[1]).name + "; bytes calc",
        "engine_constants": const, "tasks": names, "runs": [str(r) for r in zf["runs"]] if "runs" in zf else None,
        "check_against_q35_route_stats": {**check, "note": "the step replay keeps a step's own 8 blocks resident (a layer needs them together); the "
                                          "access-level replays may evict one before its use in the same step: within 1%"},
        "fold_A": fold(z, names, first, second, SIZES, const, True, limit),
        "fold_B": fold(z, names, second, first, (MAIN,), const, False, limit),
        "limits": "10 tasks of two E2E-2 runs, one client and system prompt, Python edit tasks; 5 scored tasks per fold; "
                  "teacher-forced fp32 routing on transcripts whose tool results are cut at 300 characters; a session is the "
                  "scored tasks back to back; verify batches are the true tokens (every draft accepted)",
    }
    out["seconds"] = round(time.time() - t0, 1)
    out["peak_rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + "\n")
    print({"seconds": out["seconds"], "peak_rss_gib": out["peak_rss_gib"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
