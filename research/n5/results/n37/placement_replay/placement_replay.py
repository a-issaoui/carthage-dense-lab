#!/usr/bin/env python3
"""Offline replay: GPU expert-cache hit share of prediction-driven upload policies on KAT's routing (CPU only).

    nice -n 19 python3 -B placement_replay.py OUT_DIR [--stream decode|readme] [--stages base,pred,val,sim]

Reused from the repo BY IMPORT (python3 -B: nothing is written into the repo):
  research/n5/results/n35/route/q35_route_stats.py      lru(), belady()
  tools/moe_route_stats.py                               adaptive(), last_layers()  (the engine's policy as replayed)
  research/n5/results/n35/decode_model/q35_decode_model.py  t_cpu_split(), calibrate(), KAT, C_NE1_MS, R_CPU (tok/s formula)
Data: routes.npz (3 tasks = TEST: unique, slugify, undo), routes10.npz (its other 7 tasks = TRAIN).
Streams: decode = the output rows (part 2) of the test tasks, one after the other (q35_route_stats.decode_only);
         readme = the whole session of routes.npz as one-row calls, scored on the output rows (q35_decode_model.py,
         the README's 45.9 / 71.1 / 43.6).
Scheduler: time in layer units (token t, layer l runs at t*L + l). One serialized copy stream, an upload lasts
D_UP = 0.26 / 0.75 layer; a token bucket gives B / L credits per layer (cap 3 = one layer window); a block is a hit
only if its upload completed at or before its layer's start. A slot is taken (victim evicted) when the upload starts.
"""
import importlib.util
import json
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
REPO = Path("<repo-root>")
ROUTE = REPO / "research/n5/results/n35/route"


def _load(name: str, path: Path):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


qdm = _load("q35_decode_model", REPO / "research/n5/results/n35/decode_model/q35_decode_model.py")
qrs, mrs = qdm.qrs, qdm.mrs

E, CAP = 256, 1069
RAW = qdm.KAT["raw"]
D_UP = 0.26 / 0.75
CREDIT_CAP = 3.0
BUDGETS = (3, 8, 16, 32)
LOOK = (1, 2, 4, 8)
BIG = 1 << 40
_h = (REPO / "native/engine.h").read_text()
MARGIN = int(re.findall(r"\bint ne1_margin_ = (\d+);", _h)[0])
HALF = int(re.findall(r"\bint ne1_half_life_ = (\d+);", _h)[0])
ATT = lambda l: l % 4 == 3  # noqa: E731  attention mixers at layers 3, 7, ..., 39 (plans/2026-11-16_q36_kat_engine_family.md:10)
QS = 250.0  # uint8 scale of calibrated probabilities


# ---------------------------------------------------------------------------------------------- tok/s [calc]
def tok_s(hit: float, ups: float, n1: float = 40.0) -> dict:
    _, r_res = qdm.calibrate()
    K = qdm.KAT
    res_b = K["resident_mib"]["w4_head"] * qdm.MIB + 2 * K["state_mib"] * qdm.MIB + K["ctx"] * K["kv_bytes_per_pos"]
    res_ms = res_b / (r_res * 1e9) * 1e3
    routed, c = K["L"] * K["k"] * RAW, qdm.C_NE1_MS(K["k"], K["H"])
    return {"free": round(1e3 / qdm.t_cpu_split(res_ms, routed, hit, n1, c, qdm.R_CPU, ups * RAW)["ms"], 1),
            "dram": round(1e3 / qdm.t_cpu_split(res_ms, routed, hit, n1, c, qdm.R_CPU, ups * RAW, contention=True)["ms"], 1)}


# ---------------------------------------------------------------------------------------------- predictor
def cooc(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """src, dst [N, K] expert ids of paired rows -> [E, E] counts of (i in src row, j in dst row)."""
    return np.bincount((src[:, :, None].astype(np.int64) * E + dst[:, None, :]).ravel(), minlength=E * E).reshape(E, E)


def fit_tables(idx: np.ndarray, rows: np.ndarray, pairs: tuple, m: float, form: str) -> dict:
    """idx [L, T, K]; rows: token mask for same-token tables; pairs (a, b): index arrays of consecutive tokens.
    Returns per predictor ('k1'.. , 'xt') a [L, E, E] float32 table (mean: P(j | i); nb: log likelihood ratio) and
    'prior' [L, E] (frequency of expert j at layer l), 'logprior'."""
    L = idx.shape[0]
    prior = np.stack([np.bincount(idx[l][rows].ravel(), minlength=E) for l in range(L)]).astype(np.float64)
    prior = (prior + 0.5) / (prior.sum(1, keepdims=True) + 0.5 * E) * idx.shape[2]  # P(j in the set at layer l)
    out = {"prior": prior.astype(np.float32)}

    def table(c: np.ndarray, pj: np.ndarray) -> np.ndarray:
        p = (c + m * pj[None, :]) / (c.sum(1, keepdims=True) / idx.shape[2] + m)
        return (p if form == "mean" else np.log(p / pj[None, :])).astype(np.float32)

    for k in LOOK:
        t = np.zeros((L, E, E), np.float32)
        for l in range(L - k):
            t[l] = table(cooc(idx[l][rows], idx[l + k][rows]), prior[l + k])
        out[f"k{k}"] = t
    a, b = pairs
    out["xt"] = np.stack([table(cooc(idx[l][a], idx[l][b]), prior[l]) for l in range(L)])
    out["form"] = form
    return out


def raw_scores(tab: dict, name: str, src: np.ndarray, l: int) -> np.ndarray:
    """src [N, K] chosen experts at source layer l -> [N, E] raw scores for the target layer."""
    g = tab[name][l][src]  # [N, K, E]
    if tab["form"] == "mean":
        return g.mean(1)
    k = int(name[1:]) if name != "xt" else 0
    return g.sum(1) + np.log(tab["prior"][l + k])[None, :]


def topm_hits(score: np.ndarray, actual: np.ndarray, ms: tuple) -> dict:
    """score [N, E], actual [N, K] -> mean hits among the top-m per m."""
    order = np.argsort(-score, axis=1, kind="stable")[:, :max(ms)]
    member = np.zeros(score.shape, bool)
    np.put_along_axis(member, actual.astype(np.int64), True, axis=1)
    got = np.take_along_axis(member, order, axis=1).cumsum(1)
    return {m: float(got[:, m - 1].mean()) for m in ms}


def pav(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Pool adjacent violators: non-decreasing fit of y (weights w) in the order given."""
    vals, wts, cnts = [], [], []
    for yi, wi in zip(y.tolist(), w.tolist(), strict=True):
        vals.append(yi), wts.append(wi), cnts.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wts[-2] += wts[-1]
            cnts[-2] += cnts[-1]
            vals[-2] = v
            vals.pop(), wts.pop(), cnts.pop()
    return np.repeat(vals, cnts)


def calibrate_map(score: np.ndarray, member: np.ndarray, bins: int = 60) -> tuple:
    """Raw score -> empirical probability of being in the actual set (quantile bins, monotone)."""
    s, y = score.ravel(), member.ravel()
    edges = np.unique(np.quantile(s[:: max(1, s.size // 400000)], np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(edges) - 2)
    n = np.bincount(b, minlength=len(edges) - 1).astype(np.float64)
    pos = np.bincount(b, weights=y, minlength=len(edges) - 1)
    sx = np.bincount(b, weights=s, minlength=len(edges) - 1)
    ok = n > 0
    return sx[ok] / n[ok], pav(sx[ok] / n[ok], pos[ok] / n[ok], n[ok])


def stream_scores(tab: dict, cal: dict, idx: np.ndarray) -> dict:
    """Calibrated probabilities as uint8 (x QS) for a stream idx [L, T, K]: 'k#'[T, L, E] = P(expert at layer l + k,
    same token | set at layer l); 'xt'[T, L, E] = P(expert at layer l, next token | set at layer l)."""
    L, T, _ = idx.shape
    out = {}
    for name in [f"k{k}" for k in LOOK] + ["xt"]:
        k = int(name[1:]) if name != "xt" else 0
        a = np.zeros((T, L, E), np.uint8)
        for l in range(L - k):
            a[:, l] = np.rint(np.interp(raw_scores(tab, name, idx[l], l), *cal[name]) * QS).astype(np.uint8)
        out[name] = a
    return out


# ---------------------------------------------------------------------------------------------- simulator
def simulate(idx: np.ndarray, B: float, pol: dict, *, score_mask: np.ndarray | None = None, sc: dict | None = None,
             d: float = D_UP, unpaced: bool = False) -> dict:
    """idx [L, T, K] one-row decode stream. pol: {'kind': adaptive | pool | belady | ofreq | pred | hybrid, ...}."""
    L, T, K = idx.shape
    NB = L * E
    blk = (np.arange(L, dtype=np.int64)[:, None, None] * E + idx).transpose(1, 0, 2).copy()  # [T, L, K]
    kind = pol["kind"]
    evict = pol.get("evict", "freq")
    margin = pol.get("margin", MARGIN)
    owner = np.array([b[0] * E + b[1] for b in mrs.last_layers(L, E, CAP)], dtype=np.int64)  # the engine's first content
    slot_of = np.full(NB, -1, np.int64)
    slot_of[owner] = np.arange(CAP)
    ready = np.ones(CAP, bool)
    resb = np.zeros(NB, bool)
    resb[owner] = True
    infl_b = np.zeros(NB, bool)
    cnt = np.zeros(NB, np.int64)
    last_time = np.full(NB, -10**9, np.int64)
    last_tok = np.full(NB, -10**6, np.int64)
    miss_time = np.full(NB, -10**9, np.int64)
    protect = np.full(NB, -1, np.int64)
    nohit = np.zeros(NB, bool)  # uploaded, not hit yet
    inflight: deque = deque()
    free_at, credit = 0.0, (float("inf") if unpaced else 0.0)
    hits, ups, late, wasted = np.zeros(T, np.int64), np.zeros(T, np.int64), np.zeros(T, np.int64), np.zeros(T, np.int64)
    M = 1 << 24

    if kind == "belady":
        flat = blk.ravel()
        nxt = np.empty(flat.size, np.int64)
        lastp: dict = {}
        for i in range(flat.size - 1, -1, -1):
            b = int(flat[i])
            nxt[i] = lastp.get(b, BIG + i)
            lastp[b] = i // K  # time of the access = t * L + l
        nxt = nxt.reshape(T, L, K)
        nu = np.full(NB, BIG, np.int64)
        for b, tm in lastp.items():
            nu[b] = tm  # first use
    if kind == "ofreq":
        W = pol["window"]
        cum = np.zeros((T + 1, NB), np.int16)
        for t in range(T):
            cum[t + 1] = cum[t]
            np.add.at(cum[t + 1], blk[t].ravel(), 1)
    if kind in ("pred", "hybrid"):
        src, thq = pol["src"], int(round(pol["theta"] * QS))
        pscore, xscore = np.zeros(NB, np.uint8), np.zeros(NB, np.uint8)
        pdue = np.repeat(np.arange(L, dtype=np.int64), E)

    def victim(t: int, now: int) -> int:
        own = owner
        free = ready & (protect[own] < now)
        if evict == "freq":
            key = np.where(free, cnt[own], BIG)
            v = int(np.argmin(key))
            return v if key[v] < BIG else -1
        if evict == "lru":
            key = np.where(free, last_time[own], BIG)
            v = int(np.argmin(key))
            return v if key[v] < BIG else -1
        stal = t - last_tok[own]  # stale: tokens since the last touch; touched in this pass = protected
        key = np.where(free & (stal > 0), stal * M - cnt[own], -BIG)
        v = int(np.argmax(key))
        return v if key[v] > -BIG else -1

    for t in range(T):
        if kind == "ofreq":
            fc = (cum[min(T, t + 1 + W)] - cum[t + 1]).astype(np.int64)
        for l in range(L):
            now = t * L + l
            while inflight and inflight[0][0] <= now:
                _, b, s = inflight.popleft()
                ready[s], resb[b], infl_b[b] = True, True, False
            ids = blk[t, l]
            r = resb[ids]
            hits[t] += np.count_nonzero(r)
            nohit[ids[r]] = False
            fl = infl_b[ids]
            if fl.any():
                late[t] += int(fl.sum())  # routed while its upload is still in flight
            cnt[ids] += 1
            last_time[ids] = now
            last_tok[ids] = t
            miss = ids[~r]
            miss_time[miss] = now
            if kind == "belady":
                nu[ids] = nxt[t, l]
            if not unpaced:
                credit = min(credit + B / L, CREDIT_CAP)

            def upload(x: int, v: int) -> None:
                nonlocal free_at, credit
                old = owner[v]
                slot_of[old], resb[old] = -1, False
                if nohit[old]:
                    wasted[t] += 1
                    nohit[old] = False
                owner[v], slot_of[x], ready[v], infl_b[x], nohit[x] = x, v, False, True, True
                free_at = max(now, free_at) + d
                inflight.append((free_at, x, v))
                credit -= 1
                ups[t] += 1

            if kind in ("pred", "hybrid"):
                lo = l * E
                if src != "xl":
                    xs = sc["xt"][t, l]
                    pscore[lo:lo + E] = xs
                    xscore[lo:lo + E] = xs
                else:
                    pscore[lo:lo + E] = 0
                pdue[lo:lo + E] = now + L
                if src != "xt":
                    for k in (8, 4, 2, 1):
                        if l + k < L:
                            tl = (l + k) * E
                            s = sc[f"k{k}"][t, l]
                            pscore[tl:tl + E] = np.maximum(s, xscore[tl:tl + E]) if src == "both" else s
            if kind in ("adaptive", "hybrid") and miss.size and credit >= 1 and free_at < now + 1:
                for x in sorted(miss.tolist(), key=lambda x: (-cnt[x], x)):
                    if infl_b[x]:
                        continue
                    if not (credit >= 1 and free_at < now + 1):
                        break
                    v = victim(t, now)
                    if v < 0 or cnt[x] - cnt[owner[v]] < margin:
                        break
                    upload(x, v)
            if kind == "pool":
                while credit >= 1 and free_at < now + 1:
                    m = (slot_of < 0) & (miss_time >= now - L)
                    s = np.where(m, cnt if pol["rank"] == "freq" else miss_time, -1)
                    c = int(np.argmax(s))
                    if s[c] < 0:
                        break
                    v = victim(t, now)
                    if v < 0 or (evict == "lru" and last_time[owner[v]] >= miss_time[c]):
                        break
                    upload(c, v)
            elif kind == "belady":
                while credit >= 1 and free_at < now + 1:
                    arr = max(now, free_at) + d
                    m = (slot_of < 0) & ((miss_time >= t * L) if pol["mode"] == "reactive" else (nu >= arr))
                    s = np.where(m, nu, BIG)
                    c = int(np.argmin(s))
                    if s[c] >= BIG:
                        break
                    key = np.where(ready, nu[owner], -1)
                    v = int(np.argmax(key))
                    if key[v] <= s[c]:
                        break
                    upload(c, v)
            elif kind == "ofreq":
                while credit >= 1 and free_at < now + 1:
                    s = np.where(slot_of < 0, fc, -1)
                    c = int(np.argmax(s))
                    key = np.where(ready, fc[owner], BIG)
                    v = int(np.argmin(key))
                    if s[c] <= key[v]:
                        break
                    upload(c, v)
            elif kind in ("pred", "hybrid"):
                while credit >= 1 and free_at < now + 1:
                    arr = max(now, free_at) + d
                    s = np.where((slot_of < 0) & (pdue >= arr), pscore, 0)
                    c = int(np.argmax(s))
                    if s[c] < max(thq, 1):
                        break
                    v = victim(t, now)
                    if v < 0:
                        break
                    upload(c, v)
                    protect[c] = pdue[c]
                    if evict == "lru":
                        last_time[c] = pdue[c]
                    elif evict == "stale":
                        last_tok[c] = pdue[c] // L
        if (t + 1) % HALF == 0:
            cnt >>= 1
    mk = np.ones(T, bool) if score_mask is None else score_mask
    n = int(mk.sum())
    hit, u = float(hits[mk].sum() / (n * L * K)), float(ups[mk].mean())
    return {"hit": hit, "uploads_per_token": u, "upload_mib_per_token_calc": u * RAW / 2**20,
            "late_per_token": float(late[mk].mean()), "wasted_per_token": float(wasted[mk].mean()),
            "wasted_share_of_uploads": float(wasted[mk].sum() / max(1, ups[mk].sum())),
            "never_hit_still_resident_at_end": int(nohit.sum()),
            "hit_second_half": float(hits[mk][n // 2:].sum() / ((n - n // 2) * L * K)),
            "tok_s_calc": tok_s(hit, u), "hits_total": int(hits[mk].sum()), "uploads_total": int(ups[mk].sum())}


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    out_dir = Path(sys.argv[1])
    stream = sys.argv[sys.argv.index("--stream") + 1] if "--stream" in sys.argv else "decode"
    stages = (sys.argv[sys.argv.index("--stages") + 1] if "--stages" in sys.argv else "base,pred,val,sim").split(",")
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    res_path = out_dir / f"results_{stream}.json"
    res: dict = json.loads(res_path.read_text()) if res_path.exists() else {}
    t0 = time.time()

    def save() -> None:
        res_path.write_text(json.dumps(res, indent=1) + "\n")

    def log(*a) -> None:  # noqa: ANN002
        print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

    z3, z10 = np.load(ROUTE / "routes.npz"), np.load(ROUTE / "routes10.npz")
    names10 = [str(n) for n in z10["names"]]
    res["inventory"] = {f: {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files} for f, z in (("routes.npz", z3), ("routes10.npz", z10))}
    idx3, seq3, part3 = z3["idx"], z3["seq"], z3["part"]
    idx10, seq10, part10 = z10["idx"], z10["seq"], z10["part"]
    L, T3, K = idx3.shape
    n3 = int((seq10 < 3).sum())
    assert n3 == T3 and np.array_equal(idx10[:, :n3], idx3), "routes10's first three tasks are not routes.npz"
    out3 = part3 == 2
    if stream == "decode":
        tidx, tmask = idx3[:, out3], None
    else:
        tidx, tmask = idx3, out3
    res["split"] = {"test_tasks": names10[:3], "train_tasks": names10[3:], "validation_inside_train": names10[8:],
                    "test_tokens_scored": int(out3.sum()), "stream": stream, "stream_tokens": int(tidx.shape[1]),
                    "train_output_tokens": int(((seq10 >= 3) & (part10 == 2)).sum())}
    log("split", res["split"])

    # ---- 1. baselines
    if "base" in stages:
        base: dict = {}
        for nm, ix, mk in (("readme_stream_full_session_scored_on_output", idx3, out3), ("decode_only_stream", idx3[:, out3], None)):
            T = ix.shape[1]
            mk_ = np.ones(T, bool) if mk is None else mk
            block = qdm.blocks_of(ix, K, E)
            row = {}
            for pol, fn in (("lru", qrs.lru), ("belady", qrs.belady)):
                h = fn(block, CAP)
                row[pol] = {"hit": float(h[mk_].sum() / (mk_.sum() * L * K)), "copies_per_token": float(L * K - h[mk_].mean())}
            calls = [ix[li, t:t + 1].astype(np.int32) for t in range(T) for li in range(L)]
            a = mrs.adaptive(calls, L, E, mrs.last_layers(L, E, CAP), CAP, MARGIN, HALF, per_token=True)["per_token"]
            hit, u, n1 = float(a["hits"][mk_].sum() / a["picks"][mk_].sum()), float(a["uploads"][mk_].mean()), float(a["n1"][mk_].mean())
            row["adaptive"] = {"hit": hit, "uploads_per_token": u, "ne1_layers": n1, "tok_s_calc": tok_s(hit, u, n1),
                               "hits_total": int(a["hits"][mk_].sum()), "uploads_total": int(a["uploads"][mk_].sum())}
            # this file's simulator on the same policy with instant, unpaced uploads must equal the repo's replay
            s = simulate(ix, 0, {"kind": "adaptive", "evict": "freq"}, score_mask=mk, d=0.0, unpaced=True)
            row["simulator_check_adaptive_instant"] = {"hits_total": s["hits_total"], "uploads_total": s["uploads_total"],
                                                       "equal_to_repo_replay": s["hits_total"] == row["adaptive"]["hits_total"]
                                                       and s["uploads_total"] == row["adaptive"]["uploads_total"]}
            base[nm] = row
            log(nm, {p: round(v["hit"], 4) for p, v in row.items() if "hit" in v}, row["simulator_check_adaptive_instant"])
        rd = base["readme_stream_full_session_scored_on_output"]
        base["readme_targets"] = {"lru": 0.459, "belady": 0.711, "adaptive": 0.436}
        base["within_0.5_points"] = {p: abs(rd[p]["hit"] - v) <= 0.005 for p, v in base["readme_targets"].items()}
        res["baselines"] = base
        save()
        if not all(base["within_0.5_points"].values()) or not all(r["simulator_check_adaptive_instant"]["equal_to_repo_replay"]
                                                                  for r in base.values() if isinstance(r, dict) and "simulator_check_adaptive_instant" in r):
            log("BASELINES NOT REPRODUCED - stop", base["within_0.5_points"])
            return 1

    # ---- 2. predictor: fit on train, choose its form on a validation split inside train, score on test
    pos10 = np.arange(idx10.shape[1])

    def rows_pairs(tasks: list, which: str) -> tuple:
        ts = np.isin(seq10, tasks)
        if which == "output":
            rows = ts & (part10 == 2)
            adj = rows[:-1] & rows[1:] & (seq10[:-1] == seq10[1:])
        else:  # every conversation row of the tasks, the shared prefix once
            rows = ts & ((part10 > 0) | (seq10 == tasks[0]))
            adj = rows[:-1] & rows[1:] & (seq10[:-1] == seq10[1:])
        a = pos10[:-1][adj]
        return rows, (a, a + 1)

    def decode_stream(tasks: list) -> np.ndarray:
        return idx10[:, np.isin(seq10, tasks) & (part10 == 2)]

    def stream_pairs(ix: np.ndarray, seqs: np.ndarray) -> tuple:
        a = np.flatnonzero(seqs[:-1] == seqs[1:])
        return a, a + 1

    names = [f"k{k}" for k in LOOK] + ["xt"]
    MS = (8, 16, 32)

    def evaluate(tab: dict, ix: np.ndarray, seqs: np.ndarray, cal: dict | None = None) -> dict:
        """Per predictor and target layer: mean hits among the top-m, co-occurrence vs frequency-only (and 'both')."""
        a, b = stream_pairs(ix, seqs)
        o: dict = {}
        for nm in names:
            k = int(nm[1:]) if nm != "xt" else 0
            rows = []
            for l in range(L - k):
                src, act = (ix[l], ix[l + k]) if k else (ix[l][a], ix[l][b])
                tgt = l + k
                r = {"src_layer": l, "tgt_layer": tgt, "kind": ("A" if ATT(l) else "D") + ">" + ("A" if ATT(tgt) else "D"),
                     "pred": topm_hits(raw_scores(tab, nm, src, l), act, MS),
                     "freq": topm_hits(np.broadcast_to(tab["prior"][tgt], (len(act), E)), act, MS)}
                if not k:
                    r["prev_set_m8"] = float((src[:, :, None] == act[:, None, :]).any(1).sum(1).mean())
                rows.append(r)
            o[nm] = rows
        return o

    def summarise(ev: dict) -> dict:
        s: dict = {}
        for nm, rows in ev.items():
            groups = {"all": rows, **{g: [r for r in rows if r["kind"] == g] for g in sorted({r["kind"] for r in rows})},
                      "tgt_attention": [r for r in rows if r["kind"].endswith("A")], "tgt_deltanet": [r for r in rows if r["kind"].endswith("D")]}
            s[nm] = {}
            for g, rs in groups.items():
                if not rs:
                    continue
                e = {"transitions": len(rs)}
                for m in MS:
                    p, f = np.mean([r["pred"][m] for r in rs]), np.mean([r["freq"][m] for r in rs])
                    e[f"m{m}"] = {"precision": round(p / m, 4), "recall": round(p / K, 4), "freq_precision": round(f / m, 4),
                                  "freq_recall": round(f / K, 4), "lift": round(p / f, 2)}
                if "prev_set_m8" in rs[0]:
                    e["prev_token_set_recall"] = round(float(np.mean([r["prev_set_m8"] for r in rs])) / K, 4)
                s[nm][g] = e
        return s

    fit_tasks, val_tasks, train_tasks = [3, 4, 5, 6, 7], [8, 9], [3, 4, 5, 6, 7, 8, 9]
    seq_dec10 = seq10[part10 == 2]
    val_ix, val_seq = decode_stream(val_tasks), seq_dec10[np.isin(seq_dec10, val_tasks)]
    if "pred" in stages:
        grid = []
        for which in ("output", "all"):
            rows, pairs = rows_pairs(fit_tasks, which)
            for form in ("mean", "nb"):
                for m in (10.0, 50.0, 200.0):
                    tab = fit_tables(idx10, rows, pairs, m, form)
                    sm = summarise(evaluate(tab, val_ix, val_seq))
                    score = float(np.mean([sm[nm]["all"]["m8"]["precision"] for nm in names]))
                    grid.append({"rows": which, "form": form, "m": m, "val_top8_precision_mean": round(score, 4),
                                 **{nm: sm[nm]["all"]["m8"]["precision"] for nm in names}})
                    log("val", grid[-1])
        best = max(grid, key=lambda g: g["val_top8_precision_mean"])
        res["predictor_choice_on_validation_inside_train"] = {"grid": grid, "chosen": best}
        save()
    best = res["predictor_choice_on_validation_inside_train"]["chosen"]

    def tables(tasks: list) -> dict:
        rows, pairs = rows_pairs(tasks, best["rows"])
        return fit_tables(idx10, rows, pairs, best["m"], best["form"])

    tab_fit = tables(fit_tasks)
    # calibration (raw score -> probability) on the validation tasks, tables fitted on the other five
    cal: dict = {}
    a, b = stream_pairs(val_ix, val_seq)
    for nm in names:
        k = int(nm[1:]) if nm != "xt" else 0
        S, Y = [], []
        for l in range(L - k):
            src, act = (val_ix[l], val_ix[l + k]) if k else (val_ix[l][a], val_ix[l][b])
            s = raw_scores(tab_fit, nm, src, l)
            mem = np.zeros(s.shape, bool)
            np.put_along_axis(mem, act.astype(np.int64), True, axis=1)
            S.append(s[::3].astype(np.float32)), Y.append(mem[::3])
        cal[nm] = calibrate_map(np.concatenate(S), np.concatenate(Y))
        log("calibration", nm, "p range", round(float(cal[nm][1].min()), 4), round(float(cal[nm][1].max()), 4))
    del S, Y
    tab = tables(train_tasks)
    test_dec = idx3[:, out3]
    test_seq = seq3[out3]
    if "pred" in stages:
        ev = evaluate(tab, test_dec, test_seq)
        res["predictor_test"] = {"label": "measured on replay (test tasks' output rows; tables from the 7 train tasks)",
                                 "summary": summarise(ev), "per_transition": ev,
                                 "calibration_p_max": {nm: float(cal[nm][1].max()) for nm in names}}
        save()
        for nm in names:
            log("test", nm, res["predictor_test"]["summary"][nm]["all"])

    # ---- 3. choose theta per eviction on the validation tasks (tables from the five fit tasks), budget 16
    THETAS = (0.1, 0.2, 0.3, 0.45)
    if "val" in stages:
        sc_val = stream_scores(tab_fit, cal, val_ix)
        tv: dict = {}
        for ev_ in ("lru", "stale", "freq", "hybrid"):
            tv[ev_] = {}
            for th in THETAS:
                pol = {"kind": "hybrid", "evict": "freq", "src": "both", "theta": th} if ev_ == "hybrid" else \
                      {"kind": "pred", "evict": ev_, "src": "both", "theta": th}
                r = simulate(val_ix, 16, pol, sc=sc_val)
                tv[ev_][str(th)] = {"hit": round(r["hit"], 4), "uploads_per_token": round(r["uploads_per_token"], 2)}
                log("theta", ev_, th, tv[ev_][str(th)])
            tv[ev_]["chosen"] = float(max(THETAS, key=lambda th: tv[ev_][str(th)]["hit"]))
        tv["reference_adaptive_on_validation"] = round(simulate(val_ix, 0, {"kind": "adaptive"}, d=0.0, unpaced=True)["hit"], 4)
        res["theta_choice_on_validation_inside_train"] = tv
        del sc_val
        save()
    tv = res["theta_choice_on_validation_inside_train"]

    # ---- 4. policies on the test stream
    if "sim" in stages:
        sc = stream_scores(tab, cal, tidx)
        # static comparator: the 1,069 most used train blocks, never updated
        cnt_tr = np.concatenate([np.bincount(idx10[l][np.isin(seq10, train_tasks) & (part10 == 2)].ravel(), minlength=E) for l in range(L)])
        static = np.zeros(L * E, bool)
        static[np.argsort(-cnt_tr, kind="stable")[:CAP]] = True
        bt = qdm.blocks_of(test_dec, K, E)
        sims = res.setdefault("policies", {})
        h = float(static[bt].mean())
        sims["static_top_train_blocks"] = {"0": {"hit": h, "uploads_per_token": 0.0, "tok_s_calc": tok_s(h, 0.0)}}
        pols: dict = {
            "adaptive_m3_scheduled": {"kind": "adaptive", "evict": "freq"},
            "adaptive_m1_scheduled": {"kind": "adaptive", "evict": "freq", "margin": 1},
            "belady_budget_reactive": {"kind": "belady", "mode": "reactive"},
            "belady_budget_prefetch": {"kind": "belady", "mode": "prefetch"},
            "oracle_future_freq_w64": {"kind": "ofreq", "window": 64},
            "oracle_future_freq_w256": {"kind": "ofreq", "window": 256},
            "lru_budget_recent": {"kind": "pool", "rank": "recent", "evict": "lru"},
            "leaststale_adaptive_m3": {"kind": "adaptive", "evict": "stale"},
            "leaststale_adaptive_m1": {"kind": "adaptive", "evict": "stale", "margin": 1},
            "leaststale_freq_upload": {"kind": "pool", "rank": "freq", "evict": "stale"},
            "hybrid_adaptive_plus_pred_both": {"kind": "hybrid", "evict": "freq", "src": "both", "theta": tv["hybrid"]["chosen"]},
        }
        for ev_ in ("lru", "stale", "freq"):
            for src in ("both", "xl", "xt"):
                pols[f"pred_{src}_{ev_}"] = {"kind": "pred", "evict": ev_, "src": src, "theta": tv[ev_]["chosen"]}
        for nm, pol in pols.items():
            if only and nm not in only:
                continue
            row = sims.setdefault(nm, {})
            row["policy"] = pol
            for B in BUDGETS:
                if str(B) in row:
                    continue
                r = simulate(tidx, B, pol, score_mask=tmask, sc=sc)
                row[str(B)] = r
                log(nm, B, round(r["hit"], 4), "ups", round(r["uploads_per_token"], 2), "late", round(r["late_per_token"], 3),
                    "wasted", round(r["wasted_share_of_uploads"], 3), r["tok_s_calc"])
                save()
        if not only:
            r = simulate(tidx, 0, {"kind": "adaptive", "evict": "freq"}, score_mask=tmask, unpaced=True)
            sims["adaptive_m3_unpaced_real_delay"] = {"inf": r}
            log("adaptive unpaced real delay", round(r["hit"], 4), round(r["uploads_per_token"], 2))
        save()
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
