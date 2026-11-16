#!/usr/bin/env python3
"""N35 KAT speculative decoding, parts 2 and 3 (G497's re-derivation): the cost of a verify pass of R rows under the
decode model, and the predicted tok/s of copy-from-context drafts, forced-token fast-forward and a draft model.
CPU only, numpy; nothing here is a measurement of KAT's speed.

    python3 -B q35_spec_model.py [TOKENIZER.json]      -> spec_model.json beside this file (about 1 minute, one core)

Reused, not copied: ../decode_model/q35_decode_model.py (rates, KAT geometry, calibrate, C_NE1_MS), tools/moe_route_stats.py
(the engine's adaptive policy: the replay here stores the cache content per call and is asserted equal to it token by
token), q35_spec_accept.py (drafts and the loop). Rows: a pass of R rows = the row of the last accepted token + R - 1
drafted or forced rows; it yields accepted + 1 tokens. R = 1 is plain decode.

Pass cost (ms), per start position t and R, from the routing of the real rows t .. t+R-1 (../route/routes10.npz):
  resident  one read of the resident weights is shared by the rows; each further row adds its own work and its own
            DeltaNet state update (the recurrence is sequential per row: 2 x 62.8 MiB read and written per row)
  experts   the distinct experts the R rows route to per layer: those not resident are computed on the CPU (weights
            read once at R_cpu, c_row per further row of the same expert), the resident ones on the GPU beside them
            (the longer of the two, as in decode); resident = the adaptive cache's content when row t's layer runs
  ne1       per layer with a resident block: 6 launches + 1 sync, and the rows' outputs over PCIe
  rollback  a drafted pass keeps the state it started from; a partial acceptance rebuilds the state after the accepted rows
Scenarios: A [calc] = batched kernels that do not exist (GEMM resident: gpu_macs per further row; state kept by buffer
swap, rebuilt in one sweep); B [estimate] = the 30B's built 2..16-row class carried over (results/n32/qs: its measured
per-row resident cost and fixed pass overhead as shares of the one-row resident time, its CPU-expert miss against this
formula; a state copy per drafted pass, the recurrence replayed per accepted row); C [estimate] = B with every further
row's cost x the 30B's unexplained excess on real traffic over its synthetic rows (results/n32/qu, FIXES G388).
Rejected rows: their routing is unknown (the model never ran them); the true continuation's rows stand in [estimate],
and a sensitivity row prices them as sharing no expert with the pass.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
N32 = REPO / "research" / "n5" / "results" / "n32"


def _load(name: str, path: Path):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qdm = _load("q35_decode_model", HERE.parent / "decode_model" / "q35_decode_model.py")
acc = _load("q35_spec_accept", HERE / "q35_spec_accept.py")
mrs = qdm.mrs

MIB = 1 << 20
JMAX = acc.MAXROWS
HEAD, BLOCKS = "w4_head", 1069
DRAFT_GPU_MIB = 430.0   # [estimate] a 0.8B draft at about 4.5 bits per weight resident in VRAM
DRAFT_RATES = (40.0, 100.0, 200.0, 400.0, float("inf"))
DRAFT_KS = (2, 4, 8, 16)
ROW_TABLE = (1, 2, 3, 5, 9, 17, 33)


# ---- the adaptive cache with its content stored per call --------------------------------------------------------------
def adaptive_snap(idx: np.ndarray, rows: np.ndarray, E: int, blocks: int, margin: int, half_life: int) -> dict:
    """tools/moe_route_stats.py adaptive() on the one-row calls of `rows`, token by token, keeping for every call the
    resident experts of its layer before the call. main() asserts hits and uploads per token equal adaptive()'s."""
    L = idx.shape[0]
    cnt, owner, where = np.zeros(L * E, np.int64), np.full(blocks, -1, np.int64), np.full(L * E, -1, np.int64)
    layer_n = np.zeros(L, np.int64)
    for b, (layer, e) in enumerate(mrs.last_layers(L, E, blocks)):
        owner[b], where[layer * E + e] = layer * E + e, b
        layer_n[layer] += 1
    N = len(rows)
    snap = np.zeros((N, L, E), bool)
    hits, ups, n1 = np.zeros(N, np.int64), np.zeros(N, np.int64), np.zeros(N, np.int64)
    one_row = 0
    for r, t in enumerate(rows.tolist()):
        for li in range(L):
            snap[r, li] = where[li * E:(li + 1) * E] >= 0
            ids = li * E + idx[li, t].astype(np.int64)
            res = where[ids] >= 0
            hits[r] += int(res.sum())
            n1[r] += int(layer_n[li] > 0)
            cnt[ids] += 1
            for x in sorted(ids[~res].tolist(), key=lambda x: (-cnt[x], x)) if blocks else ():
                key = np.where(owner >= 0, cnt[np.maximum(owner, 0)], -1)
                v = int(np.argmin(key))
                if cnt[x] - key[v] < margin:
                    break
                if owner[v] >= 0:
                    where[owner[v]] = -1
                    layer_n[owner[v] // E] -= 1
                owner[v], where[x] = x, v
                layer_n[li] += 1
                ups[r] += 1
            one_row += 1
            if one_row % (half_life * L) == 0:
                cnt >>= 1
    return {"snap": snap, "hits": hits, "uploads": ups, "n1": n1}


def window_counts(idx: np.ndarray, rows: np.ndarray, snap: np.ndarray, seq: np.ndarray) -> dict:
    """[row, j]: over the rows t .. t+j, the distinct experts not resident (dm) / resident (dh) and the routed picks not
    resident (pm) / resident (ph), summed over the layers. A window past its sequence's end takes the rows before t."""
    N, L, _ = snap.shape
    last = np.array([np.flatnonzero(seq == s)[-1] for s in range(int(seq.max()) + 1)])[seq[rows]]
    seen = np.zeros_like(snap)
    out = {k: np.zeros((N, JMAX)) for k in ("dm", "dh", "pm", "ph")}
    for j in range(JMAX):
        pos = rows + j
        pos = np.where(pos > last, rows - (pos - last), pos)
        ids = idx[:, pos, :].transpose(1, 0, 2).astype(np.int64)
        new, hit = ~np.take_along_axis(seen, ids, 2), np.take_along_axis(snap, ids, 2)
        out["dm"][:, j], out["dh"][:, j] = (new & ~hit).sum((1, 2)), (new & hit).sum((1, 2))
        out["pm"][:, j], out["ph"][:, j] = (~hit).sum((1, 2)), hit.sum((1, 2))
        np.put_along_axis(seen, ids, True, 2)
    return {k: np.cumsum(v, 1) for k, v in out.items()}


# ---- the 30B's measured multi-row class -------------------------------------------------------------------------------
def calibrate_30b(res30_ms: float) -> dict:
    """What the 30B's built 2..16-row verify class (FIXES G386) measured, as shares this model can carry to KAT."""
    s = qdm.B30["shape"]
    raw, c_row = s["raw"], qdm.C_ROW_US_30B * 1e-3
    vp = {k: json.loads((N32 / "qs" / f"vprof_hg1rows1_k{k}_c3000.json").read_text()) for k in (2, 4, 8, 16)}
    R = np.array(sorted(vp), float)
    rest = np.array([vp[int(k)]["ms"] - vp[int(k)]["moe_cpu_ms"] for k in R])
    slope, icpt = np.polyfit(R - 1, rest, 1)
    # the NE1 rows lines of results/n32/qs (vprof ... distinct 3000; 13 passes each): routed rows, rows served, distinct, distinct resident
    counts = {16: (79872, 40391, 21203, 5161), 4: (19968, 9646, 10621, 3796)}
    cpu = {}
    for k, (rows, served, dist, dres) in counts.items():
        passes = rows / (k * s["k"] * s["layers"])
        model = ((dist - dres) * raw / (qdm.R_CPU * 1e9) * 1e3 + ((rows - served) - (dist - dres)) * c_row) / passes
        cpu[k] = {"model_ms": round(model, 1), "measured_ms": vp[k]["moe_cpu_ms"], "measured_over_model": round(vp[k]["moe_cpu_ms"] / model, 3),
                  "distinct_per_pass": round(dist / passes, 1), "distinct_resident_share": round(dres / dist, 3), "rows_served_share": round(served / rows, 3)}
    cpu_factor = float(np.mean([v["measured_over_model"] for v in cpu.values()]))
    # real traffic (results/n32/qu/lookup_sim.py.txt: median pass ms by rows on 54 requests, prompts under 4,000 tokens)
    real = {1: 42, 2: 82, 3: 113, 4: 140, 5: 155, 8: 242, 9: 239, 16: 361}
    bare1 = qdm.B30["points"][-1][3]  # 39.7 ms, the bare adaptive one-row token
    excess = {k: round((real[k] - real[1]) / (vp[k]["ms"] - bare1), 3) for k in (2, 4, 8, 16)}
    return {
        "label": "measured on the 30B (files named); the shares are what scenario B and C carry to KAT [estimate]",
        "synthetic_pass_ms": {str(k): vp[k] for k in vp}, "synthetic_source": "results/n32/qs/vprof_hg1rows1_k*_c3000.json (716 blocks, context 3,000, distinct rows)",
        "non_cpu_expert_ms_by_rows": {str(int(k)): round(float(v), 2) for k, v in zip(R, rest, strict=True)},
        "fit_non_cpu_ms": {"per_further_row": round(float(slope), 3), "at_one_row": round(float(icpt), 3), "one_row_resident_ms": round(res30_ms, 3),
                           "label": "least squares on the four row counts"},
        "row_share": float(slope / res30_ms), "fixed_share": float(max(0.0, icpt - res30_ms) / res30_ms),
        "cpu_expert_check": cpu, "cpu_factor": cpu_factor,
        "real_traffic_pass_ms_median": real, "real_source": "results/n32/qu/lookup_sim.py.txt (FIXES G388)",
        "real_pass_over_plain": {str(k): round(v / real[1], 2) for k, v in real.items()},
        "real_tokens_per_plain_time_if_all_accepted": {str(k): round(k * real[1] / v, 2) for k, v in real.items() if k > 1},
        "real_excess_over_synthetic": excess, "excess_factor": float(np.mean(list(excess.values()))),
        "excess_label": "(real pass - real plain) / (synthetic pass - bare plain); not explained in G388 (the candidate there is the "
                        "resident share of the distinct experts of real rows, which this study measures for KAT: C may count it twice)",
    }


# ---- pass cost --------------------------------------------------------------------------------------------------------
class Cost:
    def __init__(self, cal: dict, r_res: float, counts: dict, n1: np.ndarray, scn: str, r_cpu: float = qdm.R_CPU,
                 c_row_mult: float = 1.0, rollback: str = "model", lonely_rejects: bool = False, res_row_mult: float = 1.0) -> None:
        K = qdm.KAT
        self.scn, self.rollback, self.lonely = scn, rollback, lonely_rejects
        raw = K["raw"]
        state = 2 * K["state_mib"] * MIB / (r_res * 1e9) * 1e3
        res = (K["resident_mib"][HEAD] * MIB + 2 * K["state_mib"] * MIB + K["ctx"] * K["kv_bytes_per_pos"]) / (r_res * 1e9) * 1e3
        rho = K["macs_row"] / qdm.GPU_MACS * 1e3
        c_row = qdm.C_ROW_US_30B * 1e-3 * K["I"] / 768 * c_row_mult
        g_row = 3 * K["H"] * K["I"] / qdm.GPU_MACS * 1e3
        R = np.arange(1, JMAX + 1)[None, :]
        many = R > 1
        if scn == "A":
            self.row = (rho + state) * res_row_mult
            fixed, cpu_f = 0.0, 1.0
        else:
            self.row = (cal["row_share"] * (res - state) + state) * res_row_mult
            fixed, cpu_f = cal["fixed_share"] * res, cal["cpu_factor"]
        cpu = (counts["dm"] * raw / (r_cpu * 1e9) * 1e3 + (counts["pm"] - counts["dm"]) * c_row) * np.where(many, cpu_f, 1.0)
        gpu = counts["dh"] * raw / (qdm.R_VRAM * 1e9) * 1e3 + (counts["ph"] - counts["dh"]) * g_row
        ne1 = n1[:, None] * ((6 * qdm.moe.rate("launch_us") + qdm.moe.rate("sync_us")) * 1e-3 + R * K["k"] * K["H"] * 4 / (qdm.R_PCIE * 1e9) * 1e3)
        assert abs(ne1[0, 0] / n1[0] - qdm.C_NE1_MS(K["k"], K["H"])) < 1e-12
        t = res + many * fixed + (R - 1) * self.row + np.maximum(cpu, gpu) + ne1
        if scn == "C":
            t = t[:, :1] + (t - t[:, :1]) * cal["excess_factor"]
        self.t, self.state, self.res = t, state, res
        self.terms = {"resident_one_row_ms": res, "resident_per_further_row_ms": self.row, "fixed_multi_row_ms": fixed, "state_read_write_ms": state,
                      "cpu_ms_per_distinct_missing_expert": raw / (r_cpu * 1e9) * 1e3, "cpu_ms_per_further_expert_row": c_row,
                      "gpu_ms_per_distinct_resident_expert": raw / (qdm.R_VRAM * 1e9) * 1e3, "cpu_factor_multi_row": cpu_f}
        # one more row that shares nothing: a plain token's experts and layer overhead + the row's resident work
        self.lonely_row = float((t[:, 0] - res).mean()) + self.row
        self.plain_ms = float(t[:, 0].mean())

    def snapshot(self) -> float:
        return 0.0 if self.scn == "A" else self.state

    def partial(self, r: int, f: int, a: int) -> float:
        if self.rollback == "rerun":   # no kept row inputs: the accepted rows are run again from the snapshot
            return self.state + float(self.t[r, f + a])
        return self.state if self.scn == "A" else (f + a + 1) * self.state

    def pass_ms(self, r: int, f: int, k: int, a: int) -> float:
        if self.lonely and a < k:
            t = float(self.t[r, f + a]) + (k - a) * self.lonely_row * (CAL_EXCESS if self.scn == "C" else 1.0)
        else:
            t = float(self.t[r, f + k])
        if k:
            t += self.snapshot() + (self.partial(r, f, a) if a < k else 0.0)
        return t


CAL_EXCESS = 1.0


def run_time(cost: Cost, seqs: list[dict], evs: list[list[tuple]], row_of: list[np.ndarray]) -> dict:
    per, tot_t, tot_n = {}, 0.0, 0
    for sq, ev, ro in zip(seqs, evs, row_of, strict=True):
        ms = sum(cost.pass_ms(int(ro[t]), f, k, a) for t, f, k, a, _ in ev)
        n = sum(y for *_, y in ev)
        per[sq["name"]] = round(n / ms * 1e3, 2)
        tot_t, tot_n = tot_t + ms, tot_n + n
    return {"tok_s": tot_n / tot_t * 1e3, "ms_per_token": tot_t / tot_n, "per_task_tok_s": per}


def oracle_events(cost: Cost, sq: dict, ro: np.ndarray, plain_ms: float) -> list[tuple]:
    """A bound: the draft is exactly the run that will be accepted (longest source, up to 32), taken only when its pass
    costs less than the plain tokens it replaces."""
    ev, ids = [], sq["ids"]
    for s, e in sq["runs"]:
        t = s
        while t < e:
            p = int(sq["src_long"][t])
            a = min(acc.cprefix(ids, p, t, JMAX - 1), e - t - 1) if p >= 0 else 0
            best, r = 0, int(ro[t])
            for k in range(1, a + 1):
                if cost.pass_ms(r, 0, k, k) / (k + 1) < cost.pass_ms(r, 0, best, best) / (best + 1):
                    best = k
            ev.append((t, 0, best, best, best + 1))
            t += best + 1
    return ev


def draft_model(cost: Cost, plain_ms: float, K: int, rate: float, alpha: float) -> float:
    """tok/s of a draft model whose every token is accepted with probability alpha (independent), K drafts per pass."""
    p = np.array([alpha ** i * (1 - alpha) for i in range(K)] + [alpha ** K])
    cbar = float(cost.t[:, K].mean())
    t = K * 1e3 / rate + cbar + cost.snapshot()
    t += sum(p[i] * (cost.state if cost.scn == "A" else (i + 1) * cost.state) for i in range(K))
    return float((p * (np.arange(K + 1) + 1)).sum() / t * 1e3)


def break_even(cost: Cost, plain_ms: float, K: int, rate: float) -> float | None:
    if draft_model(cost, plain_ms, K, rate, 1.0) <= 1e3 / plain_ms:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if draft_model(cost, plain_ms, K, rate, mid) < 1e3 / plain_ms else (lo, mid)
    return hi


def main() -> int:
    global CAL_EXCESS
    seqs = acc.load(sys.argv[1] if len(sys.argv) > 1 else acc.TOKENIZER)
    z = np.load(HERE.parent / "route" / "routes10.npz")
    idx, seq, part, token = z["idx"], z["seq"], z["part"], z["token"]
    assert [str(n) for n in z["names"]] == [sq["name"] for sq in seqs]
    assert np.array_equal(token, np.concatenate([sq["ids"] for sq in seqs])), "routes10.npz is not seqs10.json's tokens"
    summ = json.loads((HERE.parent / "route" / "summary10.json").read_text())
    const, K = summ["engine_constants"], qdm.KAT
    L, E = K["L"], K["E"]
    assert const["expert_bytes"] == K["raw"]
    rows = np.flatnonzero(part == 2)
    gro = np.full(len(part), -1, np.int64)
    gro[rows] = np.arange(len(rows))
    off = np.concatenate([[0], np.cumsum([len(sq["ids"]) for sq in seqs])])
    row_of = [gro[off[i]:off[i + 1]] for i in range(len(seqs))]

    cal_30b_fit, r_res = qdm.calibrate()
    res30 = cal_30b_fit["resident_ms"]
    cal = calibrate_30b(res30)
    CAL_EXCESS = cal["excess_factor"]

    # ---- cache replays ----
    snaps = {}
    for n in (BLOCKS, BLOCKS - int(DRAFT_GPU_MIB * MIB // K["raw"])):
        a = adaptive_snap(idx, rows, E, n, const["margin"], const["half_life"])
        a["counts"] = window_counts(idx, rows, a["snap"], seq)
        del a["snap"]
        snaps[n] = a
        print(f"replay {n} blocks: hit {a['hits'].sum() / (len(rows) * L * 8):.4f}", flush=True)
    n_gpu_draft = min(snaps)
    base = snaps[BLOCKS]
    calls = [idx[li, t:t + 1].astype(np.int32) for t in rows.tolist() for li in range(L)]
    ref = mrs.adaptive(calls, L, E, mrs.last_layers(L, E, BLOCKS), BLOCKS, const["margin"], const["half_life"], per_token=True)["per_token"]
    assert np.array_equal(ref["hits"], base["hits"]) and np.array_equal(ref["uploads"], base["uploads"]) and np.array_equal(ref["n1"], base["n1"])
    hit = float(base["hits"].sum() / (len(rows) * L * 8))
    assert abs(hit - summ["6_decode_only"]["sizes"][str(BLOCKS)]["adaptive"]["session"]["hit_rate"]) < 1e-12

    def cost(scn: str, n: int = BLOCKS, **kw) -> Cost:  # noqa: ANN003
        return Cost(cal, r_res, snaps[n]["counts"], snaps[n]["n1"].astype(float), scn, **kw)
    costs = {s: cost(s) for s in "ABC"}
    plain = costs["A"].plain_ms
    ref_ms = qdm.t_cpu_split(costs["A"].res, L * 8 * K["raw"], hit, float(base["n1"].mean()), qdm.C_NE1_MS(8, K["H"]))["ms"]
    assert abs(plain - ref_ms) < 1e-6 and all(abs(c.plain_ms - plain) < 1e-9 for c in costs.values())

    # ---- part 2: the R-row table ----
    c = base["counts"]
    same_run = np.zeros((len(rows), JMAX), bool)   # rows t .. t+j are output rows of one generated run
    for j in range(JMAX):
        ok = rows + j < len(part)
        ok[ok] = (part[rows[ok] + j] == 2) & (seq[rows[ok] + j] == seq[rows[ok]])
        same_run[:, j] = ok if j == 0 else ok & same_run[:, j - 1]
    table = {}
    for R in ROW_TABLE:
        j, m = R - 1, same_run[:, R - 1]
        d = c["dm"][m, j] + c["dh"][m, j]
        row = {"windows": int(m.sum()), "picks": R * L * 8, "distinct_experts": round(float(d.mean()), 1),
               "distinct_per_layer": round(float(d.mean()) / L, 2), "picks_per_distinct": round(R * L * 8 / float(d.mean()), 3),
               "distinct_not_resident": round(float(c["dm"][m, j].mean()), 1),
               "resident_share_of_distinct": round(float(c["dh"][m, j].sum() / d.sum()), 4),
               "resident_share_of_picks": round(float(c["ph"][m, j].sum() / (c["ph"][m, j] + c["pm"][m, j]).sum()), 4)}
        for s, cs in costs.items():
            t = float(cs.t[m, j].mean())
            row[s] = {"pass_ms": round(t, 1), "plain_tokens_of_time": round(t / plain, 2), "tok_s_if_all_accepted": round(R / t * 1e3, 1),
                      "gain_if_all_accepted": round(R * plain / t, 2), "accepted_rows_to_break_even": round(t / plain, 2)}
        table[str(R)] = row

    # ---- part 3a: copy-from-context, simulated on the real sequences ----
    def gain(c_: Cost, evs: list) -> dict:
        r = run_time(c_, seqs, evs, row_of)
        return {"tok_s": round(r["tok_s"], 2), "gain": round(r["tok_s"] * c_.plain_ms / 1e3, 4), "per_task_tok_s": r["per_task_tok_s"]}
    plain_evs = [acc.simulate(sq, None) for sq in seqs]
    plain_run = {s: gain(cs, plain_evs) for s, cs in costs.items()}
    assert all(abs(v["gain"] - 1) < 1e-4 for v in plain_run.values())
    copy_rows, evs_of = {}, {}
    for label, src, n, Kd, tag in acc.configs():
        evs_of[label] = [acc.simulate(sq, src, n, Kd, kfun=acc.kfun_of(tag)) for sq in seqs]
        copy_rows[label] = {s: {k: v for k, v in gain(cs, evs_of[label]).items() if k != "per_task_tok_s"} for s, cs in costs.items()}
    best = {s: max(copy_rows, key=lambda lb, s=s: copy_rows[lb][s]["tok_s"]) for s in costs}
    acc_stats = json.loads((HERE / "spec_accept.json").read_text())["a_copy_from_context"]["rows"]
    best_detail = {s: {"config": best[s], **gain(costs[s], evs_of[best[s]]),
                       "acceptance": {k: acc_stats[best[s]][k] for k in ("share_of_output_from_accepted_drafts", "mean_accepted_per_attempt",
                                                                         "attempts_per_output_token", "attempts_with_none_accepted")}} for s in costs}
    oracle = {s: {k: v for k, v in gain(cs, [oracle_events(cs, sq, ro, plain) for sq, ro in zip(seqs, row_of, strict=True)]).items()
                  if k != "per_task_tok_s"} for s, cs in costs.items()}

    # ---- part 3c: forced-token fast-forward, alone and under the best copy configuration ----
    forced_evs = [acc.simulate(sq, None, forced=True) for sq in seqs]
    forced = {s: gain(cs, forced_evs) for s, cs in costs.items()}
    both = {}
    for s, cs in costs.items():
        label = best[s]
        _, src, n, Kd, tag = next(x for x in acc.configs() if x[0] == label)
        both[s] = {"config": label + " + forced", **{k: v for k, v in gain(cs, [acc.simulate(sq, src, n, Kd, forced=True, kfun=acc.kfun_of(tag)) for sq in seqs]).items()
                                                      if k != "per_task_tok_s"}}

    # ---- part 3b: a draft model ----
    def curve(cs: Cost) -> dict:
        out = {}
        for Kd in DRAFT_KS:
            o = {}
            for rate in DRAFT_RATES:
                be = break_even(cs, plain, Kd, rate)
                o["free" if rate == float("inf") else f"{rate:g}_tok_s"] = {
                    "break_even_acceptance_per_token": None if be is None else round(be, 3),
                    "break_even_mean_accepted_per_pass": None if be is None else round(sum(be ** i for i in range(1, Kd + 1)), 2),
                    "tok_s_at_acceptance": {f"{al:g}": round(draft_model(cs, plain, Kd, rate, al), 1) for al in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)}}
            out[str(Kd)] = o
        return out
    draft = {"host_or_cpu_draft_cache_1069": {s: curve(cs) for s, cs in costs.items()},
             f"gpu_draft_cache_{n_gpu_draft}": {s: curve(cost(s, n_gpu_draft)) for s in costs}}

    # ---- sensitivity ----
    def three(cs: Cost, scn: str) -> dict:
        label = best[scn]
        r = {"plain_tok_s": round(1e3 / cs.plain_ms, 2), "copy_best_config_gain": round(run_time(cs, seqs, evs_of[label], row_of)["tok_s"] * cs.plain_ms / 1e3, 4),
             "forced_gain": round(run_time(cs, seqs, forced_evs, row_of)["tok_s"] * cs.plain_ms / 1e3, 4)}
        g = {lb: run_time(cs, seqs, evs_of[lb], row_of)["tok_s"] for lb in copy_rows}
        lb = max(g, key=g.get)
        r["copy_reoptimised"] = {"config": lb, "gain": round(g[lb] * cs.plain_ms / 1e3, 4)}
        be = break_even(cs, cs.plain_ms, 8, 200.0)
        r["draft_K8_200_tok_s_break_even"] = None if be is None else round(be, 3)
        return r
    sens = {}
    for s in ("A", "B"):
        sens[s] = {
            "central": three(costs[s], s),
            "r_cpu_14.09": three(cost(s, r_cpu=14.09), s), "r_cpu_20.0": three(cost(s, r_cpu=20.0), s),
            "resident_per_further_row_x0.5": three(cost(s, res_row_mult=0.5), s), "resident_per_further_row_x2": three(cost(s, res_row_mult=2.0), s),
            "cpu_further_expert_row_x2": three(cost(s, c_row_mult=2.0), s),
            "rejected_rows_share_no_expert": three(cost(s, lonely_rejects=True), s),
            "rollback_reruns_the_accepted_rows": three(cost(s, rollback="rerun"), s),
        }
    sens["C"] = {"central": three(costs["C"], "C")}

    out = {
        "what": "KAT-Coder-V2.5-Dev, native engine not built: predicted cost of a verify pass and tok/s of three speculation levers",
        "labels": "calc from q35_decode_model.py's rates on routing measured in ../route/routes10.npz unless a field says measured (file) or estimate; "
                  "scenario A calc (ideal batched kernels), B estimate (the 30B's built class carried over), C estimate (B x the 30B's unexplained real-traffic excess)",
        "configuration": {"blocks": BLOCKS, "head": HEAD, "experts": 8, "context": K["ctx"], "decode_rows": int(len(rows)), "tasks": len(seqs)},
        "check_one_row": {"plain_ms": round(plain, 3), "plain_tok_s": round(1e3 / plain, 2), "q35_decode_model_t_cpu_split_ms": round(ref_ms, 3),
                          "adaptive_hit": round(hit, 4), "adaptive_replay_equals_moe_route_stats": True,
                          "per_task_tok_s": plain_run["A"]["per_task_tok_s"],
                          "label": "calc: R = 1 of every scenario is the decode model's plain token (asserted to 1e-6 ms)"},
        "calibration_30b_multi_row": cal,
        "pass_terms_ms": {s: {k: round(v, 4) for k, v in cs.terms.items()} | {"snapshot_ms": round(cs.snapshot(), 3)} for s, cs in costs.items()},
        "pass_terms_label": "A: per further row = macs_row / gpu_macs + one state read and write; B: per further row = the 30B's measured share of the "
                            "one-row resident time + the state; rollback A = one state sweep on a partial acceptance, B and C = one state copy per "
                            "drafted pass + one state read and write per accepted row on a partial acceptance (62.8 MiB state [calc, FIXES G436])",
        "pass_by_rows": {"label": "windows of R consecutive output rows inside one generated run; distinct counts measured, ms calc / estimate",
                         "rows": table},
        "copy_from_context": {"plain": plain_run, "rows": copy_rows, "best": best_detail, "oracle_bound": oracle,
                              "label": "simulated pass by pass on the 10 real sequences with each pass's own rows; draft lookup itself priced at 0 [estimate]"},
        "forced_tokens": {"alone": forced, "with_best_copy": both,
                          "label": "forced share is an estimate (spec_accept.json b_forced_tokens); a forced run of f tokens and the next decode are one pass "
                                   "of f + 1 rows, no rollback"},
        "draft_model": {"label": "calc: acceptance independent per token (geometric runs); mean pass cost over every decode position; draft cost K / rate; "
                                 "a draft model on the CPU is bound near 40 tok/s for a 0.8B at 4.5 bits (450 MB per token at 17.37 GB/s) [calc]; on the GPU it "
                                 f"takes about {DRAFT_GPU_MIB:g} MiB [estimate] = {BLOCKS - n_gpu_draft} cache blocks, so its passes are priced on a {n_gpu_draft}-block cache "
                                 "while plain decode keeps 1,069; acceptance itself is not measurable offline",
                        "curves": draft},
        "sensitivity": sens,
    }
    (HERE / "spec_model.json").write_text(json.dumps(out, indent=1) + "\n")
    brief = {"check": out["check_one_row"], "cal": {k: cal[k] for k in ("fit_non_cpu_ms", "row_share", "fixed_share", "cpu_expert_check", "cpu_factor",
                                                                    "real_pass_over_plain", "real_excess_over_synthetic", "excess_factor")},
             "terms": out["pass_terms_ms"], "table": table, "best": best_detail, "oracle": oracle, "forced": forced, "both": both, "sens": sens}
    print(json.dumps(brief, indent=1))
    for kind, cv in draft.items():
        for s in cv:
            for Kd in cv[s]:
                print(kind, s, "K", Kd, {r: (v["break_even_acceptance_per_token"], v["break_even_mean_accepted_per_pass"]) for r, v in cv[s][Kd].items()})
    for lb in copy_rows:
        print(f"{lb:22s}", " ".join(f"{s} {copy_rows[lb][s]['tok_s']:6.2f} x{copy_rows[lb][s]['gain']:.3f}" for s in costs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
