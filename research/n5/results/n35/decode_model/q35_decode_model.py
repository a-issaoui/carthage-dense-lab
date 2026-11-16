#!/usr/bin/env python3
"""N35 KAT decode model (G490's follow-up): a per-token time model of a native Carthage engine on KAT-Coder-V2.5-Dev
(qwen3_5_moe: 40 layers x 256 experts, top-8), from the measured routing, before any native code. CPU only, numpy.

    python3 -B research/n5/results/n35/decode_model/q35_decode_model.py     -> decode_model.json beside this file

Model (per decoded token, milliseconds):
  resident  bytes the GPU reads every token (mixers, attention, shared experts, routers, head, state, KV) / R_res
  experts   (b) the engine's path (native/engine_moe.cu HG1 + NE1): missed experts computed on the CPU from host RAM
                at R_cpu while the GPU computes the resident ones (the longer of the two), + c_ne1 per layer with a
                resident block; cache uploads run on the copy stream beside it
            (a) every missed expert copied host -> GPU at R_pcie, then all routed experts read on the GPU
            (c) the split a next-use oracle with a per-token upload budget U reaches (U chosen by the model)
Reused, not copied: tools/carthage_cost/moe.py (RATES, expert_raw_bytes, decode_token, seconds), tools/moe_route_stats.py
(adaptive: the engine's policy), route/q35_route_stats.py (lru, belady). New here: the budgeted next-use replay.
Every figure in the output is labelled measured (with its file) / calc / estimate.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
import moe_route_stats as mrs  # noqa: E402
from tools.carthage_cost import moe  # noqa: E402

_spec = importlib.util.spec_from_file_location("q35_route_stats", HERE.parent / "route" / "q35_route_stats.py")
qrs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qrs)

MIB, MB = 1 << 20, 1e6
BIG = 1 << 40

# ---- rates -----------------------------------------------------------------------------------------------------
R_CPU = moe.rate("dram_gbs")    # 17.37 GB/s [measured, 30B: 962.6 MB in 55.4 ms, results/n32/qa via moe.py RATES]
R_VRAM = moe.rate("vram_gbs")   # 159.9 GB/s [calc: 85% of the measured 188.1 ceiling, moe.py RATES]
R_PCIE = moe.rate("pcie_gbs")   # 6.32 GB/s [measured, 30B expert stream, results/n32/qa via moe.py RATES]
GPU_MACS = moe.rate("gpu_macs")  # 1.75e12 [measured fit, one model, moe.py RATES]
# one layer with a resident block: NE1's 6 launches + 1 event sync (moe.py decode_token) + its k x H fp32 outputs D2H
C_NE1_MS = lambda k, H: (6 * moe.rate("launch_us") + moe.rate("sync_us")) * 1e-3 + k * H * 4 / (R_PCIE * 1e9) * 1e3  # noqa: E731

# ---- the 30B (calibration) -------------------------------------------------------------------------------------
B30 = {
    "shape": {"layers": 48, "k": 8, "H": 2048, "E": 128, "raw": moe.expert_raw_bytes(2048, 768, 128, False)},
    "resident_mb": 788.8,         # [measured] results/n32/qa/s1_bench.json weights_mb (non-expert weights on the GPU)
    "cpu_expert_ms": 55.4,        # [measured] moe.py RATES comment (results/n32/qa, CARTHAGE_MOE_PROF)
    "points": [  # (name, hit, layers with a resident block, measured ms/token, source)
        ("all-CPU, n32g", 0.0, 0, 61.7, "results/n32/qg/queue.log"),
        ("all-CPU, n32b", 0.0, 0, 61.5, "results/n32/qb/queue.log"),
        ("static last layers 716 blocks, hit 11.5%", 0.115, 6, 56.1, "results/n32/qg/queue.log; hit: FIXES G359"),
        ("static last layers 793 blocks, hit 12.9%", 0.129, 7, 55.9, "results/n32/qb/queue.log; hit: FIXES G354"),
        ("trace placement 793 blocks, hit 19.7% (layers with a block not recorded: 7..48)", 0.197, 48, 51.4,
         "results/n32/qb/queue.log; hit: FIXES G359"),
        ("adaptive 716 blocks, hit 45.3%", 0.453, 48, 39.7, "results/n32/qg/queue.log; hit: FIXES G359"),
    ],
    "fit_point_ms": 61.7,
}

# ---- KAT geometry ----------------------------------------------------------------------------------------------
KAT = {
    "L": 40, "E": 256, "k": 8, "H": 2048, "I": 512,
    # the 30B's stored expert layout (W4 group 128, fp16 scales and offsets): 3 x 524,288 + 49,152 + 49,152 [calc]
    "raw": moe.expert_raw_bytes(2048, 512, 128, False),
    "resident_mib": {"w8_head": 1263.8, "w4_head": 1021.0},  # [calc, plans/2026-11-16_q36_kat_engine_family.md:66-67]
    "blocks": {"w8_head": 917, "w4_head": 1069},              # [calc, same lines]
    "state_mib": 62.8,            # [calc, FIXES G436] fp32 DeltaNet state, read and written every token
    "kv_bytes_per_pos": 10 * 2 * 2 * 256 * 2,  # [calc] 10 attention layers x (K, V) x 2 KV heads x 256 x fp16
    "ctx": 4096,                  # [estimate] decode context of the central row (E2E-2 turns: prefix 1,238 + turns)
    # per-row multiply-accumulates of the resident part: 30 DeltaNet layers x 35.8 M (FIXES G430), head 248,320 x 2,048,
    # shared experts 40 x 3 x 2,048 x 512, routers 40 x 256 x 2,048 [calc]; attention left out (short context)
    "macs_row": 30 * 35.8e6 + 248320 * 2048 + 40 * 3 * 2048 * 512 + 40 * 256 * 2048,
}
LLAMA_KAT = 18.92   # tok/s [measured, queue n34a, results/n34/qa, FIXES G443]
LLAMA_30B = 13.37   # tok/s [measured, same build, FIXES G443]
SERVED = (0.89, 0.94)  # [measured, 30B] served / bare decode: 22.5 (results/n32/qw) and 23.7 (n32h, FIXES G360) over 25.2
C_ROW_US_30B = (149.4 - 63.2) / 15 / 384 * 1e3  # [measured, FIXES G385: cpuexp 384 experts, 16 vs 1 rows] us per extra expert-row


def tok_s(ms: float) -> float:
    return 1e3 / ms


# ---- the time model --------------------------------------------------------------------------------------------
def t_cpu_split(res_ms: float, routed_b: float, hit: float, n1: float, c_ne1: float, r_cpu: float = R_CPU,
                upload_b: float = 0.0, contention: bool = False) -> dict:
    """(b): misses on the CPU, hits on the GPU beside them; uploads on the copy stream (contention: their host reads
    are charged to the CPU experts' bandwidth too)."""
    cpu = (1 - hit) * routed_b / (r_cpu * 1e9) * 1e3
    gpu = hit * routed_b / (R_VRAM * 1e9) * 1e3
    up_host = upload_b / (r_cpu * 1e9) * 1e3 if contention else 0.0
    serial = res_ms + max(cpu + up_host, gpu) + n1 * c_ne1
    stream = upload_b / (R_PCIE * 1e9) * 1e3
    return {"resident_ms": res_ms, "cpu_expert_ms": cpu + up_host, "gpu_expert_ms": gpu, "ne1_ms": n1 * c_ne1,
            "upload_stream_ms": stream, "ms": max(serial, stream), "bound": "pcie stream" if stream > serial else "serial path"}


def t_copy(res_ms: float, routed_b: float, hit: float, layers: int) -> dict:
    """(a): every miss copied over PCIe before its layer can run, then all routed experts read on the GPU."""
    copy = (1 - hit) * routed_b / (R_PCIE * 1e9) * 1e3
    gpu = routed_b / (R_VRAM * 1e9) * 1e3
    launch = layers * 6 * moe.rate("launch_us") * 1e-3
    return {"resident_ms": res_ms, "pcie_copy_ms": copy, "gpu_expert_ms": gpu, "launch_ms": launch, "ms": res_ms + copy + gpu + launch}


def calibrate() -> dict:
    s = B30["shape"]
    routed = s["layers"] * s["k"] * s["raw"]
    c = C_NE1_MS(s["k"], s["H"])
    res_ms = B30["fit_point_ms"] - routed / (R_CPU * 1e9) * 1e3          # the one fitted figure: the all-CPU remainder
    r_res = B30["resident_mb"] * MB / (res_ms * 1e-3) / 1e9             # GB/s, launches and syncs inside it
    rows = []
    for name, hit, n1, meas, src in B30["points"]:
        pred = t_cpu_split(res_ms, routed, hit, n1, c)["ms"]
        repo = moe.seconds(moe.decode_token(s, hit, n1), fixed=True) * 1e3
        rows.append({"point": name, "hit": hit, "ne1_layers": n1, "measured_ms": meas, "measured_tok_s": round(tok_s(meas), 2),
                     "predicted_ms": round(pred, 2), "predicted_tok_s": round(tok_s(pred), 2), "miss_pct": round((pred / meas - 1) * 100, 2),
                     "moe_py_ms": round(repo, 2), "moe_py_miss_pct": round((repo / meas - 1) * 100, 2), "source": src})
    worst = max(abs(r["miss_pct"]) for r in rows)
    return {
        "what": "this model on Qwen3-Coder-30B-A3B: R_cpu is the profiled CPU-expert rate, the resident rate is fitted on the "
                "n32g all-CPU token (one figure), the hybrid points are predicted from their measured hit rates",
        "routed_bytes_per_token": routed, "routed_label": "calc (48 x 8 x 2,506,752 B; equals the 962.6 MB of FIXES G430)",
        "r_cpu_gbs": R_CPU, "resident_ms": round(res_ms, 3), "resident_label": "calc from measured: 61.7 ms - 962.6 MB / 17.37 GB/s",
        "r_res_gbs": round(r_res, 1), "r_res_share_of_188.1_ceiling": round(r_res / 188.1, 3),
        "r_res_label": "calc from measured: 788.8 MB of resident weights over that remainder (launches, syncs, small copies inside)",
        "c_ne1_ms": round(c, 4), "c_ne1_label": "estimate (moe.py's launch and sync costs, not fitted)",
        "points": rows, "worst_abs_miss_pct": worst, "within_15pct": worst <= 15.0,
        "limits": "all six points are bare runs of 128-512 tokens at short context on one model and one expert shape; the "
                  "all-CPU points fix two of the three parameters, so the test is the four hybrid points; no served run "
                  "records its hit rate (FIXES G366 b), so the served rate (22.5-23.7 tok/s) cannot be predicted: only its "
                  "ratio to the bare 25.2 is used",
    }, r_res


# ---- replays ---------------------------------------------------------------------------------------------------
def blocks_of(idx: np.ndarray, k: int, E: int) -> np.ndarray:
    L, T, _ = idx.shape
    return (np.arange(L, dtype=np.int64)[:, None, None] * E + idx[:, :, :k]).transpose(1, 0, 2).reshape(T, L * k)


def next_use_tokens(block: np.ndarray, nb: int) -> np.ndarray:
    """[T, A]: the token at which each access's block is next used (BIG: never)."""
    last = np.full(nb, BIG, dtype=np.int64)
    nxt = np.empty(block.shape, dtype=np.int64)
    for t in range(len(block) - 1, -1, -1):
        nxt[t] = last[block[t]]
        last[block[t]] = t
    return nxt


def nextuse_budget(block: np.ndarray, nxt: np.ndarray, nb: int, n: int, budget: int, horizon: int | None = None) -> tuple:
    """A cache of n blocks where a miss is computed on the CPU (no demand load) and, after each token, at most `budget`
    of its missed blocks replace the residents used farthest in the future, soonest next use first, only when that is
    sooner than the victim's. horizon: next uses beyond that many tokens are unknown (such residents go first, least
    recently used first; such misses are not loaded). Returns hits and uploads per token."""
    res = np.zeros(nb, dtype=bool)
    nu = np.full(nb, BIG, dtype=np.int64)
    lastuse = np.zeros(nb, dtype=np.int64)
    hits, ups, count = np.zeros(len(block), np.int32), np.zeros(len(block), np.int32), 0
    for t in range(len(block)):
        ids, nx = block[t], nxt[t]
        r = res[ids]
        hits[t] = r.sum()
        nu[ids], lastuse[ids] = nx, t
        c, cn = ids[~r], nx[~r]
        order = np.argsort(cn, kind="stable")[:budget]
        if horizon is None:
            key = np.where(res, nu, -1)
        else:
            key = np.where(res, np.where(nu <= t + horizon, nu, BIG + (t - lastuse)), -1)
        for j in order.tolist():
            if cn[j] >= BIG or (horizon is not None and cn[j] > t + horizon):
                break
            if count < n:
                count += 1
            else:
                v = int(np.argmax(key))
                if cn[j] >= key[v]:
                    break
                res[v], key[v] = False, -1
            res[c[j]], key[c[j]] = True, cn[j]
            ups[t] += 1
    return hits, ups


def distinct_in_window(block: np.ndarray, ok: np.ndarray, K: int, samples: int = 400) -> float:
    """Mean distinct blocks over K consecutive tokens (windows inside ok, evenly spaced)."""
    starts = [t for t in range(0, len(block) - K + 1) if ok[t:t + K].all()]
    starts = starts[:: max(1, len(starts) // samples)]
    return float(np.mean([np.unique(block[t:t + K]).size for t in starts]))


def main() -> int:
    cal, r_res = calibrate()
    z = np.load(HERE.parent / "route" / "routes.npz")
    idx, seq, part = z["idx"], z["seq"], z["part"]
    L, T, _ = idx.shape
    E, H = KAT["E"], KAT["H"]
    nb = L * E
    out_tok = part == 2
    # a window of output tokens is inside one sequence and one generated run
    summ = json.loads((HERE.parent / "route" / "summary.json").read_text())

    sizes = (512, 917, 1069, 2048)
    budgets = (2, 4, 8, 16, 32, 64, 320)
    hitrows: dict = {}
    for k in (8, 7):
        block = blocks_of(idx, k, E)
        nxt = next_use_tokens(block, nb)
        per = L * k
        calls = [idx[li, t:t + 1, :k].astype(np.int32) for t in range(T) for li in range(L)]
        for n in sizes:
            row: dict = {}
            for pol, fn in (("lru_demand", qrs.lru), ("belady_demand", qrs.belady)):
                h = fn(block, n)
                row[pol] = {"hit_output": float(h[out_tok].sum() / (out_tok.sum() * per)), "hit_all": float(h.sum() / (T * per)),
                            "loads_per_token_output": float(per - h[out_tok].mean())}
            a = mrs.adaptive(calls, L, E, mrs.last_layers(L, E, n), n, 3, 128, per_token=True)
            pt = a["per_token"]
            row["adaptive_m3"] = {"hit_output": float(pt["hits"][out_tok].sum() / pt["picks"][out_tok].sum()), "hit_all": a["hit_share"],
                                  "uploads_per_token_output": float(pt["uploads"][out_tok].mean()), "ne1_layers": float(pt["n1"][out_tok].mean())}
            row["nextuse_budget"] = {}
            for u in budgets:
                h, up = nextuse_budget(block, nxt, nb, n, u)
                row["nextuse_budget"][str(u)] = {"hit_output": float(h[out_tok].sum() / (out_tok.sum() * per)),
                                                 "uploads_per_token_output": float(up[out_tok].mean())}
            hitrows[f"k{k}_n{n}"] = row
            print(f"k{k} n{n}", {p: round(v["hit_output"], 4) for p, v in row.items() if "hit_output" in v},
                  {u: round(v["hit_output"], 3) for u, v in row["nextuse_budget"].items()}, flush=True)
        if k == 8:
            a1 = mrs.adaptive(calls, L, E, mrs.last_layers(L, E, 1069), 1069, 1, 128)
            horizon = {}
            for w in (4, 16, 64, 256, 1024):
                h, up = nextuse_budget(block, nxt, nb, 1069, 16, w)
                horizon[str(w)] = {"hit_output": float(h[out_tok].sum() / (out_tok.sum() * per)), "uploads_per_token_output": float(up[out_tok].mean())}
            same = (seq[1:] == seq[:-1]) & out_tok[1:] & out_tok[:-1]
            ok = np.concatenate([[False], same])  # token t is a generated token right after another of the same run
            union = {str(K): distinct_in_window(block, ok, K) for K in (1, 2, 4, 8, 16, 32)}
    checks = {
        "lru_1069_output_vs_summary": [hitrows["k8_n1069"]["lru_demand"]["hit_output"], summ["2_cache"]["1069"]["lru"]["session"]["output"]["hit_rate"]],
        "belady_1069_output_vs_summary": [hitrows["k8_n1069"]["belady_demand"]["hit_output"], summ["2_cache"]["1069"]["belady"]["session"]["output"]["hit_rate"]],
        "adaptive_margin1_1069_all_vs_summary": [a1["hit_share"], summ["2_engine_adaptive_session"]["1069"]["hit_share"]],
    }
    for name, (mine, theirs) in checks.items():
        assert abs(mine - theirs) < 1e-9, (name, mine, theirs)

    # ---- KAT per-token model ----
    c_ne1 = C_NE1_MS(8, H)

    def resident(head: str, ctx: int = KAT["ctx"]) -> dict:
        b = {"weights": KAT["resident_mib"][head] * MIB, "state_read_write": 2 * KAT["state_mib"] * MIB, "kv_read": ctx * KAT["kv_bytes_per_pos"]}
        return {"bytes": b, "total_bytes": sum(b.values()), "ms": sum(b.values()) / (r_res * 1e9) * 1e3}

    def predict(n: int, k: int, head: str, dh: float = 0.0, r_cpu: float = R_CPU, ctx: int = KAT["ctx"]) -> dict:
        row, res = hitrows[f"k{k}_n{n}"], resident(head, ctx)
        routed = L * k * KAT["raw"]
        o: dict = {"resident_ms": round(res["ms"], 2), "routed_mb": round(routed / MB, 1)}

        def put(name: str, hit: float, d: dict, **extra) -> None:  # noqa: ANN003
            o[name] = {"hit": round(hit, 4), **{kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in d.items()},
                       "tok_s": round(tok_s(d["ms"]), 1), **extra}
        for pol in ("lru_demand", "belady_demand"):
            hit = min(1.0, max(0.0, row[pol]["hit_output"] + dh))
            put(f"a_copy_{pol}", hit, t_copy(res["ms"], routed, hit, L))
            # (b) with this policy's cache state: every miss is also uploaded behind the CPU compute
            up = (1 - hit) * routed
            put(f"b_cpu_{pol}_state", hit, t_cpu_split(res["ms"], routed, hit, L, c_ne1, r_cpu, up, contention=True))
        ad = row["adaptive_m3"]
        hit = min(1.0, max(0.0, ad["hit_output"] + dh))
        put("b_cpu_adaptive", hit, t_cpu_split(res["ms"], routed, hit, ad["ne1_layers"], c_ne1, r_cpu, ad["uploads_per_token_output"] * KAT["raw"]),
            uploads_per_token=round(ad["uploads_per_token_output"], 2))
        put("b_cpu_all", 0.0, t_cpu_split(res["ms"], routed, 0.0, 0, c_ne1, r_cpu))
        for cont in (False, True):
            best = None
            for u, v in row["nextuse_budget"].items():
                h2 = min(1.0, max(0.0, v["hit_output"] + dh))
                d = t_cpu_split(res["ms"], routed, h2, L, c_ne1, r_cpu, v["uploads_per_token_output"] * KAT["raw"], contention=cont)
                if best is None or d["ms"] < best[2]["ms"]:
                    best = (u, h2, d, v["uploads_per_token_output"])
            put("c_split_nextuse" + ("_contended" if cont else ""), best[1], best[2], budget=int(best[0]), uploads_per_token=round(best[3], 2))
        return o

    central = {"w4_head_1069": predict(1069, 8, "w4_head"), "w8_head_917": predict(917, 8, "w8_head")}
    sens = {}
    for n in (512, 1069, 2048):
        for k in (8, 7):
            for dh in (-0.05, 0.0, 0.05):
                p = predict(n, k, "w4_head", dh)
                sens[f"n{n}_k{k}_hit{dh:+.2f}"] = {name: p[name]["tok_s"] for name in
                                                   ("a_copy_lru_demand", "a_copy_belady_demand", "b_cpu_adaptive", "c_split_nextuse", "c_split_nextuse_contended")}
    other = {
        "r_cpu_14.09 (DeepSeek-V2-Lite's rate, FIXES G362)": predict(1069, 8, "w4_head", r_cpu=14.09)["b_cpu_adaptive"]["tok_s"],
        "r_cpu_15.2 (17.37 scaled by llama.cpp's 30B -> KAT expert-rate change, estimate)": predict(1069, 8, "w4_head", r_cpu=15.2)["b_cpu_adaptive"]["tok_s"],
        "r_cpu_20.0 (host bandwidth 18.7-21.2, FIXES G326)": predict(1069, 8, "w4_head", r_cpu=20.0)["b_cpu_adaptive"]["tok_s"],
        "ctx_24576": predict(1069, 8, "w4_head", ctx=24576)["b_cpu_adaptive"]["tok_s"],
        "ctx_1024": predict(1069, 8, "w4_head", ctx=1024)["b_cpu_adaptive"]["tok_s"],
    }
    # resident rate +-30% (new kernels: DeltaNet, D = 256 attention on the generic path)
    base = central["w4_head_1069"]["b_cpu_adaptive"]
    for f in (0.7, 1.3):
        ms = base["ms"] - base["resident_ms"] + base["resident_ms"] / f
        other[f"resident_rate_x{f}"] = round(tok_s(ms), 1)

    # ---- levers ----
    b = base
    t1 = b["ms"]
    lever = {"base": {"what": "option (b), adaptive policy, 1,069 blocks, W4 head, 8 experts", "ms": t1, "tok_s": b["tok_s"]}}
    c0, c1 = central["w4_head_1069"]["c_split_nextuse"], central["w4_head_1069"]["c_split_nextuse_contended"]
    lever["next_use_eviction"] = {
        "tok_s_bound": [c1["tok_s"], c0["tok_s"]], "gain_bound": [round(t1 / c1["ms"], 3), round(t1 / c0["ms"], 3)],
        "by_lookahead_tokens_budget16": {w: {**v, "tok_s": round(tok_s(t_cpu_split(b["resident_ms"], L * 8 * KAT["raw"], v["hit_output"], L, c_ne1,
                                                                                 upload_b=v["uploads_per_token_output"] * KAT["raw"], contention=True)["ms"]), 1)}
                                         for w, v in horizon.items()},
        "label": "calc; assumes KAT's own routing of future tokens is known that far ahead. A draft model gives draft tokens, "
                 "not KAT's routing of them (that needs KAT's hidden states layer by layer): the source of the lookahead is an "
                 "open assumption, see assumptions",
    }
    k7 = predict(1069, 7, "w4_head")["b_cpu_adaptive"]
    lever["seven_experts"] = {"tok_s": k7["tok_s"], "gain": round(t1 / k7["ms"], 3), "hit": k7["hit"],
                              "label": "calc: the 8th (lightest) pick dropped, hit rate re-replayed on the 7 kept; tier precision"}
    w8 = central["w8_head_917"]["b_cpu_adaptive"]
    lever["w4_head_vs_w8_head"] = {"tok_s": [w8["tok_s"], b["tok_s"]], "gain": round(w8["ms"] / t1, 3),
                                   "label": "calc: 242.8 MiB fewer resident bytes per token and 152 more blocks"}
    # speculative verify of K rows: expert bytes are read once per distinct block; each further row of a block costs c_row
    c_row_ms = C_ROW_US_30B * 1e-3 * KAT["I"] / 768  # [calc] scaled by the expert's intermediate width
    rho_ms = KAT["macs_row"] / GPU_MACS * 1e3         # [calc] resident GPU work of one more row
    hit = b["hit"]
    spec = {}
    share = 0.462  # [measured, FIXES G460] share of kat_off's output characters in verbatim copies of 24+ characters
    for K, d in union.items():
        K = int(K)
        if K == 1:
            continue
        picks = K * L * 8
        cpu = (1 - hit) * d * KAT["raw"] / (R_CPU * 1e9) * 1e3 + (1 - hit) * (picks - d) * c_row_ms
        t_pass = b["resident_ms"] + (K - 1) * rho_ms + cpu + L * c_ne1
        row = {"distinct_blocks": round(d, 1), "expert_read_saving": round(picks / d, 2), "pass_ms": round(t_pass, 1)}
        for acc in (1.0, 0.5):
            g = acc * K * t1 / t_pass
            row[f"accept_{acc:g}"] = {"gain_on_copy_runs": round(g, 2), "decode_gain_at_46pct_copied": round(1 / ((1 - share) + share / g), 2) if g > 1 else round(1 / ((1 - share) + share / g), 2)}
        spec[str(K)] = row
    lever["speculative_copy_runs"] = {
        "by_rows": spec, "c_row_ms": round(c_row_ms, 5), "rho_ms": round(rho_ms, 3),
        "label": "calc. Assumes: a 2..47-row class that keeps cache hits (FIXES G356 c, not built), the missed share of distinct "
                 "blocks equal to the missed share of picks (optimistic: the hot blocks are the resident ones), drafts free "
                 "(prompt lookup), accept = share of the K rows accepted. llama.cpp's measured batch curve saved 2.0 at 120 rows "
                 "where the union model gave 3.9 (FIXES G460), and the 30B's lookup run was x0.75 (FIXES G374)",
    }

    # ---- verdict ----
    def vs(tps: float) -> dict:
        return {"bare_tok_s": tps, "served_tok_s_estimate": [round(tps * SERVED[0], 1), round(tps * SERVED[1], 1)],
                "over_llama_served": [round(tps * SERVED[0] / LLAMA_KAT, 2), round(tps * SERVED[1] / LLAMA_KAT, 2)]}
    verdict = {name: vs(central["w4_head_1069"][name]["tok_s"]) for name in
               ("b_cpu_all", "a_copy_lru_demand", "a_copy_belady_demand", "b_cpu_adaptive", "c_split_nextuse_contended", "c_split_nextuse")}
    verdict["w8_head_917_b_cpu_adaptive"] = vs(w8["tok_s"])
    terms = {"resident_ms": b["resident_ms"], "cpu_expert_ms": b["cpu_expert_ms"], "ne1_ms": b["ne1_ms"]}
    verdict["token_split_central"] = {**terms, "share": {kk: round(v / t1, 3) for kk, v in terms.items()}}

    out = {
        "what": "KAT-Coder-V2.5-Dev native decode, predicted per token before the engine exists (N35, FIXES G490 / G455)",
        "labels": "every figure: measured (file named) / calc / estimate; tok_s are calc from the rates below unless said",
        "rates": {"r_cpu_gbs": [R_CPU, moe.RATES["dram_gbs"][1]], "r_vram_gbs": [R_VRAM, moe.RATES["vram_gbs"][1]],
                  "r_pcie_gbs": [R_PCIE, moe.RATES["pcie_gbs"][1]], "r_res_gbs": [round(r_res, 1), "calc: fitted on the 30B's all-CPU token (calibration)"],
                  "c_ne1_ms": [round(c_ne1, 4), "estimate: 6 launches x 6 us + 1 sync x 20 us + 64 KB D2H (moe.py)"],
                  "served_over_bare": [list(SERVED), "measured on the 30B: 22.5 (results/n32/qw) and 23.7 (FIXES G360) over 25.2 tok/s (results/n32/qg)"]},
        "calibration_30b": cal,
        "kat": {"expert_bytes": [KAT["raw"], "calc: the 30B's stored layout (W4, group 128, fp16 scales + offsets) at 2048 x 512; the "
                                 "routing study's 1,572,864 B is the weights alone"],
                "routed_mb_per_token": [round(L * 8 * KAT["raw"] / MB, 1), "calc: 320 x expert_bytes (FIXES G430: 534.8)"],
                "blocks": {"value": KAT["blocks"], "label": "calc from the plan, not recomputed: tools/carthage_cost/moe.py needs a .cbin "
                           "header and has no DeltaNet / per-type KV terms yet (FIXES G436). Arithmetic: W8 head 1,263.8 MiB resident + "
                           "480 KV + 63 state + 917 x 1.594 MiB = 3,268 MiB; W4 head frees 242.8 MiB = 152 blocks -> 1,069; the "
                           "~330 MiB left under the 3,600 MiB cap is context + scratch, the scratch share an estimate (G436)"},
                "resident": {h: resident(h) for h in KAT["resident_mib"]},
                "resident_label": "calc: plan's resident MiB + 2 x 62.8 MiB state + KV at the central context, over r_res",
                "ctx_central": [KAT["ctx"], "estimate"]},
        "hit_rates": {"label": "measured on routes.npz (session replay, 9,611 tokens; hit over the 4,447 generated tokens); nextuse_budget is "
                               "an oracle (calc bound)", "rows": hitrows, "checks_against_summary_json": checks,
                      "distinct_blocks_over_K_generated_tokens": union},
        "predictions_central": central,
        "sensitivity_tok_s_w4_head": sens, "sensitivity_other_b_cpu_adaptive_tok_s": other,
        "levers": lever, "verdict_vs_llama_18.92": verdict,
        "llama": {"kat_tok_s": [LLAMA_KAT, "measured, queue n34a (FIXES G443)"], "30b_tok_s": [LLAMA_30B, "measured (FIXES G443)"]},
    }
    (HERE / "decode_model.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"calibration": cal["points"], "central": central, "verdict": verdict, "levers": lever, "other": other}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
