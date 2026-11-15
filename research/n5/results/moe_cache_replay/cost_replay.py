#!/usr/bin/env python3
"""Cost replay of expert-cache policies on decode routing traces (N5 G451): which policy wins on predicted ms per
decoded token once its uploads are charged?

Per decoded token j (one-row calls only, `layers` calls a token), from the policy's replay:
  hits_j     routed picks served by the GPU cache (resident when the call starts)
  n1_j       calls whose layer held >= 1 resident block (the engine launches NE1's kernels only there)
  uploads_j  promotions made by the token's calls (one block H2D each)
  ms_j = moe.seconds(moe.decode_token(s, hits_j / (layers * k), n1_j), fixed=True) + uploads_j * raw / pcie_gbs
The first term is tools/carthage_cost/moe.py as it stands (HG1 path: CPU experts read from DRAM, overlapped with the
resident experts' VRAM reads; launches, syncs, copies, the fixed term). The upload term: engine_moe.cu hg1_flush ->
ne1_apply queues each promotion on the compute stream after the layer's flag release, i.e. after the next layer's
router D2H and before its hg1_ev_ record, which the CPU waits on: serial on the critical path [from the code].

Policies, all starting from a cache full at load (load uploads not charged, as in the engine):
  adaptive  the engine's NE1 rule (moe_route_stats.adaptive, replayed per call here): margin m, half-life h
  lru       global LRU over C blocks (start: the engine's last-layers placement), promote every miss
  lru_pl    per-layer LRU, C // layers each (start: experts 0..c-1 of every layer), promote every miss
  ..._bN    the same with at most N promotions per token (later misses run on the CPU and are not inserted)
    python3 -P cost_replay.py [--blocks 716,823,1021] [--check qg]  > cost.json
"""
import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import moe_route_stats as mrs  # noqa: E402
from tools.carthage_cost import moe as cm  # noqa: E402

N32 = ROOT / "research/n5/results/n32"
# Qwen3-Coder-30B-A3B w4g128: 48 MoE layers x 128 experts, k = 8, offsets kept (2,506,752 B a block = the 962.6 MB a
# token of moe.py's dram_gbs note / 384)
SHAPE = {"layers": 48, "k": 8, "H": 2048, "E": 128, "raw": cm.expert_raw_bytes(2048, 768, 128, symmetric=False)}


def _tokens(n_calls: int, layers: int) -> dict:
    n = -(-n_calls // layers)
    return {"hits": np.zeros(n, np.int64), "uploads": np.zeros(n, np.int64), "n1": np.zeros(n, np.int64),
            "picks": np.zeros(n, np.int64)}


def adaptive_tokens(calls: list, layers: int, experts: int, initial: list, blocks: int, margin: int,
                    half_life: int) -> dict:
    """moe_route_stats.adaptive (the engine's ne1_plan) with per-token counters; its totals must equal adaptive()'s."""
    calls = [c for c in calls if c.shape[0] == 1]
    out = _tokens(len(calls), layers)
    cnt = np.zeros(layers * experts, dtype=np.int64)
    owner = np.full(blocks, -1, dtype=np.int64)
    where = np.full(layers * experts, -1, dtype=np.int64)
    layer_n = np.zeros(layers, dtype=np.int64)
    for b, (layer, e) in enumerate(initial):
        owner[b], where[layer * experts + e] = layer * experts + e, b
        layer_n[layer] += 1
    for i, c in enumerate(calls):
        t, li = i // layers, i % layers
        ids = li * experts + c[0].astype(np.int64)
        res = where[ids] >= 0
        out["hits"][t] += int(res.sum())
        out["picks"][t] += ids.size
        out["n1"][t] += layer_n[li] > 0
        cnt[ids] += 1
        for x in sorted(ids[~res].tolist(), key=lambda x: (-cnt[x], x)) if blocks else ():
            key = np.where(owner >= 0, cnt[np.maximum(owner, 0)], -1)
            v = int(np.argmin(key))
            if cnt[x] - key[v] < margin:
                break
            if owner[v] >= 0:
                where[owner[v]] = -1
                layer_n[owner[v] // experts] -= 1
            owner[v], where[x] = x, v
            layer_n[li] += 1
            out["uploads"][t] += 1
        if (i + 1) % (half_life * layers) == 0:
            cnt >>= 1
    return out


def lru_tokens(calls: list, layers: int, capacity: int, per_layer: bool, initial: list | None = None,
               budget: int | None = None) -> dict:
    """LRU on one-row calls with per-token counters: the call's hits become most recent, then every miss is promoted (an upload) while the token's promotions
    stay under budget (None: no limit); a miss past the budget runs on the CPU and is not inserted."""
    calls = [c for c in calls if c.shape[0] == 1]
    out = _tokens(len(calls), layers)
    cap = capacity // layers if per_layer else capacity
    caches = [OrderedDict() for _ in range(layers if per_layer else 1)]
    layer_n = np.zeros(layers, dtype=np.int64)
    for layer, e in initial or ():
        cache = caches[layer if per_layer else 0]
        if len(cache) < cap:
            cache[(layer, e)] = None
            layer_n[layer] += 1
    for i, c in enumerate(calls):
        t, li = i // layers, i % layers
        cache = caches[li if per_layer else 0]
        row = c[0].tolist()
        out["picks"][t] += len(row)
        out["n1"][t] += layer_n[li] > 0
        out["hits"][t] += sum((li, e) in cache for e in row)
        if cap == 0:
            continue
        for e in row:  # the call's resident picks first: its own promotions never evict them
            if (li, e) in cache:
                cache.move_to_end((li, e))
        for e in row:
            key = (li, e)
            if key not in cache and (budget is None or out["uploads"][t] < budget):
                cache[key] = None
                layer_n[li] += 1
                out["uploads"][t] += 1
                if len(cache) > cap:
                    layer_n[cache.popitem(last=False)[0][0]] -= 1
    return out


def token_ms(tok: dict, s: dict = SHAPE) -> np.ndarray:
    """Predicted ms of each decoded token [calc]: moe.py's HG1 decode token at that token's hit share and NE1 layers,
    plus its uploads at raw / pcie_gbs each, serial."""
    per = s["layers"] * s["k"]
    up_ms = s["raw"] / (cm.rate("pcie_gbs") * 1e9) * 1e3
    return np.array([cm.seconds(cm.decode_token(s, h / per, int(n)), fixed=True) * 1e3 + u * up_ms
                     for h, n, u in zip(tok["hits"], tok["n1"], tok["uploads"], strict=True)])


def summary(tok: dict, s: dict = SHAPE) -> dict:
    ms = token_ms(tok, s)
    n = len(ms)
    return {"tokens": n, "hit": float(tok["hits"].sum() / tok["picks"].sum()),
            "uploads_per_token": float(tok["uploads"].sum() / n), "ms_mean": float(ms.mean()),
            "ms_median": float(np.median(ms)), "ms_mean_after_64": float(ms[64:].mean()) if n > 64 else None}


def policies(calls: list, layers: int, experts: int, blocks: int) -> dict:
    ll = mrs.last_layers(layers, experts, blocks)
    c = blocks // layers
    pl = [(layer, e) for layer in range(layers) for e in range(c)]
    out = {f"adaptive_m{m}": adaptive_tokens(calls, layers, experts, ll, blocks, m, 128) for m in (1, 2, 3, 4)}
    out["lru"] = lru_tokens(calls, layers, blocks, False, ll)
    out["lru_pl"] = lru_tokens(calls, layers, blocks, True, pl)
    for b in (2, 4, 8):
        out[f"lru_b{b}"] = lru_tokens(calls, layers, blocks, False, ll, b)
        out[f"lru_pl_b{b}"] = lru_tokens(calls, layers, blocks, True, pl, b)
    return out


def measured_check(layers: int, experts: int) -> dict:
    """The model against queue n32g (results/n32/qg, 716 blocks = CARTHAGE_EXPERT_GPU_MB 1712 / 2.39 MiB, margin 3,
    half-life 128): per-token predicted vs measured (cumulative t: t[0] the prefill, then one decoded token each),
    and a least-squares fit of the measured per-token ms on misses and uploads."""
    calls = [c for p in mrs.passes(mrs.read_calls(str(N32 / "qg/route_adapt.bin")), layers) for c in p]
    blocks = 716
    runs = {"cpu": _tokens(len(calls), layers), "ne1_static": None,
            "ne1_adapt": adaptive_tokens(calls, layers, experts, mrs.last_layers(layers, experts, blocks), blocks, 3,
                                         128)}
    runs["cpu"]["picks"][:] = layers * SHAPE["k"]
    st = lru_tokens(calls, layers, blocks, False, mrs.last_layers(layers, experts, blocks), budget=0)
    runs["ne1_static"] = st  # budget 0: the load placement never changes (CARTHAGE_NE1_ADAPT=0)
    out = {}
    for name, tok in runs.items():
        t = np.array(json.loads((N32 / f"qg/{name}.json").read_text())["t"])
        meas = np.diff(t) * 1e3
        pred = token_ms(tok)
        if len(meas) != len(pred):
            raise ValueError(f"{name}: {len(meas)} timed tokens against {len(pred)} in the trace")
        r = {"hits": int(tok["hits"].sum()), "uploads": int(tok["uploads"].sum()),
             "pred_mean": float(pred.mean()), "meas_mean": float(meas.mean()),
             "pred_median": float(np.median(pred)), "meas_median": float(np.median(meas)),
             "err_mean": float(pred.mean() / meas.mean() - 1), "err_median": float(np.median(pred) / np.median(meas) - 1)}
        if tok["uploads"].any():
            misses = tok["picks"] - tok["hits"]
            a = np.column_stack([np.ones(len(meas)), misses, tok["uploads"]])
            coef, *_ = np.linalg.lstsq(a, meas, rcond=None)
            r["fit_ms"] = {"fixed": float(coef[0]), "per_miss": float(coef[1]), "per_upload": float(coef[2]),
                           "r2": float(1 - ((meas - a @ coef) ** 2).sum() / ((meas - meas.mean()) ** 2).sum())}
        out[name] = r
    return out


TRACES = {"qg": ("qg/route_adapt.bin", False), "qb_gen": ("qb/route_gen.bin", True),
          "qc_py": ("qc/route_py.bin", True), "qc_cpp": ("qc/route_cpp.bin", True)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", default="716,823,1021")
    ap.add_argument("--traces", default=",".join(TRACES))
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--experts", type=int, default=128)
    a = ap.parse_args()
    report = {"shape": SHAPE, "upload_ms": SHAPE["raw"] / (cm.rate("pcie_gbs") * 1e9) * 1e3,
              "miss_ms": SHAPE["raw"] / (cm.rate("dram_gbs") * 1e9) * 1e3,
              "check": measured_check(a.layers, a.experts), "results": {}}
    for name in a.traces.split(","):
        path, rows = TRACES[name]
        ps = mrs.passes(mrs.read_calls(str(N32 / path)), a.layers)
        calls = mrs.rows_as_tokens(ps) if rows else [c for p in ps for c in p]
        report["results"][name] = {b: {p: summary(t) for p, t in policies(calls, a.layers, a.experts, int(b)).items()}
                                   for b in a.blocks.split(",")}
    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
