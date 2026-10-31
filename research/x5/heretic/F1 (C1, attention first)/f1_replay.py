"""Step 5: replay code_edit / agent on sets A and B with today's GEMV and F1 attention costs.
Uses c1_ceiling.py (scratchpad, read-only import) for the trace replay, cost components and today's curves.
Models (all calculated):
  c1_attonly   the pre-existing model, attention at 40% of 3.0 TFLOPS (reference row)
  f1_cons      DECISION: c1_attonly with the attention efficiency implied by the conservative R16 L2048 per-layer time
  f1_pad       sensitivity: per-R static probe time (padding to 32-vector row blocks, 64-key tiles) x dmax, floor today's R1
  f1_host<T>   hostile: wave-quantised probe time at fixed split TPS = T, plus unoverlapped K/V + partial traffic, x dmax;
               R = 1 also goes through the probe (canonical tier), speedup still against TODAY's plain decode
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, "/tmp/claude-1000/-home-anarchy-Dev-nvidia/0b65eea4-b9e2-4d15-9de9-9c7ecaa061e1/scratchpad")
import c1_ceiling as c1  # noqa: E402
import f1_model as fm  # noqa: E402

M = json.load(open("f1_model.json"))
DMAX = M["derate"]["dmax"]
r16 = [r for r in M["layers"] if r["R"] == 16 and r["L"] == 2048 and r["tps"] == 4][0]
EFF_CONS = r16["mflop"] * 1e6 / (r16["cons_us"] * 1e-6) / c1.PEAK
_tile = {rb: fm.probe_tile(rb) for rb in (8, 32)}
fm.probe_tile = lambda rb: _tile[rb]


@lru_cache(maxsize=None)
def probe_ms(R, Lb, key, tps):
    r = fm.probe_layer(R, Lb, tps)
    return 28 * r[key] * DMAX / 1e3


def bucket(L):
    return max(64, int(round(L / 64.0)) * 64)


orig_cost, orig_plain = c1.cost, c1.plain


def cost(model, R, L):
    if model == "f1_cons":
        return c1.gemv_today(R) + c1.att(R, L, EFF_CONS) + c1.other(R)
    if model == "f1_pad":
        a = c1.att1(L) if R == 1 else max(c1.att1(L), probe_ms(R, bucket(L), "static_us", 4))
        return c1.gemv_today(R) + a + c1.other(R)
    if model.startswith("f1_host"):
        tps = int(model[7:])
        return c1.gemv_today(R) + max(c1.att1(L), probe_ms(R, bucket(L), "hostile_us", tps)) + c1.other(R)
    return orig_cost(model, R, L)


def plain(L, model):
    if model.startswith("f1_"):
        return c1.gemv_today(1) + c1.att1(L) + c1.other(1)  # today's plain decode
    return orig_plain(L, model)


c1.cost, c1.plain = cost, plain

if __name__ == "__main__":
    sets = {"A": c1.RES / "b1_traces_q15.json", "B": c1.RES / "b1_traces_q15_B.json"}
    plan = [("c1_attonly", 15), ("c1_attonly", 63), ("f1_cons", 15), ("f1_cons", 63), ("f1_pad", 15), ("f1_pad", 63),
            ("f1_host1", 15), ("f1_host1", 63), ("f1_host4", 15), ("f1_host4", 63)]
    out = {"eff_cons": EFF_CONS, "dmax": DMAX}
    print(f"conservative attention efficiency (of 3.0 TFLOPS) = {EFF_CONS:.4f}")
    for s, p in sets.items():
        for model, kmax in plan:
            r = c1.run(p, kmax, model)
            out[f"{s} {model} k{kmax}"] = {c: r[c] for c in ("code_edit", "agent")}
            print(f"set {s} {model:10s} k{kmax:<3d} code_edit {r['code_edit']['speedup']:5.2f}x "
                  f"(tpp {r['code_edit']['tpp']:5.2f})  agent {r['agent']['speedup']:5.2f}x (tpp {r['agent']['tpp']:4.2f})",
                  flush=True)
    Path("f1_replay.json").write_text(json.dumps(out, indent=1))
