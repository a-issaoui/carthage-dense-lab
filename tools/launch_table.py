#!/usr/bin/env python3
"""N5 D19: every launch of a decode token, measured, with the weight bytes it reads (from a tools/profile_decode.py
nsys decodeprof capture). The per-launch cost model's ground truth; written to a tracked file because the sqlite is not.

  python3 tools/launch_table.py PROFILE_PREFIX MODEL.cbin   -> PREFIX.launches.json + a table

The capture holds whole decode tokens; a token ends at argmax_final_kernel. Every token launches the same sequence (the
CUDA graph), so launch i of every token is one slot: its 64 repeats give the slot's own repeat spread, the noise floor
of that launch on this build (D19's per-class tolerance), and the gap before it (graph replay time between kernels).
N5 E61: a capture can begin before the GPU's clocks have settled (queue 38's 0.5B: tokens 0-38 at a lower SM clock,
the short kernels 14-19% slower, the DRAM-bound head unchanged). Only the steady tail is used - the longest run of final
tokens within STEADY of the last tokens' median span - and the excluded tokens are reported with their own medians per
class (fast / slow ratio: how clock-bound each launch is). Fewer than MIN_STEADY steady tokens stops the tool.

Classes group slots by (kernel with template arguments, grid, block, registers, static shared memory, role). Roles
name what a GEMV reads, from the layer's launch order on the dense decode path (native/engine_forward.cu): q / k / v
fused (TRI1), else the q + k pair and v alone, then o, the gate + up pair and down, the LM head once per token;
other kernels keep their own name. Weight bytes per launch are exact from the tensor table (qweight, scales, offsets,
bias of the matrices the role reads). An unexpected launch order stops the tool: nothing is assigned silently."""
import json
import math
import re
import sqlite3
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from cost_model import header  # noqa: E402
from token_split import base  # noqa: E402

END = "argmax_final_kernel"
ANON = re.compile(r"\(anonymous namespace\)::|<unnamed>::")  # cudaFuncGetName's and nsys's anonymous namespace (N5 E80)
CAST = re.compile(r"\((?:[A-Za-z_][\w:]*\s?)+\)(?=-?\d)")  # nsys writes template values as (int)4, (unsigned int)4,
#                                                          (Mode)1: any cast before a number (Codex cc r2 #1)
SUFFIX = re.compile(r"(?<![\w.])(-?\d+)[uUlL]+(?=[,>\s])")  # cudaFuncGetName may write 4u (Codex cc r2 #2)


def instantiation(name: str) -> str:
    """'void ns::k<(int)4, (bool)0>(const int *, ...)' (nsys) and 'void k<4, false>(int const*, ...)'
    (cudaFuncGetName) -> 'k<4, false>': the kernel with its template arguments, one spelling (N5 E81: the casts were
    cut at their '(' before they were removed, so every table lost its template arguments)."""
    n = ANON.sub("", re.sub(r"^void ", "", name)).replace("(bool)0", "false").replace("(bool)1", "true")
    return SUFFIX.sub(r"\1", CAST.sub("", n)).split("(")[0].strip()
STEADY = 0.015  # [stated bound] twice the 1.5B / 3B captures' largest token-span deviation (0.4%), well under the 7% step
MIN_STEADY = 16  # [stated bound] a slot's median and spread from at least 16 repeats
STEADY_SHARE = 0.95  # [stated bound] isolated outliers (one in 128 in queue 39's 3B) stay in; a clock state does not
NOISE_SIGMAS = 3  # [stated bound] a token past 3 robust sigmas of the capture's own settled noise is another state
GEMV = ("qgemv2_kernel", "qgemv2_pf_kernel", "qgemv2_pair_kernel", "qgemv2_tri_kernel", "qgemv2_tri_nc1_kernel")


def tokens(sqlite):
    """[[(name with template args, base, grid, block, regs, smem, start, end), ...] per token], in launch order."""
    db = sqlite3.connect(sqlite)
    try:
        q = ("select s.value, k.gridX * k.gridY * k.gridZ, k.blockX * k.blockY * k.blockZ, k.registersPerThread, "
             "k.staticSharedMemory + k.dynamicSharedMemory, k.start, k.end from CUPTI_ACTIVITY_KIND_KERNEL k "
             "join StringIds s on s.id = k.demangledName order by k.start")
        rows = [(instantiation(n), base(n), g, b, r, sm, s, e) for n, g, b, r, sm, s, e in db.execute(q)]
    finally:
        db.close()
    out, cur = [], []
    for row in rows:
        cur.append(row)
        if row[1] == END:
            out.append(cur)
            cur = []
    if cur:
        raise ValueError(f"{sqlite}: {len(cur)} launches after the last {END}: not whole tokens")
    if len({tuple(r[0:3] for r in t) for t in out}) != 1:
        raise ValueError(f"{sqlite}: the tokens launch different sequences")
    return out


def steady_bound(spans):
    """STEADY, or the capture's own noise where it is larger: NOISE_SIGMAS robust sigmas of the token-to-token change
    (1.4826 x MAD of the successive differences / sqrt 2: a clock step is one outlier difference, so it never widens the
    bound it must fail; Codex E76 r1 #1). N5 E76: the 0.5B's 16-row eager pass jitters on the GPU (tokens to +1.85%; its
    gaps are steady, 139-151 us), so the 1.5B / 3B-derived 1.5% refused a settled capture."""
    d = [b - a for a, b in zip(spans[:-1], spans[1:], strict=True)]
    md = st.median(d)
    return max(STEADY, NOISE_SIGMAS * 1.4826 * st.median(abs(x - md) for x in d) / math.sqrt(2) / st.median(spans))


def steady_tail(toks):
    """(first steady token, [span us per token]): the earliest token from which >= STEADY_SHARE of the remaining tokens
    lie within steady_bound of the tail's median (queue 39's 3B: one +2.2% token near the end must not end the tail)."""
    spans = [(t[-1][7] - t[0][6]) / 1e3 for t in toks]
    ref = st.median(spans[-MIN_STEADY:])
    bound = steady_bound(spans)
    ok = [abs(s / ref - 1) <= bound for s in spans]
    for i in range(len(spans) - MIN_STEADY + 1):
        if ok[i] and sum(ok[i:]) >= STEADY_SHARE * (len(spans) - i):
            return i, spans
    raise ValueError(f"no steady tail of >= {MIN_STEADY} tokens: the clocks never settled")


def roles(token, layers):
    """Role per launch: GEMVs by their place in the layer, everything else by its kernel name."""
    g = [i for i, r in enumerate(token) if r[1] in GEMV]
    if len(g) < 1 + layers or (len(g) - 1) % layers:
        raise ValueError(f"{len(g)} GEMV launches for {layers} layers + the head")
    k = (len(g) - 1) // layers
    first = token[g[0]][1]
    pattern = {("qgemv2_tri_kernel", 4): ["qkv", "o", "gateup", "down"], ("qgemv2_tri_nc1_kernel", 4): ["qkv", "o", "gateup", "down"],
               ("qgemv2_pair_kernel", 5): ["qk", "v", "o", "gateup", "down"]}.get((first, k))
    if pattern is None:
        raise ValueError(f"unknown layer GEMV pattern: {k} launches per layer starting with {first}")
    out = [r[1] for r in token]
    for j, i in enumerate(g[:-1]):
        out[i] = pattern[j % k]
    out[g[-1]] = "head"
    return out


MATS = {"qkv": "qkv", "qk": "qk", "v": "v", "o": "o", "gateup": ("gate", "up"), "down": "down"}


def weight_bytes(tensors, role, layer):
    if role == "head":
        return sum(t["nbytes"] for n, t in tensors.items() if n.startswith("lm_head."))
    mats = {"qkv": ("q", "k", "v"), "qk": ("q", "k")}.get(role) or (MATS[role] if isinstance(MATS[role], tuple) else (MATS[role],))
    return sum(t["nbytes"] for n, t in tensors.items() for m in mats if n.startswith(f"layers.{layer}.{m}."))


def table(prefix, cbin):
    h = header(cbin)
    layers, T = h["config"]["layers"], h["tensors"]
    allt = tokens(prefix + ".sqlite")
    first, spans = steady_tail(allt)
    early, toks = allt[:first], allt[first:]
    rl = roles(toks[0], layers)
    n = len(toks[0])
    gemv_seen = {}
    slots = []
    for i in range(n):
        r0 = toks[0][i]
        times = [(t[i][7] - t[i][6]) / 1e3 for t in toks]
        gaps = [(t[i][6] - t[i - 1][7]) / 1e3 for t in toks] if i else []
        role = rl[i]
        b = 0
        if role in MATS or role == "head":
            layer = gemv_seen.get(role, 0)
            gemv_seen[role] = layer + 1
            b = weight_bytes(T, role, layer)
        early_us = st.median((t[i][7] - t[i][6]) / 1e3 for t in early) if early else None
        slots.append({"slot": i, "kernel": r0[0], "role": role, "grid": r0[2], "block": r0[3], "regs": r0[4],
                      "smem": r0[5], "us": st.median(times), "spread": st.pstdev(times) / st.mean(times),
                      "gap_us": st.median(gaps) if gaps else 0.0, "weight_bytes": b,
                      "steady_over_early": st.median(times) / early_us if early_us else None})
    classes = {}
    for s in slots:
        key = f"{s['role']} | {s['kernel']} | grid {s['grid']} | block {s['block']}"
        c = classes.setdefault(key, {"role": s["role"], "kernel": s["kernel"], "grid": s["grid"], "block": s["block"],
                                     "regs": s["regs"], "smem": s["smem"], "per_token": 0, "us": [], "spread": [],
                                     "gap_us": [], "weight_bytes": [], "steady_over_early": []})
        c["per_token"] += 1
        for f in ("us", "spread", "gap_us", "weight_bytes", "steady_over_early"):
            c[f].append(s[f])
    for c in classes.values():
        c["us_total"] = sum(c["us"])
        c["us_median"] = st.median(c["us"])
        c["spread_median"] = st.median(c["spread"])
        c["gap_us_total"] = sum(c["gap_us"])
        c["weight_bytes_total"] = sum(c["weight_bytes"])
        c["steady_over_early"] = st.median(c["steady_over_early"]) if early else None
        for f in ("us", "spread", "gap_us", "weight_bytes"):
            del c[f]
    wall = st.median((t[-1][7] - t[0][6]) / 1e3 for t in toks)  # first kernel start to last kernel end
    return {"profile": prefix, "model": str(cbin), "tokens": len(toks), "tokens_excluded": first,
            "excluded_span_us": st.median(spans[:first]) if first else None, "launches_per_token": n, "layers": layers,
            "kernel_us": sum(s["us"] for s in slots), "gap_us": sum(s["gap_us"] for s in slots), "span_us": wall,
            "classes": sorted(classes.values(), key=lambda c: -c["us_total"]), "slots": slots}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.exit(__doc__)
    t = table(argv[0], argv[1])
    Path(argv[0] + ".launches.json").write_text(json.dumps(t, indent=1) + "\n")
    if t["tokens_excluded"]:
        print(f"E61: the first {t['tokens_excluded']} tokens excluded (median span {t['excluded_span_us']:.0f} us: the clocks "
              f"had not settled); 'steady/early' per class below")
    print(f"{t['tokens']} tokens, {t['launches_per_token']} launches per token: kernels {t['kernel_us']:.1f} us + "
          f"gaps {t['gap_us']:.1f} us = span {t['span_us']:.1f} us")
    print(f"{'role':8s} {'kernel':46s} {'grid':>5s} {'n':>3s} {'us/token':>9s} {'spread':>7s} {'GB/s':>6s} {'steady/early':>12s}")
    for c in t["classes"]:
        gbs = c["weight_bytes_total"] / (c["us_total"] * 1e-6) / 1e9 if c["weight_bytes_total"] else 0.0
        print(f"{c['role'][:8]:8s} {c['kernel'][:46]:46s} {c['grid']:5d} {c['per_token']:3d} {c['us_total']:9.1f} "
              f"{c['spread_median']:7.2%} {gbs:6.1f} "
              f"{format(c['steady_over_early'], '12.3f') if c['steady_over_early'] else '-':>12s}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
