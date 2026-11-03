"""F2 part (c): turn-N TTFT replay over the four recorded trace sets (q15 A/B, q3b A/B), agent conversations turns 1..2.

Extends scratchpad h03_sim.py (exact-reuse rule with the GEMM/GEMV kind check) and h29_hits2.py (any-boundary lcp).
Regimes:
  today512 / today64 : reuse of the previous turn's PROMPT KV only (decode-written KV is not exact today), reuse point
                       floored to 512 / 64 and accepted only if every row's kernel kind (GEMM chunk > 16 rows vs GEMV)
                       matches a cold prefill of the new prompt, for the stored rows and for the recomputed tail
  h03_64             : idle-time re-prefill of previous prompt + generated tokens (stored KV = a cold prefill of
                       that sequence), then the same 64-aligned, kind-checked reuse rule
  h29                : F2 property (GEMM == GEMV bitwise, so KV is a pure function of the prefix): reuse at any token
                       boundary of previous prompt + generated tokens. h29_strict excludes the last generated token
                       (sampled but never fed); h29 (F2 = H29 + H03) feeds it in idle time.
Cost model (calculated): TTFT = floor + tail * per_token, floor = one decode pass (1.5B 5.9 ms, 3B 11.4 ms, measured),
per_token = measured s0c warm tail cost (1.5B 1.10 ms/token; 3B 1.15..1.51, mid 1.33). Tails <= 16 rows run as GEMV
verify passes; sensitivity row uses the measured verify-cost curve at ctx 2048 instead (R16 = 4.30 passes)."""
import json, statistics as st

FRESH, GEMV = 512, 16
BASE = "/home/anarchy/Dev/nvidia/research/x5/results/"
SETS = [("q15", "A", "b1_traces_q15.json"), ("q15", "B", "b1_traces_q15_B.json"),
        ("q3b", "A", "b1_traces_q3b.json"), ("q3b", "B", "b1_traces_q3b_B.json")]
FLOOR = {"q15": 5.9, "q3b": 11.4}
TAIL = {"q15": (1.10, 1.10, 1.10), "q3b": (1.15, 1.33, 1.51)}
VC2048 = {1: 1.0, 2: 1.35, 4: 1.60, 8: 2.30, 16: 4.30}   # 1.5B ctx 2048 verify cost, passes per R rows (measured)


def kind_cold(r, n):
    c0 = r // FRESH * FRESH
    return min(n, c0 + FRESH) - c0 > GEMV


def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]: i += 1
    return i


def reuse_k(stored, p, align):
    """largest k (multiple of align, <= lcp, <= n-1) whose stored rows and recomputed tail reproduce a cold prefill's
    kernel kind row by row"""
    n, ls = len(p), len(stored)
    k = min(lcp(stored, p), n - 1) // align * align
    while k > 0:
        ok = all(kind_cold(r, ls) == kind_cold(r, n) for r in range(k))
        s = k
        while ok and s < n:
            e = min(n, (s // FRESH + 1) * FRESH); g = e - s > GEMV
            ok = all(kind_cold(r, n) == g for r in range(s, e)); s = e
        if ok: return k
        k -= align
    return 0


def vc_interp(r):
    ks = sorted(VC2048)
    for a, b in zip(ks, ks[1:]):
        if a <= r <= b: return VC2048[a] + (VC2048[b] - VC2048[a]) * (r - a) / (b - a)
    return VC2048[16] * r / 16


def ttft(model, tail, which=1, sens=False):
    if sens and model == "q15" and tail <= 16:
        return FLOOR[model] * vc_interp(max(1, tail))
    return FLOOR[model] + tail * TAIL[model][which]


out = {}
for model, s, fn in SETS:
    T = json.load(open(BASE + fn)); conv = {}
    for r in T["rows"]:
        if r["cls"] == "agent": conv.setdefault(r["name"], {})[r["turn"]] = r
    rows = []
    for name, c in conv.items():
        for t in sorted(c):
            if t == 0: continue
            p, pp = c[t]["prompt"], c[t - 1]["prompt"]; po = pp + c[t - 1]["out"]; n = len(p)
            reuse = dict(today512=reuse_k(pp, p, 512), today64=reuse_k(pp, p, 64), h03_64=reuse_k(po, p, 64),
                         h29_strict=min(lcp(po[:-1], p), n - 1), h29=min(lcp(po, p), n - 1))
            rows.append(dict(conv=name, turn=t, prompt=n, prev_prompt=len(pp), prev_out=len(c[t - 1]["out"]),
                             lcp_prompt=lcp(pp, p), lcp_po=lcp(po, p),
                             tail={k: n - v for k, v in reuse.items()}))
    summ = {}
    for reg in ("today512", "today64", "h03_64", "h29_strict", "h29"):
        tails = [r["tail"][reg] for r in rows]
        summ[reg] = dict(tails=tails, median_tail=st.median(tails),
                         ttft_med=st.median(ttft(model, x) for x in tails),
                         ttft_med_lo=st.median(ttft(model, x, 0) for x in tails),
                         ttft_med_hi=st.median(ttft(model, x, 2) for x in tails),
                         ttft_med_sens=st.median(ttft(model, x, 1, True) for x in tails))
    for base in ("today64", "today512"):
        d29 = summ[base]["ttft_med"] - summ["h29"]["ttft_med"]
        d03 = summ[base]["ttft_med"] - summ["h03_64"]["ttft_med"]
        summ["h03_share_of_h29_reduction_vs_" + base] = (d03 / d29) if d29 > 0 else None
    out[f"{model}_{s}"] = dict(rows=rows, summary=summ)
    print(f"== {model} set {s}")
    for r in rows: print("  ", r["conv"], "turn", r["turn"], "prompt", r["prompt"], "lcp(prev prompt)", r["lcp_prompt"],
                         "lcp(prev prompt+out)", r["lcp_po"], "tails", r["tail"])
    for reg, v in summ.items():
        if isinstance(v, dict):
            print(f"   {reg:10s} tails {v['tails']} median TTFT {v['ttft_med']:.1f} ms "
                  f"(per-token lo/hi {v['ttft_med_lo']:.1f}/{v['ttft_med_hi']:.1f}; short-tail verify-curve sens {v['ttft_med_sens']:.1f})")
        else:
            print(f"   {reg}: {v if v is None else round(v, 3)}")
json.dump(out, open("/home/anarchy/Dev/nvidia/research/x5/heretic/F2 (H29 + H03)/c_ttft_result.json", "w"), indent=1)
