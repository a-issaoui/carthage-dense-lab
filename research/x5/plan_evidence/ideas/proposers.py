"""CPU-only: compare exact proposers on the recorded Qwen2.5-1.5B greedy traces.

Carthage P1 suffix (imported from research/x5/b1_replay.py, unchanged) vs re-implementations (from reading the pinned
llama.cpp source third_party/llama.cpp @ 6050b46, common/ngram-map.cpp common_ngram_simple_draft and
common/speculative.cpp common_speculative_impl_ngram_mod) of llama-server's n-gram speculation, plus Carthage P1 with
longer drafts. Tokens per pass are exact (greedy trace replay). Speedups use cost curves: the measured Carthage curves
(research/x5/results/verify_cost.txt) and a calculated physics curve (weights read once, DP4A per row, attention per row).
"""
import json
import sys
from collections import defaultdict

sys.path.insert(0, "/home/anarchy/Dev/nvidia/research/x5")
import b1_replay as B  # noqa: E402

TR = "/home/anarchy/Dev/nvidia/research/x5/results/b1_traces_q15.json"
rows = json.load(open(TR))["rows"]


def ngram_simple(ctx, n=12, m=48):
    """llama.cpp common_ngram_simple_draft: pattern = last n tokens (incl. the just-sampled one), most recent earlier
    exact match, draft = the following tokens up to m; no draft if fewer than n tokens follow."""
    cur = len(ctx) - 1  # ctx includes the sampled token; llama's `tokens` excludes it
    if cur <= n + m + 1:
        return []
    pat = ctx[-n:]
    for j in range(cur - n - 1, 0, -1):
        if ctx[j:j + n] == pat:
            cmax = min(m, cur - (j + n))
            if cmax < n:
                return []
            return ctx[j + n:j + n + cmax]
    return []


class NgramMod:
    """llama.cpp ngram-mod: map n_match-gram -> next token (last write wins), filled from the prompt and then in
    chunks (only when >32 new tokens); the draft chains lookups; no draft if the chain is shorter than n_min."""

    def __init__(self, n_match=24, n_min=48, n_max=64):
        self.n, self.nmin, self.nmax = n_match, n_min, n_max
        self.map = {}
        self.i_last = 0

    def begin(self, prompt):
        n = self.n
        for i in range(0, len(prompt) - n):
            self.map[tuple(prompt[i:i + n])] = prompt[i + n]
        self.i_last = max(0, len(prompt) - n)

    def draft(self, ctx):
        n = self.n
        cur = len(ctx)
        if cur < n:
            return []
        if self.i_last + 32 < cur:
            for i in range(self.i_last, cur - n):
                self.map[tuple(ctx[i:i + n])] = ctx[i + n]
            self.i_last = cur - n
        res = list(ctx[cur - n:])
        out = []
        for i in range(self.nmax):
            t = self.map.get(tuple(res[i:i + n]))
            if t is None:
                if i < self.nmin:
                    return []
                break
            res.append(t)
            out.append(t)
        return out


def replay_generic(prompt, out, proposer, cost):
    """Exact accepted length per pass for a proposer function(ctx)->draft; returns tokens, cost, passes, rows hist."""
    ctx = list(prompt)
    i, tc, passes = 0, 0.0, 0
    rhist = defaultdict(int)
    while i < len(out):
        ctx.append(out[i])
        room = len(out) - i - 1
        d = proposer(ctx)[:room] if room > 0 else []
        acc = 0
        while acc < len(d) and d[acc] == out[i + 1 + acc]:
            acc += 1
        for j in range(acc):
            ctx.append(out[i + 1 + j])
        rows = 1 + len(d)
        rhist[rows] += 1
        tc += cost(rows)
        i += 1 + acc
        passes += 1
    return len(out), tc, passes, rhist


def physics_curve(ctx, overlap=True, R_max=129):
    """CALCULATED cost of an R-row pass / 1-row pass for Qwen2.5-1.5B M0 on the GTX 1650.
    weights: 874 MB (ROOFLINE.md) at the measured one-row efficiency 0.79 x 188.1 GB/s -> 5.88 ms (matches the
    measured 5.90 ms decode at 512 minus attention, within noise); DP4A: 1.54e9 MAC per row / (12.7e12/2 MAC/s
    measured peak x 0.70 achieved, the prefill GEMM's measured share, ROADMAP S4) = 0.346 ms per row;
    attention per row: KV bytes 28 KiB/token x ctx / 188.1 GB/s at 0.75 eff + FMA floor (README: 2.3 ms at R16 ctx 2048
    -> 0.144 ms/row at 2048, scaled linearly in ctx); fixed 0.1 ms."""
    t_w = 874e6 / (0.79 * 188.1e9) * 1e3
    t_c = 1.54e9 / (12.7e12 / 2 * 0.70) * 1e3
    kv = 28672 * ctx / (0.75 * 188.1e9) * 1e3
    t_a = max(kv, 0.144 * ctx / 2048)
    f = 0.1

    def T(r):
        if overlap:
            return max(t_w, r * t_c) + r * t_a + f
        return t_w + (r - 1) * t_c + r * t_a + f
    base = T(1)
    return {r: T(r) / base for r in range(1, R_max + 1)}, dict(t_w=t_w, t_c=t_c, t_a=t_a, T1=base)


def meas_curve(spec):
    c = B.load_cost(spec)
    # beyond 16 rows the measured kernels do not exist (GEMV max 16 rows); extrapolate linearly from 8->16 slope
    s = (c[16] - c[8]) / 8
    for r in range(17, 130):
        c[r] = c[16] + s * (r - 16)
    return c


def run():
    res = {}
    curves = {
        "meas512": meas_curve("qwen2.5-1.5b-m0:512"),
        "meas2048": meas_curve("qwen2.5-1.5b-m0:2048"),
        "phys512_overlap": physics_curve(512)[0],
        "phys2048_overlap": physics_curve(2048)[0],
        "phys2048_sum": physics_curve(2048, overlap=False)[0],
    }
    info = {"phys512": physics_curve(512)[1], "phys2048": physics_curve(2048)[1]}
    props = {}

    def carthage(kmax):
        def mk():
            return ("carthage", kmax)
        return mk
    for kmax in (15, 31, 63):
        props[f"carthage_P1_k{kmax}"] = ("carthage", kmax)
    props["llama_ngram_simple_12_48"] = ("simple", (12, 48))
    props["llama_ngram_simple_4_16"] = ("simple", (4, 16))
    props["llama_ngram_mod_24_48_64"] = ("mod", (24, 48, 64))
    props["llama_ngram_mod_16_4_64"] = ("mod", (16, 4, 64))

    for pname, (kind, par) in props.items():
        for cname, curve in curves.items():
            cost = (lambda c: (lambda r: c[min(r, max(c))]))(curve)
            per = defaultdict(lambda: [0, 0.0, 0, defaultdict(int)])
            for r in rows:
                if kind == "carthage":
                    B.COST.clear()
                    B.COST.update({k: v for k, v in curve.items() if k <= par + 1})
                    n, tc, ps = B.replay(r["prompt"], r["out"], "suffix", par, 1, par + 1, None)
                    rh = {}
                elif kind == "simple":
                    n, tc, ps, rh = replay_generic(r["prompt"], r["out"], lambda ctx: ngram_simple(ctx, *par), cost)
                else:
                    nm = NgramMod(*par)
                    nm.begin(r["prompt"])
                    n, tc, ps, rh = replay_generic(r["prompt"], r["out"], nm.draft, cost)
                p = per[r["cls"]]
                p[0] += n
                p[1] += tc
                p[2] += ps
                for k, v in rh.items():
                    p[3][k] += v
            res.setdefault(pname, {})[cname] = {
                c: {"tok_per_pass": round(v[0] / v[2], 2), "speedup": round(v[0] / v[1], 2),
                    "max_rows": max(v[3]) if v[3] else None} for c, v in per.items()}
    return res, info


if __name__ == "__main__":
    res, info = run()
    print("physics parameters (ms):", json.dumps({k: {a: round(b, 4) for a, b in v.items()} for k, v in info.items()}))
    classes = ["code_edit", "agent", "json", "rag", "math", "chat"]
    for cname in ["meas512", "meas2048", "phys512_overlap", "phys2048_overlap", "phys2048_sum"]:
        print(f"\n== cost curve {cname}: tokens/pass / speedup over own plain decode")
        print(f"{'proposer':28s}" + "".join(f"{c:>16s}" for c in classes))
        for p in res:
            v = res[p][cname]
            print(f"{p:28s}" + "".join(f"{v[c]['tok_per_pass']:7.2f} x{v[c]['speedup']:6.2f} " for c in classes))
    json.dump({"res": res, "info": info}, open(sys.argv[1] if len(sys.argv) > 1 else "proposers.json", "w"), indent=1)
