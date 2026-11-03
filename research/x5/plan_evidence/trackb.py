"""Track B (continuation machine) CPU replay: ceilings and a cost-aware adaptive width, over the recorded greedy traces.

Exact for tokens per pass (greedy output is fixed, so the context at every position is fixed and every draft's accepted
length is known). Time per pass is CALCULATED from the MEASURED verify-cost table (research/x5/results/verify_cost.txt).

Cost models:
  flat:<model>:<ctx>  relative cost c(R) at one measured context (as b1_replay.py)
  interp:<model>      absolute ms, linear in context between the 512 and 2048 measurements (clamped below 512,
                      linear extrapolation above 2048); speedup = sum(plain ms per token) / sum(verify ms per pass)

Policies (all non-learned, exact):
  P1       engine-faithful suffix proposer: longest earlier suffix repeat (2..16), most recent, adaptive k <= 15
  P1k16    b1_replay.py's 'P1 suffix k16' (k <= 16, 17 rows)  [reproduction check]
  CA-m     P1's candidate, k chosen per pass = argmax_k (1 + E[min(A,k)]) / c(k+1), E from online counters bucketed by
           match length (hazard per depth, censored at the draft length); k = 0 means plain decode
  CA-ms    same, buckets = match length x previous-pass outcome (full / partial / none)
  CONS     consensus chain: walk the trie of all continuations at the longest match, majority child at each depth
  ORc-W    oracle branch choice among W candidates, the same adaptive k rule as P1 (single chain, linear verify)
  DP-<set> perfect-knowledge ceiling: per position any candidate and any k (dynamic programme over positions,
           cheapest R >= a + 1 for advance a); sets: P1 (one candidate), W4, ALL2 (every occurrence of the last
           2-gram, <= 256 most recent), COPY (any substring of the context, the copy ceiling)
"""
import json
import sys
from collections import defaultdict

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from b1_replay_copy import Index  # noqa: E402

COSTF = "/home/anarchy/Dev/nvidia/research/x5/results/verify_cost.txt"
KMAX = 15  # engine: 16-row verify


def load_table(model):
    t = {}
    for line in open(COSTF):
        m, j = line.split(" ", 1)
        if m == model:
            d = json.loads(j)
            t[d["ctx"]] = (d["decode_ms"], {v["R"]: v["ms"] for v in d["verify"]})
    return t


class Cost:
    def __init__(self, spec):
        parts = spec.split(":")
        self.kind = parts[0]
        self.tab = load_table(parts[1])
        if self.kind == "flat":
            self.fctx = int(parts[2])
            dec, ms = self.tab[self.fctx]
            self.rel = {r: max(1.0, ms[r] / dec) for r in ms}
            self.rel[1] = 1.0

    def plain(self, ctx):
        if self.kind == "flat":
            return 1.0
        return self._interp(ctx, lambda d, ms: d)

    def verify(self, r, ctx):
        if r <= 1:
            return self.plain(ctx)
        if self.kind == "flat":
            if r in self.rel:
                return self.rel[r]
            return self.rel[16] * r / 16
        return self._interp(ctx, lambda d, ms: ms[min(r, 16)] * (r / 16 if r > 16 else 1))

    def _interp(self, ctx, f):
        a, b = 512, 2048
        fa, fb = f(*self.tab[a]), f(*self.tab[b])
        x = max(ctx, a)
        return fa + (fb - fa) * (x - a) / (b - a)

    def cmin(self, r, ctx):
        """cheapest verify with at least r rows (the measured curve is not monotone: R=8 < R=7)"""
        return min(self.verify(rr, ctx) for rr in range(r, 17)) if r <= 16 else self.verify(r, ctx)


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def cands_all2(ctx, k, cap=256, n=2):
    sfx = tuple(ctx.toks[-n:])
    C = len(ctx.toks)
    out = []
    for end in reversed(ctx.pos.get(sfx, ())):
        if end == C:
            continue
        out.append(tuple(ctx.toks[end:end + k]))
        if len(out) >= cap:
            break
    return out


def match_len_at(ctx, hist=None):
    """length of the longest earlier repeat (2..16) of the suffix (P1's m), 0 if none"""
    sfx = ctx.toks[-16:]
    C = len(ctx.toks)
    for m in range(min(16, len(sfx)), 1, -1):
        key = tuple(sfx[len(sfx) - m:])
        if any(e != C for e in ctx.pos.get(key, ())):
            return m
        if hist is not None and hist.pos.get(key):
            return m
    return 0


def consensus(ctx, k, hist=None):
    """majority-vote chain over every continuation at the longest match length (frequency trie walk)"""
    sfx = ctx.toks[-16:]
    C = len(ctx.toks)
    for m in range(min(16, len(sfx)), 1, -1):
        key = tuple(sfx[len(sfx) - m:])
        # most recent first (context, then history) so ties go to the most recent (P1's choice)
        conts = [tuple(ctx.toks[e:e + k]) for e in reversed(ctx.pos.get(key, ())) if e != C]
        if hist is not None:
            conts += [tuple(hist.toks[e:e + k]) for e in reversed(hist.pos.get(key, ()))]
        conts = [c for c in conts if c]
        if conts:
            out = []
            alive = conts
            for d in range(k):
                cnt = defaultdict(int)
                first = {}
                for c in alive:
                    if len(c) > d:
                        cnt[c[d]] += 1
                        first.setdefault(c[d], len(first))
                if not cnt:
                    break
                tok = max(cnt, key=lambda t: (cnt[t], -first[t]))
                out.append(tok)
                alive = [c for c in alive if len(c) > d and c[d] == tok]
            return tuple(out), m
    return (), 0


class Hazard:
    """online acceptance counters: per bucket, per depth j: tested n, accepted s; optimistic prior"""

    def __init__(self, prior=0.7, a=1.0):
        self.n = defaultdict(lambda: [0] * (KMAX + 1))
        self.s = defaultdict(lambda: [0] * (KMAX + 1))
        self.prior, self.a = prior, a

    def surv(self, b, kmax):
        n, s = self.n[b], self.s[b]
        # untested depths borrow the bucket's pooled hazard (geometric tail), itself shrunk to an optimistic prior:
        # without this, depths never tried stay at the prior and the width locks in (censoring)
        pool = (sum(s) + self.a * self.prior) / (sum(n) + self.a)
        out, p = [], 1.0
        for j in range(1, kmax + 1):
            p *= (s[j] + self.a * pool) / (n[j] + self.a)
            out.append(p)
        return out  # out[j-1] = P(A >= j)

    def update(self, b, k, acc):
        for j in range(1, k + 1):
            if j > acc + 1:
                break
            self.n[b][j] += 1
            if j <= acc:
                self.s[b][j] += 1


def mbucket(m):
    return 0 if m == 0 else (m if m <= 4 else 5 if m <= 6 else 7 if m <= 9 else 10 if m <= 13 else 16)


def simulate(prompt, out, pol, cost, hist=None, state=None):
    """returns (tokens, plain time, spec time, passes, extra)"""
    ctx = Index()
    for t in prompt:
        ctx.push(t)
    i, kcur, tspec, tplain, passes = 0, min(4, KMAX), 0.0, 0.0, 0
    last = "none"
    while i < len(out):
        ctx.push(out[i])
        C = len(ctx.toks)
        room = len(out) - i - 1
        truth = out[i + 1:i + 1 + 16]
        rows, acc = 1, 0
        kmax = 16 if pol == "P1k16" else KMAX
        if pol in ("P1", "P1k16", "ORc-4", "ORc-16", "ORc-ALL2", "CONS"):
            want = min(kcur, room, kmax)
            if want > 0:
                if pol in ("P1", "P1k16"):
                    ds = ctx.continuations(ctx.toks[-16:], 1, want, exclude_end=C)
                    if hist is not None and not ds:
                        ds = hist.continuations(ctx.toks[-16:], 1, want)
                elif pol == "CONS":
                    d, _ = consensus(ctx, want, hist)
                    ds = [d] if d else []
                elif pol == "ORc-ALL2":
                    ds = cands_all2(ctx, want)
                else:
                    w = int(pol.split("-")[1])
                    ds = ctx.continuations(ctx.toks[-16:], w, want, exclude_end=C)
                    if hist is not None and len(ds) < w:
                        ds += [c for c in hist.continuations(ctx.toks[-16:], w - len(ds), want) if c not in ds]
                if ds:
                    best = max(ds, key=lambda d: (lcp(d, truth), -len(d)))
                    acc = lcp(best, truth)
                    rows = 1 + len(best)
                    kcur = min(kmax, 2 * kcur) if acc == len(best) else max(1, acc + 1)
        elif pol.startswith("CA"):
            hz = state[0]
            m = match_len_at(ctx, hist)
            b = (mbucket(m), last) if "-ms" in pol else mbucket(m)
            if m:
                d, _ = consensus(ctx, min(KMAX, room), hist) if "cons" in pol else (None, None)
                if d is None:
                    ds = ctx.continuations(ctx.toks[-16:], 1, min(KMAX, room), exclude_end=C)
                    if hist is not None and not ds:
                        ds = hist.continuations(ctx.toks[-16:], 1, min(KMAX, room))
                    d = ds[0] if ds else ()
                kcap = min(KMAX, room, len(d))
                if kcap > 0:
                    sv = hz.surv(b, kcap)
                    # marg: Dinkelbach rule, lam = recent throughput (decayed tokens / decayed cost, plain-pass units)
                    lam = state[1][0] / state[1][1] if "marg" in pol else None
                    def val(k, e):
                        c = cost.verify(k + 1, C) / cost.plain(C)
                        return (1 + e) / c if lam is None else (1 + e) - lam * c
                    bestk, bestv, e = 0, val(0, 0.0), 0.0
                    pk, pv = 0, None  # best k > 0 (for the deterministic probe)
                    for k in range(1, kcap + 1):
                        e += sv[k - 1]
                        v = val(k, e)
                        if v > bestv:
                            bestk, bestv = k, v
                        if pv is None or v > pv:
                            pk, pv = k, v
                    if bestk == 0 and "probe" in pol:
                        state[3] += 1
                        if state[3] >= 8:  # 8 skips in a row -> one probe, so no bucket locks in on stale counts
                            bestk, state[3] = pk, 0
                    elif bestk:
                        state[3] = 0
                    if bestk:
                        dd = d[:bestk]
                        acc = lcp(dd, truth)
                        rows = 1 + bestk
                        hz.update(b, bestk, acc)
                        last = "full" if acc == bestk else ("part" if acc else "none")
                    else:
                        last = "skip"
            else:
                last = "nomatch"
        tplain_tokens = 1 + acc
        # plain decode time of the tokens this pass emits (each at its own context)
        for j in range(tplain_tokens):
            tplain += cost.plain(C + j)
        tspec += cost.verify(rows, C)
        if state is not None:
            state[1][0] = 0.95 * state[1][0] + (1 + acc)
            state[1][1] = 0.95 * state[1][1] + cost.verify(rows, C) / cost.plain(C)
            state[2][min(rows, 17) - 1] += 1
        for j in range(acc):
            ctx.push(out[i + 1 + j])
        i += 1 + acc
        passes += 1
    return len(out), tplain, tspec, passes


def dp_ceiling(prompt, out, cset, cost, hist=None):
    """perfect knowledge: min total verify time to emit `out`; advance a at position i costs cmin(a + 1)"""
    ctx = Index()
    for t in prompt:
        ctx.push(t)
    best, ctxlen = [], []
    for i in range(len(out)):
        ctx.push(out[i])
        C = len(ctx.toks)
        room = len(out) - i - 1
        truth = out[i + 1:i + 1 + min(KMAX, room)]
        a = 0
        if truth:
            if cset in ("COPY", "COPY4"):
                for m in range(len(truth), 0, -1):
                    key = tuple(truth[:m])
                    if key in ctx.pos or (hist is not None and key in hist.pos):
                        a = m
                        break
                if cset == "COPY4" and a < 4:
                    a = 0
            else:
                k = len(truth)
                if cset == "P1":
                    ds = ctx.continuations(ctx.toks[-16:], 1, k, exclude_end=C)
                elif cset == "W4":
                    ds = ctx.continuations(ctx.toks[-16:], 4, k, exclude_end=C)
                    if hist is not None and len(ds) < 4:
                        ds += hist.continuations(ctx.toks[-16:], 4 - len(ds), k)
                elif cset == "ALL1":
                    ds = cands_all2(ctx, k, cap=512, n=1)
                elif cset == "ALL2":
                    ds = cands_all2(ctx, k)
                    if hist is not None:
                        ds += [tuple(hist.toks[e:e + k]) for e in list(hist.pos.get(tuple(ctx.toks[-2:]), ()))[-256:]]
                a = max((lcp(d, truth) for d in ds), default=0)
        best.append(a)
        ctxlen.append(C)
    n = len(out)
    T = [0.0] * (n + 1)
    P = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        bt, bp = None, 0
        for a in range(0, min(best[i], n - 1 - i) + 1):
            t = cost.cmin(a + 1, ctxlen[i]) + T[i + 1 + a]
            if bt is None or t < bt:
                bt, bp = t, P[i + 1 + a] + 1
        T[i], P[i] = bt, bp
    plain = sum(cost.plain(ctxlen[i]) for i in range(n))
    return n, plain, T[0], P[0]


POLS = ["P1k16", "P1", "CONS", "ORc-4", "ORc-16", "ORc-ALL2", "CA-m", "CA-ms", "CA-m-probe", "CA-ms-probe",
        "CA-m-marg-probe", "CA-ms-marg-probe", "CA-ms-probe-cons"]
if len(sys.argv) > 1 and sys.argv[-1] == "--ca-only":
    POLS = ["P1"] + [p for p in POLS if p.startswith("CA")]
DPS = ["P1", "W4", "ALL2", "ALL1", "COPY4", "COPY"]


def run(rows, costspec, use_hist):
    cost = Cost(costspec)
    res = {}
    for pol in POLS + ([] if "--ca-only" in sys.argv else ["DP-" + c for c in DPS]):
        hist = Index() if use_hist else None
        per = defaultdict(lambda: [0, 0.0, 0.0, 0])
        state = [Hazard(), [1.0, 1.0], None, 0] if pol.startswith("CA") else None
        kd = defaultdict(lambda: [0] * 17)
        for r in rows:
            if state is not None:
                state[2] = kd[r["cls"]]
            if pol.startswith("DP-"):
                n, tp, ts, ps = dp_ceiling(r["prompt"], r["out"], pol[3:], cost, hist)
            else:
                n, tp, ts, ps = simulate(r["prompt"], r["out"], pol, cost, hist, state)
            p = per[r["cls"]]
            p[0] += n; p[1] += tp; p[2] += ts; p[3] += ps
            if hist is not None:
                for t in r["prompt"] + r["out"]:
                    hist.push(t)
        res[pol] = {c: {"tok_per_pass": round(v[0] / v[3], 2), "speedup_calc": round(v[1] / v[2], 2),
                        **({"rows_hist": kd[c]} if state is not None else {})}
                    for c, v in per.items()}
    return res


def show(res, title):
    classes = ["code_edit", "rag", "json", "math", "chat", "agent"]
    print(f"\n== {title}")
    print(f"{'policy':12s} " + " ".join(f"{c:>14s}" for c in classes))
    for pol, d in res.items():
        print(f"{pol:12s} " + " ".join(f"{d[c]['tok_per_pass']:6.2f} x{d[c]['speedup_calc']:5.2f} " for c in classes))


if __name__ == "__main__":
    rows = json.loads(open(sys.argv[1]).read())["rows"]
    allres = {}
    for spec in [a for a in sys.argv[3:] if not a.startswith("--")]:
        for h in (False, True):
            key = f"{spec}{' +hist' if h else ''}"
            allres[key] = run(rows, spec, h)
            show(allres[key], key)
            sys.stdout.flush()
    open(sys.argv[2], "w").write(json.dumps(allres, indent=1))
