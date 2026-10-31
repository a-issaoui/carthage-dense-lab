"""RU1 (C5) falsifying rerun: zero-weight single-chain fallbacks behind P1, gate tuned on set A, scored on set B.

Proposer per pass (single chain, no width): P1 (context longest-suffix, unchanged baseline). Only when P1 is silent:
  1. calculator: text ends with '<arithmetic expr> =' -> first format of the exact result (one chain)
  2. self-corpus: longest suffix match of >= m tokens (2..16) in earlier requests' prompts+outputs -> next L tokens
  3. delimiter backoff (schema-free): last token is punctuation/whitespace only ({ } [ ] " , : and whitespace)
     -> the continuation (L tokens) seen most often after that same token earlier in THIS output
Exact replay over recorded greedy traces: tokens/pass are exact; time is CALCULATED as sum over passes of c(rows).
Rows per pass are recorded once per config; every curve is applied afterwards (the proposer does not depend on c).

Curves: meas512 (fp16 KV, measured), C1a (hypothesis c2..4 = 1.05/1.075/1.10, above 4 measured shifted),
kv8v512 (INT8-V, measured), ctx2048 fp16 (measured; applied to agent/code_edit/rag), kv8v2048 (supplementary).

Pre-registered (written before running):
  Gate grid: m in {2,3,4}, L in {1,2,3,4}; per model, tuned on set A only.
  Feasible on A = no class < -1% under C1a, kv8v512, and (agent, code_edit, rag) under ctx2048.
  Choose the feasible config maximising min(json_gain/0.10, math_gain/0.05) under C1a on set A;
  if none is feasible, the config with the best worst-class gain over those checks.
  KEEP iff on set B, for BOTH models: json >= +10% and math >= +5% under C1a with bootstrap 90% lower bound > 0, and
  no class < -1% under C1a, kv8v512, or ctx2048 (agent/code_edit/rag). GSM8K D (3B, its own corpus) is reported
  and its point estimate is included in the no-class-below--1% check under C1a and kv8v512. Otherwise KILL.
Bootstrap: 4000 resamples of requests within a class (paired P1 vs RU1 per-request cost), percentile 5/95.
"""
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/home/anarchy/Dev/nvidia/research/x5")
import b1_replay as b1  # noqa: E402
import c5_replay as C  # noqa: E402  (verbatim copy of the earlier screen's helpers)

R = "/home/anarchy/Dev/nvidia/research/x5/results/"
LONG = ("agent", "code_edit", "rag")
_STRUCT = {}


def structural(t):
    if t not in _STRUCT:
        p = C.piece(t)
        _STRUCT[t] = bool(p) and re.fullmatch(r'[\s\{\}\[\]",:]+', p) is not None
    return _STRUCT[t]


def curve(path, model, ctx):
    for line in open(path):
        name, j = line.split(" {", 1)
        d = json.loads("{" + j)
        if name.split()[0] == model and d["ctx"] == ctx:
            return {v["R"]: max(1.0, v["rel"]) for v in d["verify"]}
    raise SystemExit(f"missing curve {model} {ctx} {path}")


def replay(prompt, out, mem, m, L, fallback, stats):
    """Returns Counter(rows per pass). fallback=False is plain P1."""
    ctx = b1.Index()
    for t in prompt:
        ctx.push(t)
    after = defaultdict(Counter)  # structural token -> Counter(next-L tuple), from this output only
    i, kcur, rows_hist, done = 0, 4, Counter(), 0  # done = number of windows already counted
    while i < len(out):
        ctx.push(out[i])
        room = len(out) - i - 1
        d = C.p1_draft(ctx, min(kcur, room)) if room > 0 else []
        truth = out[i + 1:]
        a1 = C.accepted([d], truth) if d else 0
        br, src = (tuple(d), "p1") if d else ((), None)
        if fallback and room > 0 and not d:
            LL = min(L, room)
            c = C.calc_branches(ctx.toks, LL)
            if c:
                br, src = c[0], "calc"
            if not br:
                c = mem.continuations(ctx.toks[-16:], 1, LL, minm=m)
                if c:
                    br, src = c[0], "corpus"
            if not br and structural(out[i]) and after[out[i]]:
                br, src = after[out[i]].most_common(1)[0][0][:LL], "delim"
        acc = C.accepted([br], truth) if br else 0
        rows = 1 + len(br)
        rows_hist[rows] += 1
        if src and src != "p1":
            stats[src + "_passes"] += 1
            stats[src + "_tokens"] += acc
        if d:
            kcur = min(C.KMAX, 2 * kcur) if a1 == len(d) else max(1, a1 + 1)
        for j in range(acc):
            ctx.push(out[i + 1 + j])
        i += 1 + acc
        if fallback:  # windows o[p:p+L] after a structural o[p-1], complete within the visible output out[:i]
            for p in range(max(1, done), i - L + 1):
                if structural(out[p - 1]):
                    after[out[p - 1]][tuple(out[p:p + L])] += 1
            done = max(done, i - L + 1)
    return rows_hist


def run_set(rows, memrows, m, L, fallback):
    mem = b1.Index()
    for r in memrows:
        for t in r["prompt"] + r["out"]:
            mem.push(t)
    per, stats = [], Counter()
    for r in rows:
        per.append((r["cls"], len(r["out"]), replay(r["prompt"], r["out"], mem, m, L, fallback, stats)))
        for t in r["prompt"] + r["out"]:
            mem.push(t)
    return per, dict(stats)


def cost_of(hist, c):
    return sum(n * (c[r] if r in c else c[16] * r / 16) for r, n in hist.items())


def gains(base, ru, c, boot=0, seed=1):
    """Per class: point gain (speed ratio - 1) and optional bootstrap 90% CI over requests."""
    by = defaultdict(list)
    for (cls, n, hb), (_, _, hr) in zip(base, ru, strict=True):
        by[cls].append((cost_of(hb, c), cost_of(hr, c)))
    res = {}
    rng = random.Random(seed)
    for cls, v in by.items():
        g = sum(a for a, _ in v) / sum(b for _, b in v) - 1
        if boot:
            bs = []
            for _ in range(boot):
                s = [v[rng.randrange(len(v))] for _ in v]
                bs.append(sum(a for a, _ in s) / sum(b for _, b in s) - 1)
            bs.sort()
            res[cls] = (g, bs[int(0.05 * boot)], bs[int(0.95 * boot) - 1], len(v))
        else:
            res[cls] = (g,)
    return res


def tpp(per):
    by = defaultdict(lambda: [0, 0])
    for cls, n, h in per:
        by[cls][0] += n
        by[cls][1] += sum(h.values())
    return {k: v[0] / v[1] for k, v in by.items()}


def checks(curves, base, ru, extra_cls=()):
    """Worst-class gain over the no-drop checks; returns (worst, detail)."""
    det = {}
    for cn in ("C1a", "kv8v512"):
        for cls, (g, *_) in gains(base, ru, curves[cn]).items():
            det[f"{cn}/{cls}"] = g
    for cls, (g, *_) in gains(base, ru, curves["ctx2048"]).items():
        if cls in LONG:
            det[f"ctx2048/{cls}"] = g
    return min(det.values()), det


def main(outpath):
    out = {}
    models = {"q15": "qwen2.5-1.5b-m0", "q3b": "qwen2.5-3b-m0"}
    for mn, mk in models.items():
        A, B = C.load(R + f"b1_traces_{mn}.json"), C.load(R + f"b1_traces_{mn}_B.json")
        meas = curve(R + "verify_cost.txt", mk, 512)
        curves = {"meas512": meas, "C1a": C.curve_c1(meas, 1.05, 0.025),
                  "kv8v512": curve(R + "s5/verify_cost_kv8v.txt", mk, 512),
                  "ctx2048": curve(R + "verify_cost.txt", mk, 2048),
                  "kv8v2048": curve(R + "s5/verify_cost_kv8v.txt", mk, 2048)}
        assert abs(curves["C1a"][2] - 1.05) < 1e-9 and abs(curves["C1a"][4] - 1.10) < 1e-9
        # ---- tune on A
        baseA, _ = run_set(A, B, 2, 1, False)
        grid = {}
        for m in (2, 3, 4):
            for L in (1, 2, 3, 4):
                ruA, st = run_set(A, B, m, L, True)
                g = {k: v[0] for k, v in gains(baseA, ruA, curves["C1a"]).items()}
                worst, det = checks(curves, baseA, ruA)
                score = min(g["json"] / 0.10, g["math"] / 0.05)
                grid[(m, L)] = (worst >= -0.01, score, worst)
                print(f"{mn} A m={m} L={L} feasible={worst >= -0.01} score={score:+.3f} worst={worst:+.4f} "
                      f"C1a json={g['json']:+.4f} math={g['math']:+.4f} chat={g['chat']:+.4f} "
                      f"worst_at={min(det, key=det.get)}", st, flush=True)
                out[f"{mn}/A/m{m}L{L}"] = {"C1a": g, "checks": det, "stats": st}
        feas = [k for k, v in grid.items() if v[0]]
        best = max(feas, key=lambda k: grid[k][1]) if feas else max(grid, key=lambda k: grid[k][2])
        print(f"{mn} TUNED on A: m={best[0]} L={best[1]} (feasible configs: {len(feas)}/12)", flush=True)
        # ---- score on B (and GSM8K D for 3B)
        evals = [("B", B, A)]
        if mn == "q3b":
            evals.append(("gsmD", C.gsm_rows(), []))
        for sn, rows, memrows in evals:
            base, _ = run_set(rows, memrows, 2, 1, False)
            ru, st = run_set(rows, memrows, best[0], best[1], True)
            rec = {"gate": best, "stats": st, "tpp_p1": tpp(base), "tpp_ru1": tpp(ru), "curves": {}}
            for cn, c in curves.items():
                gs = gains(base, ru, c, boot=4000)
                rec["curves"][cn] = gs
                print(f"{mn}/{sn}/{cn} m={best[0]} L={best[1]}: " + " ".join(
                    f"{k}:{v[0]:+.4f}[{v[1]:+.4f},{v[2]:+.4f}]n{v[3]}" for k, v in gs.items()), flush=True)
            print(f"{mn}/{sn} tpp P1 {rec['tpp_p1']} RU1 {rec['tpp_ru1']} {st}", flush=True)
            out[f"{mn}/{sn}"] = rec
    # ---- verdict (pre-registered)
    fails = []
    for mn in models:
        b = out[f"{mn}/B"]["curves"]
        for cls, need in (("json", 0.10), ("math", 0.05)):
            g, lo, hi, n = b["C1a"][cls]
            if g < need or lo <= 0:
                fails.append(f"{mn} B C1a {cls} {g:+.4f} (need >= {need:+.2f}), lb {lo:+.4f}")
        for cn in ("C1a", "kv8v512", "ctx2048"):
            for cls, v in b[cn].items():
                if (cn != "ctx2048" or cls in LONG) and v[0] < -0.01:
                    fails.append(f"{mn} B {cn} {cls} {v[0]:+.4f} < -1%")
    g = out["q3b/gsmD"]["curves"]
    for cn in ("C1a", "kv8v512"):
        if g[cn]["gsm8kD"][0] < -0.01:
            fails.append(f"q3b gsmD {cn} {g[cn]['gsm8kD'][0]:+.4f} < -1%")
    verdict = "KEEP" if not fails else "KILL"
    print("VERDICT", verdict, fails, flush=True)
    out["verdict"] = {"verdict": verdict, "fails": fails}
    json.dump({k: v for k, v in out.items()}, open(outpath, "w"), indent=1, default=list)


if __name__ == "__main__":
    main(sys.argv[1])
