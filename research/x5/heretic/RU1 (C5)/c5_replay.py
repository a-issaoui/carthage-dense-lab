"""C5 hostile screen: P1 chain vs P1 + fallback candidate set (calculator H13, self-corpus H10, perfect oracle).

Exact replay over recorded greedy traces: tokens per pass are exact; time is CALCULATED from a cost curve c(R).
Modes:
  P1            P1 suffix chain (context only, longest 2..16-token suffix match, adaptive k <= 15) = c1_replay 'none'
  silent        C5 as written: P1 first; only when P1 has no draft, a 1..W-branch fallback set within RMAX rows
  add           P1 chain plus fallback branches beside it (tree) whenever the total stays within RMAX rows
  oracle-silent ceiling: when P1 is silent, the true next RMAX-1 tokens are proposed (any proposer, any source)
  oracle-add    ceiling: whenever P1's chain fails at its first token (or is silent), a perfect branch fills the
                rows left in RMAX
"""
import json
import re
import sys
from collections import defaultdict

sys.path.insert(0, "/home/anarchy/Dev/nvidia/research/x5")
import b1_replay as b1  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

TK = Tokenizer.from_file("/models/carthage-archive/models/Qwen2.5-1.5B-Instruct/tokenizer.json")
KMAX, MAXM, MINM = 15, 16, 2
EXPR = re.compile(r"([0-9\.\,\s\+\-\*/×x÷\(\)\$%]*[0-9\)])\s*=\s*$")


def curve_meas(model, ctx=512, path="/home/anarchy/Dev/nvidia/research/x5/results/verify_cost.txt"):
    for line in open(path):
        m, j = line.split(" ", 1)
        d = json.loads(j)
        if m == model and d["ctx"] == ctx:
            return {v["R"]: max(1.0, v["rel"]) for v in d["verify"]}
    raise SystemExit(model)


def curve_c1(meas, c2, slope):
    """C1 hypothesis: c(2..4) = c2 + slope*(R-2); above 4 the measured curve shifted down by the same amount."""
    c = {1: 1.0}
    for r in (2, 3, 4):
        c[r] = c2 + slope * (r - 2)
    shift = meas[4] - c[4]
    for r in range(5, 17):
        c[r] = max(c[4], meas[r] - shift)
    return c


def costf(c):
    return lambda r: c[r] if r in c else c[16] * r / 16


def p1_draft(ctx, want):
    sfx = ctx.toks[-MAXM:]
    for m in range(min(MAXM, len(sfx)), MINM - 1, -1):
        for end in reversed(ctx.pos.get(tuple(sfx[len(sfx) - m:]), ())):
            if end != len(ctx.toks) and end < len(ctx.toks):
                return list(ctx.toks[end:end + want])
    return []


_PIECE = {}


def piece(t):
    if t not in _PIECE:
        _PIECE[t] = TK.decode([t])
    return _PIECE[t]


def calc_branches(toks, L):
    """H13: if the decoded text ends with '<arithmetic expression> =', propose the result in up to 4 formats."""
    last = piece(toks[-1])
    if not (last.rstrip().endswith("=") and last.strip()) and not (last == " " and len(toks) > 1
                                                                    and piece(toks[-2]).endswith("=")):
        return []
    tail = TK.decode(toks[-40:])
    m = EXPR.search(tail)
    if not m:
        return []
    e = m.group(1).replace("$", "").replace("×", "*").replace("÷", "/").replace("%", "/100")
    e = re.sub(r"(?<=\d),(?=\d{3})", "", e)
    e = re.sub(r"(?<=[\d\)])\s*x\s*(?=[\d\(])", "*", e)
    e = e.strip().lstrip("+-*/ ,.")
    if not e or not re.fullmatch(r"[0-9\.\s\+\-\*/\(\)]+", e) or not re.search(r"[\+\-\*/]", e):
        return []
    try:
        v = eval(e, {"__builtins__": {}}, {})  # digits and operators only (checked above)
    except Exception:
        return []
    if not isinstance(v, (int, float)) or abs(v) > 1e12:
        return []
    if abs(v - round(v)) < 1e-9:
        s = [str(int(round(v)))]
        if abs(v) >= 1000:
            s.append(f"{int(round(v)):,}")
    else:
        s = [f"{v:.2f}".rstrip("0").rstrip("."), f"{v:.2f}"]
    out = []
    for pre in (" ", " $") if tail.endswith("=") else ("", "$"):
        for x in s:
            b = tuple(TK.encode(pre + x, add_special_tokens=False).ids[:L])
            if b and b not in out:
                out.append(b)
    return out


def corpus_branches(ctx, mem, w, L):
    """H10: up to w distinct continuations after the longest suffix (2..16) found in the self-corpus memory."""
    if mem is None:
        return []
    sfx = ctx.toks[-MAXM:]
    return mem.continuations(sfx, w, L)


def accepted(branches, truth):
    acc = 0
    for d in branches:
        a = 0
        while a < len(d) and a < len(truth) and d[a] == truth[a]:
            a += 1
        acc = max(acc, a)
    return acc


def replay(prompt, out, mem, cost, mode, rmax, w, use_calc, stats):
    ctx = b1.Index()
    for t in prompt:
        ctx.push(t)
    i, tcost, passes, kcur = 0, 0.0, 0, 4
    while i < len(out):
        ctx.push(out[i])
        room = len(out) - i - 1
        want = min(kcur, room)
        d = p1_draft(ctx, want) if want > 0 else []
        truth = out[i + 1:i + 1 + max(room, 0)]
        a1 = accepted([d], truth) if d else 0
        branches = [tuple(d)] if d else []
        extra = []
        if room > 0 and mode != "P1":
            free = rmax - 1 - len(d)  # rows left for fallback branches
            fire = (not d) if mode in ("silent", "oracle-silent") else (free > 0)
            if fire and free > 0:
                stats["fire"] += 1
                if mode.startswith("oracle"):
                    if mode == "oracle-silent" or a1 == 0:
                        extra = [tuple(truth[:free])]
                else:
                    L = free
                    if use_calc:
                        extra += calc_branches(ctx.toks, L)
                    extra += [c for c in corpus_branches(ctx, mem, w, L) if c not in extra]
                    extra = [c for c in extra if c not in branches]
                    # keep the whole trie inside rmax rows
                    while extra and 1 + b1.trie_rows(branches + extra) > rmax:
                        extra.pop()
        allb = branches + extra
        acc = accepted(allb, truth) if allb else 0
        rows = 1 + (b1.trie_rows(allb) if allb else 0)
        if not allb:
            stats["silent"] += 1
        if extra:
            stats["extra_passes"] += 1
            stats["extra_rows"] += rows - (1 + len(d))
            if acc > a1:
                stats["extra_wins"] += 1
                stats["extra_tokens"] += acc - a1
        if d:
            kcur = min(KMAX, 2 * kcur) if a1 == len(d) else max(1, a1 + 1)
        for j in range(acc):
            ctx.push(out[i + 1 + j])
        i += 1 + acc
        tcost += cost(rows)
        passes += 1
    return len(out), tcost, passes


def run(rows, mem_rows, cost, mode, rmax=4, w=3, use_calc=True, grow=True, cls_key="cls"):
    mem = b1.Index() if mem_rows is not None else None
    if mem is not None:
        for r in mem_rows:
            for t in r["prompt"] + r["out"]:
                mem.push(t)
    per = defaultdict(lambda: [0, 0.0, 0])
    stats = defaultdict(int)
    for r in rows:
        n, tc, ps = replay(r["prompt"], r["out"], mem, cost, mode, rmax, w, use_calc, stats)
        p = per[r[cls_key]]
        p[0] += n
        p[1] += tc
        p[2] += ps
        if mem is not None and grow:
            for t in r["prompt"] + r["out"]:
                mem.push(t)
    return {k: (v[0] / v[2], v[0] / v[1]) for k, v in per.items()}, dict(stats)


def load(path):
    return json.load(open(path))["rows"]


def gsm_rows():
    ids = json.load(open("/home/anarchy/Dev/nvidia/reports/baselines/gsm8k_D_ids.json"))
    rows = []
    for line in open("/home/anarchy/Dev/nvidia/research/x5/results/bon/q3b_D.jsonl"):
        x = json.loads(line)
        rows.append({"cls": "gsm8kD", "prompt": ids[x["item"]], "out": x["ids"][0]})
    return rows


if __name__ == "__main__":
    R = "/home/anarchy/Dev/nvidia/research/x5/results/"
    sets = {
        "q15": (load(R + "b1_traces_q15.json"), load(R + "b1_traces_q15_B.json"), "qwen2.5-1.5b-m0"),
        "q3b": (load(R + "b1_traces_q3b.json"), load(R + "b1_traces_q3b_B.json"), "qwen2.5-3b-m0"),
    }
    res = {}
    only_model, only_set = sys.argv[2], sys.argv[3]
    for name, (A, B, model) in sets.items():
        if name != only_model:
            continue
        meas = curve_meas(model)
        curves = {"meas512": meas, "C1a(1.05)": curve_c1(meas, 1.05, 0.025), "C1b(1.10)": curve_c1(meas, 1.10, 0.025)}
        evals = [("A", A, B), ("B", B, A)]  # corpus = the other set, then grows with the scored set
        if name == "q3b":
            G = gsm_rows()
            evals.append(("gsmD", G, []))  # corpus = earlier GSM8K outputs only (grows)
        for setname, rows, memrows in evals:
            if setname != only_set:
                continue
            for cname, c in curves.items():
                cf = costf(c)
                base, st0 = run(rows, None, cf, "P1")
                for mode, rmax in (("silent", 4), ("silent", 6), ("add", 4), ("add", 6),
                                   ("oracle-silent", 4), ("oracle-silent", 6), ("oracle-add", 4), ("oracle-add", 6)):
                    r, st = run(rows, None if mode.startswith("oracle") else memrows, cf, mode, rmax)
                    key = f"{name}/{setname}/{cname}/{mode}/R{rmax}"
                    res[key] = {k: {"tpp_p1": round(base[k][0], 3), "tpp": round(r[k][0], 3),
                                    "gain_vs_p1": round(r[k][1] / base[k][1] - 1, 4), "p1_speedup": round(base[k][1], 3)}
                                for k in r}
                    res[key]["_stats"] = st
                    print(key, " ".join(f"{k}:{v['gain_vs_p1']:+.3f}" for k, v in res[key].items() if k != "_stats"),
                          st, flush=True)
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "c5_out.json", "w"), indent=1)
