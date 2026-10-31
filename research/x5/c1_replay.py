"""X5 idea 1 (PLAN item 6), CPU screen: collective continuation memory, an exact cross-request draft source.

The P1 suffix proposer (longest suffix match, 2..16 tokens, adaptive k <= 15) searches the request's own context;
C1 also searches a memory of every earlier request's prompt and output, and drafts from whichever source has the
longer match (the request's context wins ties). Drafts are verified exactly, so for a recorded greedy output the
accepted length of each draft is known without the GPU: tokens per pass is exact; the speedup over plain decode is
CALCULATED from a verify cost curve (measured curve from results/verify_cost.txt, or the S5a kernel target).

Memories replayed:
  none       P1 alone (the baseline)
  same-set   the earlier requests of the same trace file, in recorded order
  A-then-B   all of trace set A first, then set B's earlier requests; only set B is scored (a held-out set whose
             files, passages and questions differ from A's: a stand-in for "other sessions on other inputs")

Gate (PLAN item 6): build only with >= +10% measured over P1; this screen only decides whether to measure.

  python3 research/x5/c1_replay.py SET_A.json SET_B.json [model:ctx | target]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_replay as b1  # noqa: E402

KMAX, MAXM, MINM = 15, 16, 2


def draft(ctx, mem, want):
    """Continuation (<= want tokens) after the most recent earlier occurrence of the longest suffix (2..16 tokens) of
    ctx, searched in ctx (excluding the suffix itself) and then mem; the longer match wins, ctx on ties."""
    sfx = ctx.toks[-MAXM:]
    for m in range(min(MAXM, len(sfx)), MINM - 1, -1):
        key = tuple(sfx[len(sfx) - m:])
        for idx, excl in ((ctx, len(ctx.toks)), (mem, None)):
            if idx is None:
                continue
            for end in reversed(idx.pos.get(key, ())):
                if end != excl and end < len(idx.toks):
                    return idx.toks[end:end + want], idx is mem
    return [], False


def replay(prompt, out, mem, cost):
    ctx = b1.Index()
    for t in prompt:
        ctx.push(t)
    i, tcost, passes, kcur, from_mem, acc_mem = 0, 0.0, 0, 4, 0, 0
    while i < len(out):
        ctx.push(out[i])
        want = min(kcur, len(out) - i - 1)
        d, used_mem = draft(ctx, mem, want) if want > 0 else ([], False)
        acc = 0
        while acc < len(d) and d[acc] == out[i + 1 + acc]:
            acc += 1
        if d:
            kcur = min(KMAX, 2 * kcur) if acc == len(d) else max(1, acc + 1)
            from_mem += used_mem
            acc_mem += acc if used_mem else 0
        for j in range(acc):
            ctx.push(out[i + 1 + j])
        i += 1 + acc
        tcost += cost(1 + len(d))
        passes += 1
    return len(out), tcost, passes, from_mem, acc_mem


def score(rows, mem_rows, mode, cost):
    """mode: none | grow (memory = mem_rows, then each scored request is added after it runs)."""
    mem = None
    if mode != "none":
        mem = b1.Index()
        for r in mem_rows:
            for t in r["prompt"] + r["out"]:
                mem.push(t)
    per = defaultdict(lambda: [0, 0.0, 0, 0, 0])
    for r in rows:
        res = replay(r["prompt"], r["out"], mem, cost)
        p = per[r["cls"]]
        for k, v in enumerate(res):
            p[k] += v
        if mem is not None:
            for t in r["prompt"] + r["out"]:
                mem.push(t)
    return {c: {"tokens": v[0], "tok_per_pass": round(v[0] / v[2], 2), "speedup_calc": round(v[0] / v[1], 2),
                "mem_drafts": v[3], "mem_accepted": v[4]} for c, v in per.items()}


def main(a_path, b_path, spec):
    b1.COST.clear()
    b1.COST.update(b1.load_cost(spec))
    A = json.loads(Path(a_path).read_text())["rows"]
    B = json.loads(Path(b_path).read_text())["rows"]
    res = {"curve": spec,
           "B none": score(B, [], "none", b1.cost),
           "B same-set": score(B, [], "grow", b1.cost),
           "B A-then-B": score(B, A, "grow", b1.cost),
           "A none": score(A, [], "none", b1.cost),
           "A same-set": score(A, [], "grow", b1.cost)}
    classes = list(res["B none"])
    print(f"cost curve {spec}; cells: tokens/pass  calc speedup over plain  (gain over P1 'none')")
    print(f"{'':12s} " + " ".join(f"{c:>24s}" for c in classes))
    for k in ("A none", "A same-set", "B none", "B same-set", "B A-then-B"):
        base = res[k.split()[0] + " none"]
        print(f"{k:12s} " + " ".join(
            f"{res[k][c]['tok_per_pass']:6.2f} x{res[k][c]['speedup_calc']:5.2f} ({res[k][c]['speedup_calc'] / base[c]['speedup_calc'] - 1:+6.1%})"
            for c in classes))
    return res


if __name__ == "__main__":
    out = main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "qwen2.5-1.5b-m0:512")
    Path(__file__).resolve().parent.joinpath("results", f"c1_replay_{Path(sys.argv[1]).stem}.json").write_text(json.dumps(out, indent=1))
