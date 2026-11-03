"""CPU-only ceiling for ValuSpec-style pre-verification tree pruning on Carthage's measured verify-cost curve.

ValuSpec (arXiv 2610.31338) filters branches of a candidate tree before target verification. The best ANY filter can
do is an oracle that keeps exactly the accepted path: rows = 1 + accepted (no rejected rows verified), with the same
accepted length. We replay the repo's exact traces (copy of research/x5/b1_replay.py) and compare, under the measured
qwen2.5-1.5b-m0:512 curve, the speedup of each proposer with its real tree vs the oracle-pruned tree.
"""
import sys

sys.dont_write_bytecode = True
import b1_replay_copy as B  # noqa: E402  (a copy in this scratch dir; the repo stays untouched)
from collections import defaultdict  # noqa: E402
import json  # noqa: E402

ORACLE = {"on": False}
_orig_trie_rows = B.trie_rows


def replay_oracle(prompt, out, kind, kmax=8, w=1, rbudget=8, hist=None):
    """B.replay with rows replaced by 1 + acc when ORACLE is on (same proposals, same acceptance, same adaptation)."""
    ctx = B.Index()
    for t in prompt:
        ctx.push(t)
    i, tcost, passes, kcur = 0, 0.0, 0, min(4, kmax)
    while i < len(out):
        ctx.push(out[i])
        room = len(out) - i - 1
        want = min(kcur, room)
        drafts = []
        if want > 0:
            sfx = ctx.toks[-16:]
            if kind == "lookup":
                drafts = ctx.continuations(sfx[-3:], 1, want, minm=3, exclude_end=len(ctx.toks))
            else:
                drafts = ctx.continuations(sfx, w, want, exclude_end=len(ctx.toks))
                if hist is not None and len(drafts) < w:
                    drafts += [c for c in hist.continuations(sfx, w - len(drafts), want) if c not in drafts]
        if drafts:
            while len(drafts) > 1 and 1 + B.trie_rows(drafts) > rbudget:
                drafts.pop()
            if 1 + B.trie_rows(drafts) > rbudget:
                drafts = [drafts[0][:rbudget - 1]]
            truth = out[i + 1:i + 1 + want]
            acc = 0
            for d in drafts:
                a = 0
                while a < len(d) and a < len(truth) and d[a] == truth[a]:
                    a += 1
                acc = max(acc, a)
            rows = 1 + B.trie_rows(drafts)
            full = acc == max(len(d) for d in drafts)
            kcur = min(kmax, 2 * kcur) if full else max(1, acc + 1)
            if ORACLE["on"]:
                rows = 1 + acc
        else:
            acc, rows = 0, 1
        for j in range(acc):
            ctx.push(out[i + 1 + j])
        i += 1 + acc
        tcost += B.cost(rows)
        passes += 1
    return len(out), tcost, passes


def run(rows, label, kind, kmax, w, rbudget, use_hist):
    hist = B.Index() if use_hist else None
    per = defaultdict(lambda: [0, 0.0, 0])
    for r in rows:
        n, tc, ps = replay_oracle(r["prompt"], r["out"], kind, kmax, w, rbudget, hist)
        p = per[r["cls"]]
        p[0] += n
        p[1] += tc
        p[2] += ps
        if hist is not None:
            for t in r["prompt"] + r["out"]:
                hist.push(t)
    return {c: (v[0] / v[2], v[0] / v[1]) for c, v in per.items()}


def main():
    rows = json.loads(open(sys.argv[1]).read())["rows"]
    B.COST.clear()
    B.COST.update(B.load_cost(sys.argv[2]))
    classes = list(dict.fromkeys(r["cls"] for r in rows))
    cfgs = [("P1 suffix k16", "suffix", 16, 1, 17, False),
            ("P2 tree w4 R16", "suffix", 16, 4, 16, False),
            ("P3 hist w4 R16", "suffix", 16, 4, 16, True)]
    print("cost curve", sys.argv[2])
    print(f"{'config':26s} " + " ".join(f"{c:>15s}" for c in classes))
    for label, *cfg in cfgs:
        for on in (False, True):
            ORACLE["on"] = on
            res = run(rows, label, *cfg)
            tag = label + (" +oracle-prune" if on else "")
            print(f"{tag:26s} " + " ".join(f"{res[c][0]:6.2f} x{res[c][1]:5.2f}  " for c in classes), flush=True)
    print("cells: tokens per pass, calculated speedup over plain decode under the measured curve")


if __name__ == "__main__":
    main()
