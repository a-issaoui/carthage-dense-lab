"""X5 B1 step 2: replay exact proposal sources over recorded greedy traces (research/x5/b1_traces.py).

Verification is exact (the engine keeps the longest draft prefix equal to its own greedy tokens), so for a recorded
greedy output the accepted length of any draft is known without the GPU: the replay gives exact tokens per pass.
The time per pass is CALCULATED from the verify cost of R rows relative to one row (COST below, from S5's measured
GEMV efficiency: 79% of the bandwidth at 1-3 rows, 47% at 8, 28% at 16) and is replaced by measured costs before any
claim. Proposers (all non-learned, zero-weight, inference-only scope):

  P0 lookup   the shipped S6 rule: last 3 tokens matched at their most recent earlier occurrence, adaptive k <= 8
  P1 suffix   longest suffix match (up to 16 tokens, at least 2) over the context, most recent occurrence, adaptive
              k <= KMAX
  P2 tree     P1's matched suffix lengths, up to W distinct continuations (one per earlier occurrence, longest
              matches first), verified together as a token tree of at most R rows; the longest accepted branch wins
  P3 history  P2 over the context plus every earlier request's prompt and output (a server's cross-request corpus)

  python3 research/x5/b1_replay.py research/x5/results/b1_traces_q15.json
"""
import json
import sys
from collections import defaultdict

COST = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.05, 8: 1.68, 16: 2.82}  # calculated: 0.79 / efficiency(R)


def cost(r):
    ks = sorted(COST)
    for a, b in zip(ks, ks[1:], strict=False):
        if a <= r <= b:
            return COST[a] + (COST[b] - COST[a]) * (r - a) / (b - a)
    return COST[ks[-1]] * r / ks[-1]


class Index:
    """Positions of every m-gram (m = 1..MAXM) in a growing token list; values: end positions (exclusive)."""
    MAXM = 16

    def __init__(self):
        self.toks = []
        self.pos = defaultdict(list)

    def push(self, t):
        self.toks.append(t)
        n = len(self.toks)
        for m in range(1, min(self.MAXM, n) + 1):
            self.pos[tuple(self.toks[n - m:n])].append(n)

    def match_len(self, suffix, exclude_end=None):
        """Length of the longest suffix of `suffix` that occurs earlier (ending before exclude_end)."""
        for m in range(min(self.MAXM, len(suffix)), 0, -1):
            if any(e != exclude_end for e in self.pos.get(tuple(suffix[len(suffix) - m:]), ())):
                return m
        return 0

    def continuations(self, suffix, w, k, minm=2, exclude_end=None):
        """Up to w distinct continuations (each <= k tokens) after earlier occurrences of the longest suffixes."""
        out, seen = [], set()
        for m in range(min(self.MAXM, len(suffix)), minm - 1, -1):
            for end in reversed(self.pos.get(tuple(suffix[len(suffix) - m:]), ())):
                if end == exclude_end:
                    continue
                c = tuple(self.toks[end:end + k])
                if c and c not in seen:
                    seen.add(c)
                    out.append(c)
                    if len(out) >= w:
                        return out
            if out:
                return out  # only the longest matching suffix length that has continuations
        return out


def trie_rows(branches):
    nodes = set()
    for b in branches:
        for i in range(1, len(b) + 1):
            nodes.add(b[:i])
    return len(nodes)


def replay(prompt, out, kind, kmax=8, w=1, rbudget=8, hist=None):
    """Returns (tokens emitted, calculated cost in one-row passes, passes)."""
    ctx = Index()
    for t in prompt:
        ctx.push(t)
    i, tcost, passes, kcur = 0, 0.0, 0, min(4, kmax)
    while i < len(out):
        # the token out[i] is produced by this pass; drafts guess out[i+1 ..]
        ctx.push(out[i])
        room = len(out) - i - 1
        want = min(kcur, room)
        if kind == "matchlen":  # P4: draft length from the match length alone (calibrated by the replay: 2m, <= kmax)
            want = min(kmax, room, 2 * ctx.match_len(ctx.toks[-16:], exclude_end=len(ctx.toks)))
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
            # keep the tree inside the row budget: drop the last branches until the trie fits (row 0 = cur)
            while len(drafts) > 1 and 1 + trie_rows(drafts) > rbudget:
                drafts.pop()
            if 1 + trie_rows(drafts) > rbudget:
                drafts = [drafts[0][:rbudget - 1]]
            truth = out[i + 1:i + 1 + want]
            acc = 0
            for d in drafts:
                a = 0
                while a < len(d) and a < len(truth) and d[a] == truth[a]:
                    a += 1
                acc = max(acc, a)
            rows = 1 + trie_rows(drafts)
            full = acc == max(len(d) for d in drafts)
            kcur = min(kmax, 2 * kcur) if full else max(1, acc + 1)
        else:
            acc, rows = 0, 1
        for j in range(acc):
            ctx.push(out[i + 1 + j])
        i += 1 + acc
        tcost += cost(rows)
        passes += 1
    return len(out), tcost, passes


# label, proposer, max draft length, branches, row budget, cross-request history
CONFIGS = [("P0 lookup k8", "lookup", 8, 1, 9, False),
           ("P1 suffix k8", "suffix", 8, 1, 9, False),
           ("P1 suffix k16", "suffix", 16, 1, 17, False),
           ("P2 tree w4 R8", "suffix", 8, 4, 8, False),
           ("P2 tree w4 R16", "suffix", 16, 4, 16, False),
           ("P3 hist w4 R16", "suffix", 16, 4, 16, True),
           ("P4 mlen k16", "matchlen", 16, 1, 17, False),
           ("P4 mlen w4 R16 h", "matchlen", 16, 4, 16, True)]


def load_cost(spec):
    """'model:ctx' -> the measured curve from results/verify_cost.txt (rel per R); 'target' -> the kernel target
    (calculated: weights read once for R <= 16, DP4A-bound past ~18 rows, verify attention sharing K/V reads)."""
    if spec == "target":
        return {r: 1.0 + 0.02 * (r - 1) for r in range(1, 17)}
    if spec == "target-sum":  # no compute / memory overlap: + one row of DP4A work (0.075 of a pass, 1.5B) per extra row
        return {r: 1.0 + 0.075 * (r - 1) for r in range(1, 17)}
    model, ctx = spec.split(":")
    for line in open(__file__.rsplit("/", 1)[0] + "/results/verify_cost.txt"):
        m, j = line.split(" ", 1)
        d = json.loads(j)
        if m == model and d["ctx"] == int(ctx):
            return {v["R"]: max(1.0, v["rel"]) for v in d["verify"]}
    raise SystemExit(f"no measured curve for {spec}")


def main(path):
    rows = json.loads(open(path).read())["rows"]
    classes = sorted({r["cls"] for r in rows}, key=lambda c: [r["cls"] for r in rows].index(c))
    res = {}
    for label, kind, kmax, w, rbudget, use_hist in CONFIGS:
        hist = Index() if use_hist else None
        per = defaultdict(lambda: [0, 0.0, 0])
        for r in rows:
            n, tc, ps = replay(r["prompt"], r["out"], kind, kmax, w, rbudget, hist)
            p = per[r["cls"]]
            p[0] += n; p[1] += tc; p[2] += ps
            if hist is not None:
                for t in r["prompt"] + r["out"]:
                    hist.push(t)
        res[label] = {k: {"tokens": v[0], "tok_per_pass": round(v[0] / v[2], 2), "speedup_calc": round(v[0] / v[1], 2)}
                      for k, v in per.items()}
    print(f"{'config':16s} " + " ".join(f"{c:>15s}" for c in classes))
    for label in res:
        print(f"{label:16s} " + " ".join(f"{res[label][c]['tok_per_pass']:6.2f} x{res[label][c]['speedup_calc']:5.2f}  "
                                       for c in classes))
    print("cells: tokens per pass, then calculated speedup over plain decode (cost model COST)")
    return res


if __name__ == "__main__":
    if len(sys.argv) > 3:
        COST.clear()
        COST.update(load_cost(sys.argv[3]))
        print("cost curve:", sys.argv[3])
    r = main(sys.argv[1])
    if len(sys.argv) > 2:
        open(sys.argv[2], "w").write(json.dumps(r, indent=1))
