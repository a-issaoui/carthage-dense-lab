#!/usr/bin/env python3
"""N5 G157a: offline speculation study on recorded greedy streams (tools/spec_streams.py), CPU only.

  python3 tools/spec_sim.py STREAMS.json --tm TM.json [--draft-tf DRAFT.json --t-draft MS] [--out OUT.json]

TM.json: {"decode_ms": plain graph decode per token, "verify_ms": {"1": .., "2": .., ...}} (queue 29's vprof rows).
Policies, each simulated token by token on the target's stream (a draft token is accepted iff it equals the target's
greedy token given the accepted prefix, because verification is exact):
  s6        the CLI lookup exactly (native/carthage_native.cpp lookup(): the most recent earlier match of the last
            n-gram over prompt + output, adaptive K from 4, doubling on full acceptance, else acc + 1, up to kmax;
            EVERY step a verify pass, an empty draft a 1-row verify)
  s6_k0     s6, but a step with no draft runs the plain decode graph (decode_ms) instead of a 1-row verify
  longest   the longest earlier repeat of the context's suffix (2..16 tokens) instead of the last n-gram
  draft     the neural draft: K tokens from its teacher-forced argmax (accepted while they match), cost t_draft each
  oracle_k  s6's matches with K chosen per step, with hindsight, for the best tokens per ms of that step
  lookdraft the C ABI's lookup-then-draft (G157c): the --ngram match (0: the longest repeat) at adaptive K, else the draft's next --dk tokens
            (cost t_draft each + t_catchup per draft pass)
  hybrid    an IMPLEMENTABLE controller (G157b): candidates from the n-gram match, the longest repeat and (with
            --draft-tf) the neural draft; each source's per-token acceptance from its own past outcomes only, as the
            Laplace posterior mean (s + 1) / (n + 2) plus UCB1's exploration bonus sqrt(ln(N + 1) / (2 (n + 1)))
            (s accepted of n observed drafted tokens, N over all sources), so a source with few observations is
            still tried; per step the (source, k) with the best expected tokens per ms, E[N] = 1 + sum_j p^j over
            T(k + 1) (+ the draft's k tokens and, when it was not used last pass, one catch-up pass [estimate]), or
            the plain step
And `oracle()` / --oracle: the hindsight optimum over block sizes and proposers (outside review 2026-11-06). With exact
verification the state after a pass is only the stream position, so best[p] = min over (proposer, k) of cost(k) +
best[p + acc + 1], k = 0 the plain step: not implementable (it sees the future), it bounds what a controller over these
proposers can win.
Reports per prompt and in aggregate: tokens per pass, proposal rate, modelled speedup over plain decode."""
import argparse
import json
import math
import sys
from pathlib import Path


def lookup_draft(ctx: list[int], ngram: int, k: int) -> list[int]:
    """The CLI's draft: the most recent earlier match of ctx's last ngram, its continuation up to k tokens."""
    L = len(ctx)
    for s in range(L - ngram - 1, -1, -1):
        if ctx[s:s + ngram] == ctx[L - ngram:L]:
            return ctx[s + ngram:min(L, s + ngram + k)]
    return []


def longest_draft(ctx: list[int], k: int, lo: int = 2, hi: int = 16) -> list[int]:
    """The longest earlier repeat (lo..hi tokens) of ctx's suffix, the most recent occurrence; its continuation."""
    L = len(ctx)
    for n in range(min(hi, L - 1), lo - 1, -1):
        suf = ctx[L - n:]
        for s in range(L - n - 1, -1, -1):
            if ctx[s:s + n] == suf:
                return ctx[s + n:min(L, s + n + k)]
    return []


def _ucb(succ: int, n: int, total: int) -> float:
    """Laplace mean + UCB1 bonus, capped at 1 (the standard bandit estimate: no tuned constant)."""
    return min(1.0, (succ + 1) / (n + 2) + math.sqrt(math.log(total + 1) / (2 * (n + 1))))


def hybrid(prompt: list[int], out: list[int], tm: dict, kmax: int = 7, draft_am: list[int] | None = None,
           t_draft: float = 0.0, t_catchup: float | None = None) -> dict:
    """The implementable controller: no future information; returns the same keys as simulate()."""
    verify = {int(k): v for k, v in tm["verify_ms"].items()}
    catch = t_draft if t_catchup is None else t_catchup  # the draft's catch-up pass when it was not used last pass
    obs = {"ngram": [0, 0], "longest": [0, 0], "draft": [0, 0]}  # [accepted, observed] drafted tokens
    p = {src: 0.5 for src in obs}
    ctx = prompt + out[:1]
    pos, passes, ms, draft_fresh, used = 1, 0, 0.0, False, {"ngram": 0, "longest": 0, "draft": 0, "plain": 0}
    while pos < len(out):
        room = len(out) - pos - 1
        cands = {"ngram": lookup_draft(ctx, 3, kmax)[:room], "longest": longest_draft(ctx, kmax)[:room]}
        if draft_am is not None:
            cands["draft"] = draft_am[pos:pos + min(kmax, room)]
        total = sum(v[1] for v in obs.values())
        p = {src: _ucb(v[0], v[1], total) for src, v in obs.items()}
        best = ("plain", 0, 1.0 / tm["decode_ms"])
        for src, d in cands.items():
            for k in range(1, len(d) + 1):
                en = 1 + sum(p[src] ** j for j in range(1, k + 1))
                cost = verify[k + 1] + (t_draft * k + (0.0 if draft_fresh else catch) if src == "draft" else 0.0)
                if en / cost > best[2]:
                    best = (src, k, en / cost)
        src, k, _ = best
        passes += 1
        used[src] += 1
        if src == "plain":
            ms += tm["decode_ms"]
            ctx += out[pos:pos + 1]
            pos += 1
            draft_fresh = False
            continue
        d = cands[src][:k]
        acc = 0
        while acc < len(d) and d[acc] == out[pos + acc]:
            acc += 1
        ms += verify[k + 1] + (t_draft * k + (0.0 if draft_fresh else catch) if src == "draft" else 0.0)
        obs[src][0] += acc  # observed outcomes: the accepted ones, then the first rejection (if any)
        obs[src][1] += min(len(d), acc + 1)
        draft_fresh = src == "draft"
        ctx += out[pos:pos + acc + 1]
        pos += acc + 1
    n = len(out) - 1
    plain_ms = n * tm["decode_ms"]
    return {"tokens": n, "passes": passes, "tok_per_pass": n / passes if passes else 0.0, "ms": ms,
            "plain_ms": plain_ms, "speedup": plain_ms / ms if ms else 0.0, "used": used}


def simulate(prompt: list[int], out: list[int], tm: dict, policy: str, kmax: int = 8, ngram: int = 3,
             draft_am: list[int] | None = None, t_draft: float = 0.0, t_catchup: float = 0.0, dk: int = 4) -> dict:
    """Passes over the stream under a policy; time from the measured costs (ms)."""
    verify = {int(k): v for k, v in tm["verify_ms"].items()}
    ctx = prompt + out[:1]
    pos, passes, proposals, accepted, ms, kcur = 1, 0, 0, 0, 0.0, min(4, kmax)  # Codex G157c #3: the C ABI's start
    acc_at = [0] * (max(kmax, dk) + 1)  # acceptance by draft position: how often position j was reached and accepted
    tried_at = [0] * (max(kmax, dk) + 1)
    while pos < len(out):
        room = len(out) - pos
        if policy in ("s6", "s6_k0", "oracle_k"):
            draft = lookup_draft(ctx, ngram, kcur if policy != "oracle_k" else kmax)
        elif policy == "longest":
            draft = longest_draft(ctx, kcur)
        elif policy == "lookdraft":  # G157c, the C ABI: the longest repeat (adaptive K), else the draft at fixed dk
            draft = longest_draft(ctx, kcur) if ngram == 0 else lookup_draft(ctx, ngram, kcur)
            src = "lookup" if draft else "draft"
            if not draft and draft_am is not None:
                draft = draft_am[pos:pos + min(dk, room)]
        elif policy == "draft":
            if draft_am is None:
                raise ValueError("the draft policy needs the draft's teacher-forced argmax")
            draft = []
            for j in range(min(kcur, room)):  # teacher-forced: the draft's j-th token is its argmax at pos + j
                draft.append(draft_am[pos + j])  # (only meaningful while the earlier ones were accepted)
        else:
            raise ValueError(policy)
        draft = draft[:max(0, room - 1)] if room >= 1 else []
        acc = 0
        while acc < len(draft) and draft[acc] == out[pos + acc]:
            acc += 1
        if policy == "oracle_k" and draft:  # keep the prefix length with the best tokens per ms for this step
            best = max(range(0, len(draft) + 1),
                       key=lambda k: (min(acc, k) + 1) / verify[k + 1])
            draft, acc = draft[:best], min(acc, best)
        for j in range(len(draft)):
            tried_at[j] += 1
            if j < acc:
                acc_at[j] += 1
        passes += 1
        proposals += bool(draft)
        accepted += acc
        if not draft and policy in ("s6_k0", "oracle_k", "lookdraft"):  # lookdraft: the C ABI's plain decode step
            ms += tm["decode_ms"]
        else:
            drafted = policy == "draft" or (policy == "lookdraft" and src == "draft")
            ms += verify[len(draft) + 1] + (t_draft * len(draft) + t_catchup if drafted and draft else 0.0)
        if (policy in ("s6", "s6_k0", "longest", "draft") or (policy == "lookdraft" and src == "lookup")) and draft:
            kcur = min(kmax, 2 * kcur) if acc == len(draft) else max(1, acc + 1)
        ctx += out[pos:pos + acc + 1]
        pos += acc + 1
    n = len(out) - 1
    plain_ms = n * tm["decode_ms"]
    return {"tokens": n, "passes": passes, "tok_per_pass": n / passes if passes else 0.0,
            "proposal_rate": proposals / passes if passes else 0.0, "accepted": accepted,
            "ms": ms, "plain_ms": plain_ms, "speedup": plain_ms / ms if ms else 0.0,
            "acc_by_pos": [a / t if t else None for a, t in zip(acc_at, tried_at, strict=True)]}


def oracle(prompt: list[int], out: list[int], tm: dict, draft_am: list[int] | None = None, t_draft: float = 0.0,
           kmax: int = 8, sources: tuple[str, ...] = ("ngram", "longest", "draft")) -> tuple[float, float]:
    """(speedup over plain decode, optimal ms) of the hindsight-best schedule."""
    v = {int(k): x for k, x in tm["verify_ms"].items()}
    n = len(out)
    best = [0.0] * (n + 1)
    for p in range(n - 1, 0, -1):
        ctx = prompt + out[:p]
        opts = [(tm["decode_ms"], 1)]  # plain step
        cands = []
        if "ngram" in sources:
            cands.append((lookup_draft(ctx, 3, kmax), 0.0))
        if "longest" in sources:
            cands.append((longest_draft(ctx, kmax), 0.0))
        if "draft" in sources and draft_am is not None:
            cands.append((draft_am[p:p + kmax], t_draft))
        for d, td in cands:
            d = d[:max(0, n - p - 1)]
            acc = 0
            while acc < len(d) and d[acc] == out[p + acc]:
                acc += 1
            for k in range(1, len(d) + 1):
                opts.append((v[k + 1] + td * k, min(acc, k) + 1))
        best[p] = min(c + best[min(n, p + adv)] for c, adv in opts)
    plain = (n - 1) * tm["decode_ms"]
    return plain / best[1] if best[1] else 0.0, best[1]




def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="offline speculation study (N5 G157a)")
    ap.add_argument("streams", type=Path)
    ap.add_argument("--tm", type=Path, required=True)
    ap.add_argument("--draft-tf", type=Path)
    ap.add_argument("--t-draft", type=float, default=0.0, help="the draft's ms per drafted token")
    ap.add_argument("--t-catchup", type=float, default=0.0,
                    help="the draft's ms per draft pass for its catch-up (queue 30's fit: 2.61 ms per token + 2.77 ms)")
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--ngram", type=int, default=3, help="s6 / s6_k0 / oracle_k / lookdraft's n-gram (0: the longest repeat)")
    ap.add_argument("--dk", type=int, default=4, help="lookdraft: the draft model's fixed K (the C ABI's draft_k)")
    ap.add_argument("--oracle", action="store_true", help="also the hindsight optimum per proposer set")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    S, tm = json.loads(a.streams.read_text()), json.loads(a.tm.read_text())
    D = {d["name"]: d["argmax"] for d in json.loads(a.draft_tf.read_text())["argmax"]} if a.draft_tf else {}
    policies = ["s6", "s6_k0", "longest", "oracle_k"] + (["draft", "lookdraft"] if D else []) + ["hybrid"]
    res: dict = {p: {} for p in policies}
    for s in S["streams"]:
        for p in policies:
            res[p][s["name"]] = (hybrid(s["prompt"], s["out"], tm, a.kmax, D.get(s["name"]), a.t_draft, a.t_catchup)
                                 if p == "hybrid" else
                                 simulate(s["prompt"], s["out"], tm, p, a.kmax, a.ngram, draft_am=D.get(s["name"]),
                                          t_draft=a.t_draft, t_catchup=a.t_catchup, dk=a.dk))
    for p in policies:
        tot = sum(r["ms"] for r in res[p].values())
        plain = sum(r["plain_ms"] for r in res[p].values())
        res[p]["_aggregate"] = {"speedup": plain / tot,
                                "tok_per_pass": sum(r["tokens"] for k, r in res[p].items() if k[0] != "_")
                                / sum(r["passes"] for k, r in res[p].items() if k[0] != "_")}
    names = [s["name"] for s in S["streams"]]
    print(f"{'prompt':14s}" + "".join(f"{p:>16s}" for p in policies))
    for n in names + ["_aggregate"]:
        print(f"{n:14s}" + "".join(f"{res[p][n]['speedup']:9.3f}x {res[p][n]['tok_per_pass']:4.2f}t" for p in policies))
    if a.oracle:
        for srcs in (("ngram",), ("ngram", "longest"), ("ngram", "longest", "draft") if D else ("ngram", "longest")):
            tot = sum(oracle(s["prompt"], s["out"], tm, D.get(s["name"]), a.t_draft, a.kmax, srcs)[1] for s in S["streams"])
            plain = sum((len(s["out"]) - 1) * tm["decode_ms"] for s in S["streams"])
            res[f"oracle:{'+'.join(srcs)}"] = {"_aggregate": {"speedup": plain / tot}}
            print(f"oracle {'+'.join(srcs):22s} {plain / tot:6.3f}x")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
