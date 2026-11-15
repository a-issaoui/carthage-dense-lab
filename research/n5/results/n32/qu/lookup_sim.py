"""lookup_sim.py TRACE.jsonl: replay lookup policies over the exact token streams of an E2E row (N5 G374 a / G387).

Exact greedy makes the token stream independent of the draft policy, so any policy replays offline: the draft is
the capi_dense suffix rule (ngram 0), acceptance is equality with the recorded stream, and time is priced with the
pass costs measured in the same trace (median ms by rows; plain = rows 1).
"""
import gzip
import json
import statistics
import sys
from collections import defaultdict
from typing import Callable

def match(ctx: list[int]) -> tuple[int, int]:
    """capi_dense X5 B1 P1: the longest earlier repeat (2..16) of ctx's suffix, the most recent on ties -> (len, at)."""
    C, best, at = len(ctx), 1, -1
    last = ctx[C - 1]
    for end in range(C - 1, 0, -1):
        if ctx[end - 1] != last:
            continue
        m = 1
        while m < 16 and end - 1 - m >= 0 and ctx[end - 1 - m] == ctx[C - 1 - m]:
            m += 1
        if m > best:
            best, at = m, end
            if best >= 16:
                break
    return best, at


def replay(req: dict, kfun: Callable[[int, int], int], adapt: bool, cost: dict[int, float], stats: dict) -> float:
    """One request under a policy: kfun(K state, match length) -> drafts wanted (0 = plain step)."""
    ctx = list(req["prompt"])
    out = req["out"]
    i, t, lk = 0, 0.0, 4  # out[i] is cur: emitted, not yet in the cache
    while i < len(out) - 1:
        ctx.append(out[i])
        mlen, at = match(ctx)
        want = min(kfun(lk, mlen) if at >= 0 else 0, len(out) - 1 - i - 1, 15)
        draft = ctx[at:at + want] if at >= 0 and want > 0 else []
        if not draft:
            t += cost[1]
            stats["plain"] += 1
            i += 1
            continue
        truth = out[i + 1:i + 1 + len(draft)]
        acc = 0
        while acc < len(draft) and acc < len(truth) and draft[acc] == truth[acc]:
            acc += 1
        t += cost[len(draft) + 1]
        stats["passes"] += 1
        stats["acc"] += acc
        stats[("m", min(mlen, 16), len(draft))].append(acc)
        if adapt:
            lk = min(15, 2 * lk) if acc == len(draft) else max(1, acc + 1)
        ctx.extend(out[i + 1:i + 1 + acc])
        i += acc + 1
    return t


def costs(reqs: list[dict]) -> dict[int, float]:
    by = defaultdict(list)
    for r in reqs:
        for rows, _, _, ms in r["events"]:
            by[rows].append(ms)
    med = {k: statistics.median(v) for k, v in by.items()}
    for rows in range(1, 17):  # a class the trace did not see: interpolate between its neighbours
        if rows not in med:
            lo = max(k for k in med if k < rows)
            hi = min((k for k in med if k > rows), default=lo)
            med[rows] = med[lo] if hi == lo else med[lo] + (med[hi] - med[lo]) * (rows - lo) / (hi - lo)
    print("pass ms by rows [median, n]: " + ", ".join(f"{k}: {med[k]:.0f} ({len(by[k])})" for k in sorted(med)))
    return med


def run(name: str, reqs: list[dict], kfun: Callable[[int, int], int], adapt: bool, cost: dict[int, float]) -> dict:
    stats: dict = defaultdict(list)
    stats.update(plain=0, passes=0, acc=0)
    t = sum(replay(r, kfun, adapt, cost, stats) for r in reqs)
    print(f"{name:34s} decode {t / 1e3:7.1f} s  plain {stats['plain']:5d}  passes {stats['passes']:5d}  "
          f"accepted {stats['acc']:5d}")
    return stats


if __name__ == "__main__":
    opener = gzip.open if sys.argv[1].endswith(".gz") else open
    reqs = [json.loads(ln) for ln in opener(sys.argv[1], "rt")]
    reqs = [r for r in reqs if len(r["out"]) > 1]
    cost = costs(reqs)
    measured = sum(ms for r in reqs for _, _, _, ms in r["events"])
    print(f"requests {len(reqs)}, output tokens {sum(len(r['out']) for r in reqs)}, measured decode {measured / 1e3:.1f} s")
    run("plain", reqs, lambda lk, m: 0, False, cost)
    blind = run("blind adaptive (the server's)", reqs, lambda lk, m: lk, True, cost)
    for T in (3, 4, 6, 8, 12, 16):
        run(f"adaptive, match >= {T}", reqs, lambda lk, m, T=T: lk if m >= T else 0, True, cost)
    for T in (4, 6, 8, 12, 16):
        run(f"15 drafts at match >= {T}, else none", reqs, lambda lk, m, T=T: 15 if m >= T else 0, False, cost)
    for T in (6, 8, 12, 16):
        run(f"15 at match >= {T}, else adaptive", reqs, lambda lk, m, T=T: 15 if m >= T else lk, True, cost)
    orc = [0.0, 0, 0]  # the bound: the draft is exactly what would be accepted, taken only when it pays
    for r in reqs:
        ctx, out, i = list(r["prompt"]), r["out"], 0
        while i < len(out) - 1:
            ctx.append(out[i])
            _, at = match(ctx)
            acc = 0
            while at >= 0 and acc < 15 and at + acc < len(ctx) and i + 1 + acc < len(out) - 1 and ctx[at + acc] == out[i + 1 + acc]:
                acc += 1
            if acc and (acc + 1) * cost[1] > cost[acc + 1]:
                orc = [orc[0] + cost[acc + 1], orc[1] + 1, orc[2] + acc]
                ctx.extend(out[i + 1:i + 1 + acc])
                i += acc + 1
            else:
                orc[0] += cost[1]
                i += 1
    print(f"{'oracle (bound)':34s} decode {orc[0] / 1e3:7.1f} s  passes {orc[1]:5d}  accepted {orc[2]:5d}")
    print("blind: mean accepted by match length (drafts >= 8 only): " + ", ".join(
        f"{m}: {statistics.mean(v):.1f} ({len(v)})" for m in range(2, 17)
        if (v := [a for (k, vv) in blind.items() if isinstance(k, tuple) and k[1] == m and k[2] >= 8 for a in vv])))
