"""X5 idea 2 (PLAN gated item "best-of-n at equal wall time"), quality half: does a majority vote over N sampled
answers beat the greedy answer on GSM8K set D, on the same model?

Per item: one greedy answer and N sampled answers (temperature T, top_p P, seeds 1..N), each generated with the pinned
set D token-id prompt (4-shot chain of thought, reports/baselines/gsm8k_D_ids.json), at most 256 tokens, stopped at
the first continuation marker (gsm8k_eval.STOP: the scorer cuts there anyway) or EOS, and scored by gsm8k_eval.extract
as the baselines are. maj@N = the most common extracted answer (ties: the earliest sample's). One JSON line per item to
OUT (resumable: items already in OUT are skipped); `score` prints greedy vs maj@k for k = 1, 2, 4, 8 with a paired
bootstrap 95% interval and the generated-token counts (the cost half is calculated from the batched benchmark).

Gate (PLAN): maj@8 >= greedy + 3 points, at <= 1.5x greedy wall time (the latter needs a batched sampled path).

  python3 tools/measuring_lock.py run -- python3 research/x5/bon_gsm8k.py run CBIN OUT [N] [T] [P]
  python3 research/x5/bon_gsm8k.py score OUT
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench/baselines"))
from tools import gsm8k_eval  # noqa: E402

MAX_NEW, EOS = 256, [151643, 151645]


def gen(e, tk, ids, seed, temp, top_p):
    """(answer, token count, token ids, chosen-token logprobs, top-5 [id, logprob] per step; greedy: no logprobs)."""
    toks, text, lps, tops = [], [], [], []

    def on(t, lp=0.0, top=()):
        toks.append(t)
        lps.append(round(lp, 4))
        tops.append([[i, round(v, 3)] for i, v in top])
        text.append(tk.decode([t], skip_special_tokens=False))
        return gsm8k_eval.STOP.search("".join(text[-8:])) is None  # the last few pieces hold any marker just completed
    if seed == 0:
        e.stream(ids, MAX_NEW, EOS, on_token=on)
    else:
        e.stream_ex(ids, MAX_NEW, EOS, temperature=temp, top_p=top_p, seed=seed, top_logprobs=5, on_token=on)
    return gsm8k_eval.extract(tk.decode(toks, skip_special_tokens=False)), len(toks), toks, lps, tops


def run(cbin, out, n, temp, top_p):
    import gsm8k
    from runtime import native_dense
    its, _ = gsm8k.items("D")
    ids = json.loads(gsm8k.ids_path("D").read_text())
    tk = gsm8k.tok()
    done = {json.loads(line)["item"] for line in open(out)} if Path(out).exists() else set()
    e = native_dense.NativeDense(str(ROOT / cbin), 1024)
    for k, it in enumerate(its):
        if k in done:
            continue
        ans, ntok, toks, lps, tops = zip(*(gen(e, tk, ids[k], s, temp, top_p) for s in range(n + 1)), strict=True)
        # token ids and logprobs kept for offline replays (e.g. drafting one sample from the others)
        with open(out, "a") as f:
            f.write(json.dumps({"item": k, "gold": it["gold"], "greedy": ans[0], "samples": list(ans[1:]),
                                "tokens": list(ntok), "T": temp, "top_p": top_p, "ids": list(toks),
                                "lp": list(lps[1:]), "top5": list(tops[1:])}) + "\n")
        print(k, it["gold"], ans[0], ans[1:], flush=True)
    e.close()


def ok(a, gold):
    return a is not None and abs(a - gold) < 1e-6


def maj(samples):
    c = Counter(a for a in samples if a is not None)
    if not c:
        return None
    best = max(c.values())
    return next(a for a in samples if a is not None and c[a] == best)


def score(out, n_boot=10000):
    rows = [json.loads(line) for line in open(out)]
    g = np.array([ok(r["greedy"], r["gold"]) for r in rows], float)
    print(f"{len(rows)} items; greedy {g.mean() * 100:.1f}%  (mean tokens greedy {np.mean([r['tokens'][0] for r in rows]):.0f},"
          f" sample {np.mean([np.mean(r['tokens'][1:]) for r in rows]):.0f})")
    rng = np.random.default_rng(0)
    res = {"items": len(rows), "greedy": g.mean()}
    for k in (1, 2, 4, 8):
        if len(rows[0]["samples"]) < k:
            break
        m = np.array([ok(maj(r["samples"][:k]), r["gold"]) for r in rows], float)
        d = m - g
        b = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
        ci = (b[int(0.025 * n_boot)] * 100, b[int(0.975 * n_boot)] * 100)
        res[f"maj@{k}"] = {"acc": m.mean(), "delta_pts": d.mean() * 100, "ci95": ci}
        print(f"maj@{k}: {m.mean() * 100:.1f}%  vs greedy {d.mean() * 100:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]")
    # per-problem distribution: how many of the samples are right, and where the vote and greedy disagree
    n = len(rows[0]["samples"])
    right = [sum(ok(a, r["gold"]) for a in r["samples"]) for r in rows]
    mv = [ok(maj(r["samples"]), r["gold"]) for r in rows]
    res["correct_samples_hist"] = {c: right.count(c) for c in range(n + 1)}
    res["single_sample_acc"] = float(np.mean(right) / n)
    res["vote_wrong_some_right"] = sum(1 for c, v in zip(right, mv, strict=True) if c and not v)
    res["greedy_right_vote_wrong"] = sum(1 for gi, v in zip(g, mv, strict=True) if gi and not v)
    res["greedy_wrong_vote_right"] = sum(1 for gi, v in zip(g, mv, strict=True) if not gi and v)
    print(f"single sample (mean over the {n}): {res['single_sample_acc'] * 100:.1f}%")
    print("problems by number of correct samples:", res["correct_samples_hist"])
    print(f"vote wrong though some sample right: {res['vote_wrong_some_right']}; greedy right / vote wrong:"
          f" {res['greedy_right_vote_wrong']}; greedy wrong / vote right: {res['greedy_wrong_vote_right']}")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        run(a[1], a[2], int(a[3]) if len(a) > 3 else 8, float(a[4]) if len(a) > 4 else 0.7,
            float(a[5]) if len(a) > 5 else 0.95)
    elif a[:1] == ["score"]:
        score(a[1])
    else:
        raise SystemExit(__doc__)
