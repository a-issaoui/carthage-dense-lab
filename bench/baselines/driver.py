"""Engine-agnostic driver (Phase 3 PROTOCOL.md sections 2, 4, 6). Runs inside the engine's own environment.

Copied 2026-10-26 from the historical tree's bench/phase3/driver.py (/home/anarchy/Dev/gpu @ deea3db). Added: the
wlong workload (long-context decode) and gsm8k (greedy generation of pinned token-id prompts).

  python driver.py ADAPTER MODEL_PATH CONFIG_JSON MANIFEST WORKLOAD OUT [RUNS]

WORKLOAD:
  smoke  per-cell correctness (prompt consumption, NLL / top-1 or greedy-8, exact 32 tokens)
  score  per-position log-probabilities of the 40 perplexity chunks
  w1     warm-ups to steady state on passage 0, then RUNS timed runs over the 3 W1 passages (one round)
  w128   the same on the first 128 tokens of each W1 passage (the 128-token prompt cell of ROADMAP section 0)
  w1s    w1 sampled: temperature 0.7, top-p 0.9, seed 1000 + 10 * run + passage (adapters with sample=; the
         Carthage session generates greedily only, so Carthage runs it through adapter_carthage_lib)
  w2     the same for closed batches of 4 and 8 W2 passages
  w2n16  one closed batch of 16 requests: the 8 W2 passages twice (X5 PLAN step 0b; neither engine shares work
         between identical requests with prefix reuse off)
  wlong:N  as w1 on the manifest's LONG passage of N prompt tokens (one passage, RUNS timed runs)
  gsm8k:FILE  greedy generation of 256 tokens (EOS ignored) for each token-id prompt in FILE (JSON list of lists);
           answers are cut at the first stop marker when scored (gsm8k_score.py), so the EOS handling is the same for
           every engine

Writes one JSON object per line to OUT. Timing is host arrival time of each token id (adapter contract:
adapter.gen(ids, n) -> (times_from_submit, tokens); adapter.batch(list_of_ids, n) -> (per_request_times, tokens)).
Stdlib only, so it runs in every engine venv.
"""
import importlib
import json
import sys
import time

TG = 128
SAMPLE_T, SAMPLE_P = 0.7, 0.9  # ROADMAP section 0 sampled cell


def decode_rate(t):
    if len(t) != TG:
        raise SystemExit(f"adapter returned {len(t)} timestamps, expected {TG}")
    return (TG - 1) / (t[-1] - t[0])


def agg_rate(times, n_req):
    return n_req * TG / max(ts[-1] for ts in times)


def steady(fn, metric, min_s=60.0, max_s=300.0, clock=time.monotonic):
    """Warm-ups until >= min_s seconds have elapsed AND the last three values agree within 3% (PROTOCOL.md A11: "two
    within 3%" converged falsely on a slow ramp); the only cap is time (max_s), so fast models are not penalised.
    Returns (warm-up values, converged)."""
    vals, t0 = [], clock()
    while clock() - t0 < max_s:
        vals.append(metric(fn()))
        last = vals[-3:]
        if clock() - t0 >= min_s and len(last) == 3 and max(last) - min(last) <= 0.03 * max(last):
            return vals, True
    return vals, False  # not converged: the analysis marks the cell UNSTABLE (PROTOCOL.md section 6)


def check_len(toks, n, what, times=None):
    if times is not None and len(times) != len(toks):
        raise SystemExit(f"{what}: {len(times)} timestamps for {len(toks)} tokens")
    if len(toks) != n:
        raise SystemExit(f"{what}: generated {len(toks)} tokens, expected {n} (EOS must be ignored)")


def main():
    adapter_name, model, cfg, man_path, workload, out = sys.argv[1:7]
    runs = int(sys.argv[7]) if len(sys.argv) > 7 else 3
    cfg = json.loads(cfg)
    man = json.load(open(man_path))
    ad = importlib.import_module("adapter_" + adapter_name).Adapter(model, cfg)
    try:
        run(ad, adapter_name, cfg, man, workload, out, runs)
    finally:
        ad.close()  # also on a failed check, so no engine process is left holding the GPU


def run(ad, adapter_name, cfg, man, workload, out, runs):
    f = open(out, "w")  # round-2 H1: an interrupted earlier run left no run.json; its rows are not this run's

    def emit(**kw):
        kw.update(workload=workload, adapter=adapter_name, cfg=cfg, wall=time.time())
        f.write(json.dumps(kw) + "\n")
        f.flush()

    emit(kind="info", info=ad.info())
    if workload == "smoke":
        for k in ("smoke", "smoke_argmax", "smoke_greedy32_ref_nll"):
            if k not in man:
                raise SystemExit(f"manifest lacks {k}: run make_reference.py --augment")
        x = man["smoke"]
        lp = ad.score(x)
        res = {"kind": "smoke", "prompt_tokens": len(x)}
        if lp is not None:
            if len(lp["logprob"]) != len(x) - 1:
                raise SystemExit(f"score returned {len(lp['logprob'])} positions for {len(x)} tokens")
            nll = -sum(lp["logprob"]) / len(lp["logprob"])
            am = lp.get("argmax")
            top1 = sum(a == b for a, b in zip(am, man["smoke_argmax"], strict=True)) / len(am) if am else None
            res.update(nll=nll, ref_nll=man["smoke_mean_nll"], top1_agree=top1)
        t, toks = ad.gen(x, 32)
        check_len(toks, 32, "smoke")
        res.update(greedy=toks, greedy8_match=sum(a == b for a, b in zip(toks[:8], man["smoke_greedy8"], strict=False)),
                   consumed=ad.consumed(x) if hasattr(ad, "consumed") else None)
        emit(**res)
    elif workload == "score":
        for c, x in enumerate(man["chunks"]):
            lp = ad.score(x)
            if lp is None:
                raise SystemExit("adapter has no SCORE capability")
            emit(kind="score", chunk=c, logprob=lp["logprob"][256:], ids=x[257:])  # predictions of 257..511
    elif workload in ("w1", "w128", "w1s"):
        passages = [x[:128] for x in man["w1"]] if workload == "w128" else man["w1"]

        def gen(x, r, k):
            if workload != "w1s":
                return ad.gen(x, TG)
            return ad.gen(x, TG, sample=(SAMPLE_T, SAMPLE_P, 1000 + 10 * r + k))
        warm, conv = steady(lambda: gen(passages[0], -1, 0)[0], decode_rate)
        emit(kind="warmup", values=warm, converged=conv)
        for r in range(runs):
            for k, x in enumerate(passages):
                t, toks = gen(x, r, k)
                check_len(toks, TG, workload, t)
                emit(kind=workload, run=r, passage=k, prompt_tokens=len(x), t=t, tok=toks, ttft=t[0],
                     decode=decode_rate(t))
    elif workload == "tune":  # PROTOCOL.md section 7: 1 warm-up + 1 timed run on W1 passage 1; never reported
        p0 = man["w1"][0]
        ad.gen(p0, TG)
        t, toks = ad.gen(p0, TG)
        check_len(toks, TG, "tune", t)
        emit(kind="tune", decode=decode_rate(t), ttft=t[0])
    elif workload in ("w2", "w2n4", "w2n16"):
        for n in {"w2n4": (4,), "w2n16": (16,)}.get(workload, (4, 8)):
            ps = (man["w2"] * 2)[:n]
            warm, conv = steady(lambda: ad.batch(ps, TG)[0], lambda ts: agg_rate(ts, n))  # noqa: B023
            emit(kind="warmup", n=n, values=warm, converged=conv)
            for r in range(runs):
                times, toks = ad.batch(ps, TG)
                for q, ts in zip(toks, times, strict=True):
                    check_len(q, TG, "w2", ts)
                done = sorted(ts[-1] for ts in times)
                # decode phase (step 3, Codex 23 #6 / 24 #1): from the moment EVERY request has its first token (all
                # prefills done) to the last token, counting only the tokens emitted inside that interval
                t0 = max(ts[0] for ts in times)
                t1 = max(ts[-1] for ts in times)
                dec = sum(1 for ts in times for x in ts if x > t0) / (t1 - t0) if t1 > t0 else None
                emit(kind="w2", n=n, run=r, completion=[ts[-1] for ts in times], agg=agg_rate(times, n), decode_agg=dec,
                     p50=done[len(done) // 2], max=done[-1], tok=toks)
    elif workload.startswith("wlong:"):
        x = man["long"][workload.split(":", 1)[1]]
        warm, conv = steady(lambda: ad.gen(x, TG)[0], decode_rate)
        emit(kind="warmup", values=warm, converged=conv)
        for r in range(runs):
            t, toks = ad.gen(x, TG)
            check_len(toks, TG, "wlong", t)
            emit(kind="wlong", run=r, prompt_tokens=len(x), t=t, tok=toks, ttft=t[0], decode=decode_rate(t))
    elif workload.startswith("gsm8k:"):
        prompts = json.load(open(workload.split(":", 1)[1]))
        bs = int(cfg.get("gsm8k_batch", 1))
        for i in range(0, len(prompts), bs):
            part = prompts[i:i + bs]
            if bs == 1:
                outs = [ad.tokens(part[0], 256) if hasattr(ad, "tokens") else ad.gen(part[0], 256)[1]]
            else:
                _, outs = ad.batch(part, 256)
            for k, toks in enumerate(outs):
                check_len(toks, 256, "gsm8k")
                emit(kind="gsm8k", item=i + k, tok=toks)
    else:
        raise SystemExit("unknown workload " + workload)
    f.close()


if __name__ == "__main__":
    main()
