#!/usr/bin/env python3
"""N5 A8 / G157: exact lookup speculation through the C ABI (NativeDense.stream) against plain greedy.

  python3 tools/lookup_bench.py MODEL PROMPTS.json OUT.json --config K:NGRAM[:DK] [--config ...] [--reps 3] [--max-new 256]
        [--draft DRAFT.cbin]

A third field DK > 0 attaches the draft model (--draft) at K = DK as well: the G157c hybrid (lookup first, the draft
when lookup finds no match).

For each prompt: plain greedy (lookup 0) and each K:NGRAM setting (set_lookup: K < 0 adaptive up to |K|; NGRAM 0 =
the longest earlier repeat, 2..16 tokens), one warm-up then REPS - 1 timed runs; decode tok/s = (tokens - 1) / the
engine's decode time. Any run whose tokens differ from plain greedy exits 1 (the exactness contract). The aggregate
speedup pools tokens and time over prompts, as the CLI's summary does. Run under tools/measuring_lock.py.

Per prompt and config (N5 E68: prompts are the sampling unit) the row's "detail" holds the tokens, the timed decode
seconds, the finish reason and the counters' deltas over the config's runs: draft and lookup (passes, drafted, accepted),
spec (cdense_spec_detail: plain steps, the draft's one-row decode steps, catch-up rows, DC1 merges) and verify (graph /
eager passes), with "cut" = 1 + sum (accepted + 1) + plain steps - tokens per run (0 unless a stop or max_new cut a
pass). tools/lookup_ab.py compares processes (an env knob) interleaved, paired by prompt."""
import argparse
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.bench_stats import file_sha256  # noqa: E402


def parse_config(spec: str) -> tuple[int, int, int]:
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(f"--config {spec!r}: expected K:NGRAM or K:NGRAM:DK")
    k, ng, dk = int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) == 3 else 0
    return k, ng, dk


def acceptance(before: tuple[int, int, int], after: tuple[int, int, int]) -> dict:
    """N5 E68: one speculation counter's delta over a config's runs, (passes, drafted, accepted) from
    cdense_draft_counts / cdense_lookup_counts: the accepted tokens per pass and per drafted token."""
    passes, drafted, accepted = (b - a for a, b in zip(before, after, strict=True))
    return {"passes": passes, "drafted": drafted, "accepted": accepted,
            "accepted_per_pass": round(accepted / passes, 4) if passes else None,
            "acceptance_rate": round(accepted / drafted, 4) if drafted else None}


def cut(det: dict) -> float:
    """N5 E68: tokens the passes and plain steps account for, less the tokens emitted, per run: 1 + sum over passes
    (accepted + 1) + plain steps - tokens (the emission code of native/capi_dense.cpp's stream loop). 0 unless a stop or
    max_new cut a pass short; never negative."""
    (dp, _, da), (lp, _, la) = det["draft"], det["lookup"]
    return (det["runs"] * (1 - det["tokens"]) + dp + da + lp + la + det["spec"]["plain_steps"]) / det["runs"]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="exact lookup speculation vs plain greedy (N5 A8 / G157)")
    ap.add_argument("model", type=Path)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--config", type=parse_config, action="append", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--draft", type=Path, help="the draft model for configs with a DK field (G157c)")
    a = ap.parse_args(argv)
    if any(dk for _, _, dk in a.config) and not a.draft:
        ap.error("a config with a DK field needs --draft")
    if a.reps < 2:
        ap.error("--reps must be >= 2 (one warm-up and at least one timed run)")
    from runtime.native_dense import NativeDense
    P = json.loads(a.prompts.read_text())
    e = NativeDense(str(a.model), max(len(p["ids"]) for p in P["prompts"]) + a.max_new + 8)
    res = {"model": str(a.model), "model_sha256": file_sha256(a.model),
           "configs": [f"{k}:{n}" + (f":{dk}" if dk else "") for k, n, dk in a.config], "prompts": []}
    if a.draft:
        res["draft_sha256"] = file_sha256(a.draft)
        e.set_draft(str(a.draft), 0)  # loaded once
    tot = {c: [0, 0.0] for c in ["plain"] + res["configs"]}  # tokens, decode seconds
    counts: dict = {c: {} for c in tot}  # per config: the draft / lookup counters' deltas, summed over prompts and runs
    try:
        for p in P["prompts"]:
            row: dict = {"name": p["name"]}
            ref = None
            for name, (k, ng, dk) in [("plain", (0, 3, 0))] + list(zip(res["configs"], a.config, strict=True)):
                if a.draft:
                    e.set_draft(None, dk)  # 0 detaches it for the lookup-only and plain configs
                if k:
                    e.set_lookup(k, ng)
                else:
                    e.set_lookup(0)
                tps, secs = [], []
                c0 = {"draft": e.draft_counts(), "lookup": e.lookup_counts()}
                x0 = {"spec": e.spec_detail(), "verify": e.verify_stats()}
                finish = None
                for rep in range(a.reps):
                    out: list[int] = []
                    _, s = e.stream(p["ids"], a.max_new, P["eos"], on_token=lambda t, acc=out: acc.append(t) or True,
                                    lookup=k)
                    finish = s["finish"]
                    if ref is None:
                        ref = out
                    if out != ref:
                        sys.exit(f"{p['name']} {name} run {rep}: tokens differ from plain greedy")
                    if rep:
                        secs.append(s["decode_ms"] / 1e3)
                        tps.append((len(out) - 1) / secs[-1])
                assert ref is not None  # set by the first (plain) run
                det: dict = {"tokens": len(ref), "runs": a.reps, "secs": round(sum(secs), 6), "finish": finish}
                for kind, now in (("draft", e.draft_counts()), ("lookup", e.lookup_counts())):
                    prev = counts[name].get(kind, (0, 0, 0))
                    counts[name][kind] = tuple(x + n - b for x, n, b in zip(prev, now, c0[kind], strict=True))
                    det[kind] = [n - b for n, b in zip(now, c0[kind], strict=True)]
                for kind, now in (("spec", e.spec_detail()), ("verify", e.verify_stats())):
                    det[kind] = {f: now[f] - x0[kind][f] for f in now if f != "max_verify_rows"}
                det["cut"] = cut(det)
                row.setdefault("detail", {})[name] = det
                row[name] = round(st.median(tps), 1)
                tot[name][0] += (len(ref) - 1) * len(secs)
                tot[name][1] += sum(secs)
            row["identical"] = True
            row["tokens_sha"] = hashlib.sha256(json.dumps(ref).encode()).hexdigest()[:16]  # tools/lookup_ab.py: equal work
            res["prompts"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        e.close()
    plain = tot["plain"][0] / tot["plain"][1]
    res["aggregate"] = {c: {"tok_s": round(n / t, 1), "speedup": round(n / t / plain, 4)} for c, (n, t) in tot.items()}
    res["acceptance"] = {c: {k: acceptance((0, 0, 0), v) for k, v in kinds.items()} for c, kinds in counts.items()}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for c, v in res["aggregate"].items():
        print(f"aggregate {c}: {v['tok_s']} tok/s x{v['speedup']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
