#!/usr/bin/env python3
"""N5 A8 / G157: exact lookup speculation through the C ABI (NativeDense.stream) against plain greedy.

  python3 tools/lookup_bench.py MODEL PROMPTS.json OUT.json --config K:NGRAM[:DK] [--config ...] [--reps 3] [--max-new 256]
        [--draft DRAFT.cbin]

A third field DK > 0 attaches the draft model (--draft) at K = DK as well: the G157c hybrid (lookup first, the draft
when lookup finds no match).

For each prompt: plain greedy (lookup 0) and each K:NGRAM setting (set_lookup: K < 0 adaptive up to |K|; NGRAM 0 =
the longest earlier repeat, 2..16 tokens), one warm-up then REPS - 1 timed runs; decode tok/s = (tokens - 1) / the
engine's decode time. Any run whose tokens differ from plain greedy exits 1 (the exactness contract). The aggregate
speedup pools tokens and time over prompts, as the CLI's summary does. Run under tools/measuring_lock.py."""
import argparse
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
                for rep in range(a.reps):
                    out: list[int] = []
                    _, s = e.stream(p["ids"], a.max_new, P["eos"], on_token=lambda t, acc=out: acc.append(t) or True,
                                    lookup=k)
                    if ref is None:
                        ref = out
                    if out != ref:
                        sys.exit(f"{p['name']} {name} run {rep}: tokens differ from plain greedy")
                    if rep:
                        secs.append(s["decode_ms"] / 1e3)
                        tps.append((len(out) - 1) / secs[-1])
                assert ref is not None  # set by the first (plain) run
                row[name] = round(st.median(tps), 1)
                tot[name][0] += (len(ref) - 1) * len(secs)
                tot[name][1] += sum(secs)
            row["identical"] = True
            res["prompts"].append(row)
            print(json.dumps(row), flush=True)
    finally:
        e.close()
    plain = tot["plain"][0] / tot["plain"][1]
    res["aggregate"] = {c: {"tok_s": round(n / t, 1), "speedup": round(n / t / plain, 4)} for c, (n, t) in tot.items()}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for c, v in res["aggregate"].items():
        print(f"aggregate {c}: {v['tok_s']} tok/s x{v['speedup']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
