"""Perplexity from a driver `score` output (PROTOCOL.md section 5): checks the scored ids equal the reference ids.
Copied 2026-10-26 from the historical tree's bench/phase3/ppl_from_score.py (/home/anarchy/Dev/gpu @ deea3db); paths adapted.
"""
import json
import math
import sys

from common import manifest

from pathlib import Path

meta = Path(sys.argv[1]).parent / "run.json"  # round-2 H3: a rejected run (over cap, foreign job) gives no perplexity
if not meta.exists() or json.loads(meta.read_text()).get("rc") != 0:
    raise SystemExit(f"{meta}: missing or not an accepted run (rc != 0)")
rows = [json.loads(l) for l in open(sys.argv[1]) if '"kind": "score"' in l]
cell, out = sys.argv[2], sys.argv[3]
man = manifest(cell)
nll, ok = [], sorted(r["chunk"] for r in rows) == list(range(40))
for r in rows:
    ok &= r["ids"] == man["chunks"][r["chunk"]][257:] and len(r["logprob"]) == 255
    nll += [-v for v in r["logprob"]]
ppl = math.exp(sum(nll) / len(nll))
json.dump({"cell": cell, "source": sys.argv[1], "harness_ppl": ppl, "scored": len(nll), "validated": ok,
           "ref_ppl": man["ppl"]}, open(out, "w"))
print(f"{cell}: {ppl:.4f} over {len(nll)} (validated {ok}); reference {man['ppl']:.4f} -> {100 * (ppl / man['ppl'] - 1):+.2f}%")
