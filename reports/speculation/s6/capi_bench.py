"""S6 C-ABI measurement: plain vs prompt-lookup (-8, ngram 3) greedy on the S6 prompts through NativeDense, 256 new
tokens, one warm-up then 3 timed runs each; every repeat stored; every lookup output must equal the plain one.

  python3 tools/measuring_lock.py run -- python3 reports/speculation/s6/capi_bench.py > reports/speculation/s6/capi.jsonl
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402

D = json.loads((ROOT / "reports/speculation/s6/prompts_qwen3.json").read_text())
e = native_dense.NativeDense(str(ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"), 1024)
for p in D["prompts"]:
    r = {"name": p["name"]}
    ref = None
    for mode, lk in (("plain", 0), ("lookup", -8)):
        ttft, tps = [], []
        for rep in range(4):
            out = []
            _, s = e.stream(p["ids"], 256, D["eos"], on_token=lambda t, out=out: out.append(t) or True, lookup=lk)
            if ref is None:
                ref = out
            if out != ref:  # the full 256-token run, not only a prefix
                raise SystemExit(f"{p['name']} {mode} run {rep}: tokens differ from plain greedy")
            if rep:  # the first run warms up
                ttft.append(s["prefill_ms"])
                tps.append((len(out) - 1) / (s["decode_ms"] / 1e3))
        r[mode] = {"tokens": len(ref), "ttft_ms": round(st.median(ttft), 2), "decode_tok_s": round(st.median(tps), 1),
                   "ttft_ms_runs": [round(x, 3) for x in ttft], "decode_tok_s_runs": [round(x, 2) for x in tps]}
    r["identical"] = True
    r["speedup"] = round(r["lookup"]["decode_tok_s"] / r["plain"]["decode_tok_s"], 2)
    print(json.dumps(r), flush=True)
e.close()
