"""X5 Track L 3 measurement: one block = every b1 trace prompt (research/x5/results/l1_copy_gen.json, 28 prompts, all
classes) decoded greedily for 128 tokens by the 7B engine in THIS process's configuration (env: BENCH_K (draft depth, default 3) / CARTHAGE_COPY_DRAFT /
CARTHAGE_COPY_ADAPT / CARTHAGE_COPY_MIN; served K3, tau 0.4, LO 240), after one warm-up request. Per request: class,
decode seconds (stream time minus its prefill), tokens, passes, copy passes, copy-accepted; one JSON line per
request to OUT. Analysis: research/x5/l1_copy_analyze.py.
  python3 tools/measuring_lock.py run -- python3 research/x5/l1_copy_bench.py TAG OUT.jsonl
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
from runtime import native_bpts  # noqa: E402

tag, out = sys.argv[1], sys.argv[2]
rows = json.loads((ROOT / "research/x5/results/l1_copy_gen.json").read_text())["rows"]
e = native_bpts.NativeBpts(str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), max_len=2048, lo_cache_mb=240)
e.stream(rows[0]["prompt"][:64], 16, K=3)  # warm-up
with open(out, "a") as f:
    for i, r in enumerate(rows):
        toks = []
        t0 = time.perf_counter()
        _, st = e.stream(r["prompt"], 128, K=int(os.environ.get("BENCH_K", "3")), on_token=lambda t, o=toks: o.append(t) or True)
        dec = time.perf_counter() - t0 - st["prefill_ms"] / 1e3
        f.write(json.dumps({"tag": tag, "i": i, "cls": r["cls"], "decode_s": dec, "tokens": len(toks),
                            "passes": st["passes"], "copy_passes": st["copy_passes"], "copy_accepted": st["copy_accepted"],
                            "same_as_gen": toks == r["out"]}) + "\n")
e.close()
