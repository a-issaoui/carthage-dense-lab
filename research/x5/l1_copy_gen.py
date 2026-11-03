"""X5 Track L 3 step 1 (GPU): the 7B's greedy outputs on the b1 trace prompts (all classes), 128 tokens each, with the
engine's own self-draft statistics per request (K3, the served config at depth 0), for the CPU copy-draft replay
(research/x5/l1_copy_replay.py). Prompts longer than 1,800 tokens are skipped (max_len 2048).
  python3 tools/measuring_lock.py run -- python3 research/x5/l1_copy_gen.py OUT.json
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

T = json.loads((ROOT / "research/x5/results/b1_traces_q15.json").read_text())
e = native_bpts.NativeBpts(str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), max_len=2048, lo_cache_mb=240)
rows = []
for r in T["rows"]:
    if len(r["prompt"]) > 1800:
        continue
    out = []
    t0 = time.perf_counter()
    _, st = e.stream(r["prompt"], 128, K=3, on_token=lambda t: out.append(t) or True)
    rows.append({"cls": r["cls"], "name": r["name"], "turn": r["turn"], "prompt": r["prompt"], "out": out,
                 "passes": st["passes"], "accepted": st["accepted"], "drafted": st["drafted"],
                 "decode_s": time.perf_counter() - t0 - st["prefill_ms"] / 1e3})
    print(r["cls"], r["name"][:30], len(out), "tokens", st["passes"], "passes", flush=True)
e.close()
Path(sys.argv[1]).write_text(json.dumps({"rows": rows}))
