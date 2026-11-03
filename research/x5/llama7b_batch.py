"""X5 batching step 0, the llama.cpp side: Qwen2.5-7B Q4_K_M at its tuned 7B config (fa on, -ngl 20, 6 threads), one
closed batch of U concurrent greedy requests (-np U, 256 context per slot, EOS ignored) on research/x5/results/
batch_prompts.json, 128 tokens each; decode aggregate tok/s = U * 127 tokens / (the latest last-token time - the
earliest first-token time) and per-user decode tok/s and worst inter-token gap (Carthage's multi mode reports
decode only too). Plain llama.cpp (no speculation: -np batching only).
  python3 tools/measuring_lock.py run -- python3 research/x5/llama7b_batch.py OUT.jsonl
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench/baselines"))
from adapter_llamacpp import Adapter  # noqa: E402
from engines import LLAMA_NEW  # noqa: E402

G7 = "/models/carthage-archive/gguf/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf"
cases = json.loads((ROOT / "research/x5/results/batch_prompts.json").read_text())["cases"]
with open(sys.argv[1], "w") as f:
    for U in (1, 4, 8, 16):
        a = Adapter(G7, {"bin": LLAMA_NEW, "gguf": G7, "fa": "on", "ngl": 20, "threads": 6, "np": U, "ctx_per_slot": 256})
        try:
            ps = [c["prompt"] for c in cases[:U]]
            a.batch(ps[:1], 8)  # warm-up
            times, toks = a.batch(ps, 128)
            first, last = min(t[0] for t in times), max(t[-1] for t in times)
            per = [(len(t) - 1) / (t[-1] - t[0]) for t in times]
            gap = max(max(b - x for x, b in zip(t, t[1:], strict=False)) for t in times) * 1e3
            r = {"users": U, "aggregate_tok_s": round(sum(len(t) - 1 for t in times) / (last - first), 2),
                 "per_user_tok_s": [round(x, 2) for x in per], "max_gap_ms": round(gap, 1),
                 "tokens": [len(t) for t in toks]}
        finally:
            a.close()
        f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
