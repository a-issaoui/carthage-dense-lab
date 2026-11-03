"""X5: generation into the end of the context through the engine API (max_new 200 > the room), K0 vs K3, at max_len
2,048 / 4,096 (stored RoPE table), 48 / 10 / 3 / 2 positions before the end. Before the fix K3 emitted one token more than
K0 and threw "bad verify"; results: research/x5/results/ctx_end_repro.txt.
  python3 tools/measuring_lock.py run -- python3 research/x5/ctx_end_repro.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CARTHAGE_DRAFT_TAU", "0.4")
from transformers import AutoTokenizer  # noqa: E402
from runtime import native_bpts  # noqa: E402
tok = AutoTokenizer.from_pretrained(str(ROOT) + "/models/hf/Qwen2.5-1.5B-Instruct")
text = tok(open(str(ROOT) + "/docs/ROADMAP.md").read(), add_special_tokens=False)["input_ids"]
for max_len in (2048, 4096):
    e = native_bpts.NativeBpts(str(ROOT) + "/models/cbin/qwen2.5-7b-bpts-gptq-had.cbin", max_len=max_len, lo_cache_mb=0)
    for K in (0, 3):
        for gap in (48, 10, 3, 2):
            ids = text[2000:2000 + max_len - gap]
            out = []
            try:
                e.stream(ids, 200, K=K, on_token=lambda t, o=out: o.append(t) or True)
                print(max_len, "K", K, "prompt", len(ids), "ok, emitted", len(out), "end", len(ids) + len(out), flush=True)
            except Exception as ex:
                print(max_len, "K", K, "prompt", len(ids), "FAIL", ex, "emitted", len(out), flush=True)
    e.close()
