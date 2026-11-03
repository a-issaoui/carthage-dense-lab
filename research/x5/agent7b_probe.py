"""X5: why were copy drafts slower in the 7B agent loop (results/agent7b)? Re-runs every recorded request of one live
run through the 7B engine directly (the chat template as the server renders it, max_new = the recorded completion
tokens, no reuse: each request is a cold prefill + decode) and reports per request prefill ms, decode s, passes, copy
passes and copy-accepted. Run once per configuration (env CARTHAGE_COPY_DRAFT), same process settings as the server.
  python3 tools/measuring_lock.py run -- python3 research/x5/agent7b_probe.py RUN.jsonl OUT.json
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer  # noqa: E402

from runtime import native_bpts  # noqa: E402

tok = AutoTokenizer.from_pretrained(str(ROOT / "models/hf/Qwen2.5-1.5B-Instruct"))
reqs = [r for line in open(sys.argv[1]) for r in json.loads(line)["requests"]]
e = native_bpts.NativeBpts(str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), max_len=2048, lo_cache_mb=240)
e.stream(tok.apply_chat_template(reqs[0]["messages"], add_generation_prompt=True)[:64], 8, K=3)  # warm-up
rows = []
for r in reqs:
    ids = tok.apply_chat_template(r["messages"], add_generation_prompt=True)
    out = []
    t0 = time.perf_counter()
    n, st = e.stream(ids, r["completion_tokens"], K=3, on_token=lambda t, o=out: o.append(t) or True)
    dt = time.perf_counter() - t0
    rows.append({"prompt": len(ids), "tokens": n, "prefill_ms": round(st["prefill_ms"], 1),
                 "decode_s": round(dt - st["prefill_ms"] / 1e3, 3), "passes": int(st["passes"]),
                 "copy_passes": int(st["copy_passes"]), "copy_accepted": int(st["copy_accepted"]), "out": out})
    print(json.dumps({k: v for k, v in rows[-1].items() if k != "out"}), flush=True)
tot = {k: round(sum(x[k] for x in rows), 3) for k in ("tokens", "prefill_ms", "decode_s", "passes", "copy_passes",
                                                      "copy_accepted")}
print("TOTAL", json.dumps(tot))
Path(sys.argv[2]).write_text(json.dumps({"copy_draft": os.environ.get("CARTHAGE_COPY_DRAFT", "default"), "total": tot,
                                         "rows": rows}, indent=1) + "\n")
