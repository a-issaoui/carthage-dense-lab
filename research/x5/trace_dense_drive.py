"""Drive one dense-engine trace: one prompt of CTX tokens (128 / 512: W1 passage 0; 2048 / 4096: the 0.6B manifest's
LONG passages; Qwen2.5 and Qwen3 share the token ids' range), then 64 greedy tokens, in this process only.
  nsys profile -t cuda,nvtx --cuda-graph-trace=node -o OUT python3 research/x5/trace_dense_drive.py CBIN CTX"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402

cbin, ctx = sys.argv[1], int(sys.argv[2])
m = json.loads((ROOT / "reports/baselines/reference/qwen3-0.6b/manifest.json").read_text())
ids = m["w1"][0][:ctx] if ctx <= 512 else m["long"][str(ctx)]
e = native_dense.NativeDense(cbin, 4200)
e.stream(ids[:64], 8)  # warm-up (graphs captured, clocks up)
n, st = e.stream(ids, 64)
print(json.dumps({"ctx": len(ids), "emitted": n, "prefill_ms": st["prefill_ms"], "decode_ms": st["decode_ms"]}))
