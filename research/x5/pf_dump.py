"""X5 prefill A/B helper: the 7B engine's prefill logits (last row, fp32 from fp16) and 16 greedy tokens for prompts of
several lengths (1 / 2 / 4 / 6 chunks, partial tails, a <= 16-row tail), plus each prefill's ms; saved to OUT.npz so two
builds can be compared bit for bit (python3 research/x5/pf_dump.py OUT.npz [REF.npz] compares when REF is given).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_bpts  # noqa: E402

w = json.loads((ROOT / "reports/baselines/reference/qwen2.5-7b/manifest.json").read_text())["w1"]
ids = (w[0] + w[1] + w[2]) * 2
e = native_bpts.NativeBpts(str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), max_len=2048, lo_cache_mb=240)
e.stream(ids[:64], 1, K=3)
res, ms = {}, {}
for n in (20, 144, 256, 265, 600, 893, 1500):
    out = []
    _, st = e.stream(ids[:n], 16, K=3, on_token=lambda t: out.append(t) or True)
    res[f"lg{n}"] = np.frombuffer(e.last_prefill_logits(152064), dtype=np.float32).copy()
    res[f"tok{n}"] = np.array(out, dtype=np.int64)
    ms[n] = round(st["prefill_ms"], 1)
np.savez(sys.argv[1], **res)
print("prefill ms", json.dumps(ms))
if len(sys.argv) > 2:
    ref = np.load(sys.argv[2])
    bad = [k for k in res if not np.array_equal(ref[k], res[k])]
    print("IDENTICAL to reference" if not bad else f"DIFFERS: {bad}")
