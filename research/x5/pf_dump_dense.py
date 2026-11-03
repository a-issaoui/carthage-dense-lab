"""X5 PF-T64 dense check: prefill logits (last row) and 24 greedy tokens of the 1.5B and 3B M0 engines for prompts whose
last 512-row prefill chunk leaves a 128-tile remainder of 1..64 rows and of more, saved to OUT.npz; with REF.npz,
compared bit for bit (python3 research/x5/pf_dump_dense.py OUT.npz [REF.npz])."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_dense  # noqa: E402

w = json.loads((ROOT / "reports/baselines/reference/qwen2.5-7b/manifest.json").read_text())["w1"]
ids = (w[0] + w[1] + w[2]) * 3
res = {}
for m in ("1.5b", "3b"):
    e = native_dense.NativeDense(str(ROOT / f"models/cbin/qwen2.5-{m}-m0.cbin"), 4096)
    for n in (20, 40, 100, 144, 200, 530, 600, 1100, 2100):
        res[f"{m}_lg{n}"] = np.asarray(e.prefill_logits(ids[:n]), dtype=np.float32)
        out = []
        e.stream(ids[:n], 24, on_token=lambda t: out.append(t) or True)
        res[f"{m}_tok{n}"] = np.array(out, dtype=np.int64)
    del e
np.savez(sys.argv[1], **res)
if len(sys.argv) > 2:
    ref = np.load(sys.argv[2])
    bad = [k for k in res if not np.array_equal(ref[k], res[k])]
    print("IDENTICAL to reference" if not bad else f"DIFFERS: {bad}")
print("done", len(res))
