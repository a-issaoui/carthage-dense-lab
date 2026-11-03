"""X5 merge gate: PF-T64 (64-row qgemm2 tiles for a pass's last <= 64 rows, default on, shared with the dense engines)
on Qwen3-0.6B - research/x5/pf_dump_dense.py covered the 1.5B / 3B only. Prefill logits (last row) and 24 greedy tokens
of the default (gptq-had) and c4a5 artifacts at 9 lengths (remainders of 1..64 rows and more), saved to OUT.npz; run
once with CARTHAGE_QGEMM_T64=1 and once with =0 (one launch per pass, the pre-PF-T64 path), then compare:
  CARTHAGE_QGEMM_T64=1 python3 research/x5/pf_t64_06b.py on.npz ; CARTHAGE_QGEMM_T64=0 python3 ... off.npz on.npz
"""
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
for m in ("gptq-had", "c4a5"):
    e = native_dense.NativeDense(str(ROOT / f"models/cbin/qwen3-0.6b-{m}.cbin"), 4096)
    for n in (20, 40, 100, 144, 200, 530, 600, 1100, 2100):
        res[f"{m}_lg{n}"] = np.asarray(e.prefill_logits(ids[:n]), dtype=np.float32)
        out = []
        e.stream(ids[:n], 24, on_token=lambda t, o=out: o.append(t) or True)
        res[f"{m}_tok{n}"] = np.array(out, dtype=np.int64)
    del e
np.savez(sys.argv[1], **res)
if len(sys.argv) > 2:
    ref = np.load(sys.argv[2])
    bad = [k for k in res if not np.array_equal(ref[k], res[k])]
    print("IDENTICAL to reference" if not bad else f"DIFFERS: {bad}")
print("done", len(res))
