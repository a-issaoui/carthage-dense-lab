"""X5 L1-D05 go / no-go: do the 7B engine without its low-plane cache (LO 0) and a Qwen2.5-0.5B W4 dense engine fit
together under the 3,400 MiB cap? Loads both in this process, runs a 512-token prefill + 64 tokens on each, and reports
the device memory in use (cudaMemGetInfo via nvidia-smi for this process) at the peak. Also times the 0.5B's decode per
token (the draft cost the projection assumed at ~3 ms).
  python3 tools/measuring_lock.py run -- python3 research/x5/l1_d05_vram.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from runtime import native_bpts, native_dense  # noqa: E402


def used_mib():
    q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    return sum(int(x.split(",")[1]) for x in q.splitlines() if x.strip() and int(x.split(",")[0]) == os.getpid())


w1 = json.loads((ROOT / "reports/baselines/reference/qwen2.5-7b/manifest.json").read_text())["w1"][0]
big = native_bpts.NativeBpts(str(ROOT / "models/cbin/qwen2.5-7b-bpts-gptq-had.cbin"), max_len=2048, lo_cache_mb=0)
m1 = used_mib()
small = native_dense.NativeDense(str(ROOT / "models/cbin/qwen2.5-0.5b-rtn-w4g64.cbin"), 2048)
m2 = used_mib()
big.stream(w1, 64, K=3)
out = []
t0 = time.perf_counter()
_, st = small.stream(w1, 64, on_token=lambda t: out.append(t) or True)
dt = time.perf_counter() - t0 - st["prefill_ms"] / 1e3
m3 = used_mib()
res = {"7b_lo0_mib": m1, "with_0.5b_mib": m2, "after_runs_mib": m3, "cap_mib": 3400, "fits": max(m2, m3) <= 3400,
       "draft_ms_per_token_0.5b": round(dt / max(1, len(out) - 1) * 1e3, 2)}
print(json.dumps(res))
(ROOT / os.environ.get("L1_D05_OUT", "research/x5/results/l1_d05_vram.json")).write_text(json.dumps(res, indent=1) + "\n")
