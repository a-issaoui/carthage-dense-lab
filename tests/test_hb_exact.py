"""N5 E85: the W5 / W6 (high-bit plane) GEMV and GEMM against their defined-order CPU reference, in the suite: the
kernels are the shared GEMV / GEMM bodies with the HighBit codec (N5 H8), and native/test_hb_ref.cu was run only by
`make test`, never by a queue. Inputs missing is a failure (ROADMAP rule 8). GPU: run under the measuring lock."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "build/test_hb_ref"


def test_hb_kernels_match_the_defined_order_reference():
    assert REF.exists(), f"missing: {REF} (make build/test_hb_ref)"
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    r = subprocess.run([str(REF)], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-500:]
    last = [l for l in r.stdout.splitlines() if l.startswith("hb reference:")]
    assert last and last[-1].endswith(" 0 mismatching outputs") and " 0 cases" not in last[-1], r.stdout[-2000:]
