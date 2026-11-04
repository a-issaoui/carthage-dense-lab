"""N5 G4: CARTHAGE_KV8V=auto chooses the INT8-V cache only where its measured win applies, the DT1 path (head_dim
128 and a G with a DT1 instantiation). The A2 llama fixture has G = 3 at head_dim 64: auto keeps it on FP16 (before
the fix it took KV8V and the per-position INT8 kernel, 3.6x slower than DT1 at 4K). The shipped 0.6B (G 2, head_dim
128) still resolves to KV8V. GPU: run under tools/measuring_lock.py."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import a2_oracle as A  # noqa: E402

Q06 = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
PROBE = """
import sys
sys.path.insert(0, {root!r})
from runtime import native_dense
native_dense.NativeDense({cbin!r}, 2048).close()
"""


def resolved(cbin):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    env["CARTHAGE_KV8V"] = "auto"
    r = subprocess.run([sys.executable, "-c", PROBE.format(root=str(ROOT), cbin=str(cbin))], capture_output=True,
                       text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    line = [ln for ln in r.stderr.splitlines() if "CARTHAGE_KV8V=auto ->" in ln]
    assert len(line) == 1, r.stderr
    return line[0]


def test_auto_keeps_fp16_without_the_dt1_path(tmp_path):
    model = tmp_path / "llama"
    cfg = A.build_fixture("llama", str(model))
    assert cfg.num_attention_heads // cfg.num_key_value_heads == 3 and cfg.head_dim == 64
    out = tmp_path / "m.cbin"
    r = subprocess.run([sys.executable, "tools/convert.py", str(model), str(out), "--bits", "8", "--group", "64",
                        "--max-len", "2048"], capture_output=True, text=True, cwd=ROOT, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "-> FP16 cache" in resolved(out)


def test_the_shipped_0_6b_still_takes_kv8v():
    assert Q06.exists(), f"missing {Q06}"  # fail, not skip (ROADMAP V7)
    assert "-> KV8V cache" in resolved(Q06)
