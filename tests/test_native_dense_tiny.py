"""Native runtime on dense tiny Llama checkpoints (plain, and with o_proj + MLP biases; ROADMAP V7): bit-exact with the
Python engine (tools/make_tiny.py + tools/convert.py + tools/make_oracle.py + carthage-native test), prefill and decode
logits over the full vocabulary and 48 greedy tokens, at W4 and W8. Fails, not skips, without the native build
(ROADMAP rule 8). GPU: run under the measuring lock."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("arch", ["llama", "llama_bias"])
def test_native_dense_tiny_bit_exact(tmp_path, arch, bits):
    assert EXE.is_file(), "native build missing (make native)"
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)  # noqa: E731
    r = run("tools/make_tiny.py", arch, "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    model, out = str(tmp_path / arch), str(tmp_path / "m")
    common = ["--bits", str(bits), "--max-len", "1024"]
    r = run("tools/convert.py", model, out + ".cbin", *common)
    assert r.returncode == 0, r.stderr[-2000:]
    r = run("tools/make_oracle.py", model, out + "_ref", "--no-graph", *common)
    assert r.returncode == 0, r.stderr[-2000:]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    p = subprocess.run([str(EXE), "test", out + ".cbin", out + "_ref"], capture_output=True, text=True, timeout=900,
                       env=env)
    assert p.returncode == 0 and "all cases bit-exact" in p.stdout, p.stdout[-2000:] + p.stderr[-1000:]
