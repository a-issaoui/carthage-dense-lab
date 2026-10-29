"""ROADMAP A3 (GPT-NeoX): the native runtime's neox_layer is bit-exact with the Python oracle (the same row-wise
kernels: shared LayerNorm / exact GELU, partial RoPE, per-row attention), prefill and decode logits over the full
vocabulary and 48 greedy tokens, parallel and sequential residual, at W4 and W8 - on the A2 fixtures (whose structure
tests/test_a2_structural.py checks against transformers). GPU: run under the measuring lock."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
sys.path.insert(0, str(ROOT / "tools"))
import a2_oracle as A  # noqa: E402


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("family", ["gpt_neox", "gpt_neox_seq", "stablelm"])
def test_native_neox_bit_exact(tmp_path, family, bits):
    assert EXE.is_file(), "native build missing (make native)"
    model = tmp_path / family
    A.build_fixture(family, str(model))
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)  # noqa: E731
    out = str(tmp_path / "m")
    common = ["--bits", str(bits), "--group", "64", "--max-len", "1024"]  # carthage-native test opens 1,024 positions
    r = run("tools/convert.py", str(model), out + ".cbin", *common)
    assert r.returncode == 0, r.stderr[-2000:]
    r = run("tools/make_oracle.py", str(model), out + "_ref", "--no-graph", "--synthetic", *common)
    assert r.returncode == 0, r.stderr[-2000:]
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    p = subprocess.run([str(EXE), "test", out + ".cbin", out + "_ref"], capture_output=True, text=True, timeout=900,
                       env=env)
    assert p.returncode == 0 and "all cases bit-exact" in p.stdout, p.stdout[-2000:] + p.stderr[-1000:]
