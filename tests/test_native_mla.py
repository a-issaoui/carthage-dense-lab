"""Native runtime on MLA models (tiny MiniCPM3 / DeepSeek-V2 checkpoints, W8): bit-exact with the Python engine
(tools/convert.py + tools/make_oracle.py + carthage-native test), with and without CUDA graphs."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "carthage-native")


@pytest.mark.parametrize("arch", ["minicpm3", "deepseek_v2_dense"])
def test_native_mla_bit_exact(tmp_path, arch):
    if not os.path.exists(EXE):
        pytest.skip("native build missing (make native)")
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)  # noqa: E731
    r = run("tools/make_tiny.py", arch, "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    model, out = str(tmp_path / arch), str(tmp_path / "m")
    for tool, extra in (("tools/convert.py", [out + ".cbin"]), ("tools/make_oracle.py", [out, "--no-graph"])):
        r = run(tool, model, *extra, "--bits", "8", "--max-len", "1024")
        assert r.returncode == 0, r.stderr[-2000:]
    p = subprocess.run([EXE, "test", out + ".cbin", out], capture_output=True, text=True, timeout=900)
    assert p.returncode == 0 and "all cases bit-exact" in p.stdout, p.stdout[-2000:] + p.stderr[-1000:]
