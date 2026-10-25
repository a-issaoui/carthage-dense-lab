"""Native runtime on MoE models (tiny OLMoE / Qwen3-MoE / Mixtral checkpoints, W4): bit-exact with the Python engine
(tools/convert.py + tools/make_oracle.py + carthage-native test), with and without CUDA graphs, for BOTH expert
placements. GPU experts (W4A8 grouped kernels) and CPU experts (kernels/cpu_moe.cpp, fp32 activations) are different
arithmetic by design, so each native placement is compared with the oracle that uses the same placement."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.path.join(ROOT, "build", "carthage-native")


@pytest.mark.parametrize("arch", ["olmoe", "qwen3_moe", "mixtral"])
def test_native_moe_bit_exact(tmp_path, arch):
    if not os.path.exists(EXE):
        pytest.skip("native build missing (make native)")
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT, timeout=900)  # noqa: E731
    r = run("tools/make_tiny.py", arch, "--out-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr[-2000:]
    model, out = str(tmp_path / arch), str(tmp_path / "m")
    common = ["--bits", "4", "--max-len", "1024"]  # native MoE: W4 experts only
    r = run("tools/convert.py", model, out + ".cbin", *common)
    assert r.returncode == 0, r.stderr[-2000:]
    placements = {
        "gpu": (["--no-graph"], "1000"),                                            # oracle LRU cache = all in VRAM
        "cpu": (["--no-graph", "--expert-policy", "cpu", "--expert-cache-mb", "0"], "0"),  # every layer on the CPU
    }
    for name, (oracle_args, gpu_mb) in placements.items():
        ref = out + "_" + name
        r = run("tools/make_oracle.py", model, ref, *oracle_args, *common)
        assert r.returncode == 0, r.stderr[-2000:]
        p = subprocess.run([EXE, "test", out + ".cbin", ref], capture_output=True, text=True, timeout=900,
                           env=dict(os.environ, CARTHAGE_EXPERT_GPU_MB=gpu_mb))
        assert p.returncode == 0 and "all cases bit-exact" in p.stdout, \
            name + ": " + p.stdout[-2000:] + p.stderr[-1000:]
