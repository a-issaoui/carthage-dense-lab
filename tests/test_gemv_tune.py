"""G191 step 2b: the load-time GEMV choice (kernels/carthage_qlinear.cu gemv_tune) - the output is the same bytes with the
tuning on or off (every candidate is byte-identical), the second load reads the per-GPU cache, a corrupt cache is ignored
and rewritten, and CARTHAGE_GEMV_AUTOTUNE=off skips it. GPU: run under tools/measuring_lock.py."""
import hashlib
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen2.5-0.5b-rtn-w4g64.cbin"
ITEMS = ROOT / "reports/quality/longctx/items_wt2.txt"


def run(cache: Path, **extra: str) -> subprocess.CompletedProcess:
    assert EXE.exists() and MODEL.exists() and ITEMS.exists(), "missing inputs"  # fail, not skip
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    lines = "".join(" ".join(l.split()[:160]) + "\n" for l in ITEMS.read_text().splitlines()[:2])
    return subprocess.run([str(EXE), "tfscore", str(MODEL), "64", "256"], input=lines, text=True, capture_output=True,
                          env={**env, "XDG_CACHE_HOME": str(cache), **extra}, timeout=900)


def test_tuning_changes_speed_only_and_caches(tmp_path):
    first, second = run(tmp_path), run(tmp_path)
    off = run(tmp_path, CARTHAGE_GEMV_AUTOTUNE="off")
    for r in (first, second, off):
        assert r.returncode == 0, r.stderr[-800:]
    assert "(timed)" in first.stderr and "(timed)" not in second.stderr and "(cached)" in second.stderr
    assert "GEMV W" not in off.stderr
    h = {hashlib.sha256(r.stdout.encode()).hexdigest() for r in (first, second, off)}
    assert len(h) == 1  # byte-identical whatever was chosen
    files = list((tmp_path / "carthage").glob("gemv-*.json"))
    assert len(files) == 1


def test_a_corrupt_cache_is_ignored_and_rewritten(tmp_path):
    assert run(tmp_path).returncode == 0
    f = next((tmp_path / "carthage").glob("gemv-*.json"))
    f.write_text("{not json")
    r = run(tmp_path)
    assert r.returncode == 0 and "ignored" in r.stderr and "(timed)" in r.stderr
    assert f.read_text().startswith('{"version": 2')
