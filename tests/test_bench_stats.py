import pytest

import hashlib

from tools import bench_stats
from tools.bench_stats import file_sha256, launch_env, paired_summary, quantile

ACCEPTED = "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin"


def test_launch_env_applies_accepted_flags_but_explicit_values_win():
    env = launch_env(ACCEPTED, {"PATH": "/bin", "CARTHAGE_HEAD_ARGMAX": "0"}, {"CARTHAGE_O_RESFUSE": "0"})
    assert env["CARTHAGE_D_RESFUSE"] == "1"  # filled in: benchmarks can no longer measure the raw default silently
    assert env["CARTHAGE_HEAD_ARGMAX"] == "0"  # caller's explicit value kept
    assert env["CARTHAGE_O_RESFUSE"] == "0"  # variant wins over both
    assert launch_env("models/cbin/other.cbin", {}, {}) == {}


def test_paired_summary_uses_per_round_ratios():
    # a slow drift that a per-arm median comparison would mix with the effect; every round has candidate = 1.02x
    base = [100.0, 95.0, 90.0, 85.0, 80.0]
    cand = [b * 1.02 for b in base]
    out = paired_summary(base, cand, higher_is_better=True, seed=1)
    assert out["ratio_median"] == pytest.approx(1.02)
    assert out["ratio_ci95"][0] == pytest.approx(1.02) and out["candidate_wins"] == 5
    with pytest.raises(ValueError):
        paired_summary([1.0], [1.0, 2.0], higher_is_better=True)


def test_quantile_is_nearest_rank():
    assert quantile([1, 2, 3, 4], 0.5) == 2
    assert quantile([1, 2, 3, 4], 0.95) == 4


def test_file_sha256_and_a_failing_probe(tmp_path, monkeypatch):
    """E40: the shared hash reads past one 8 MiB block; a probe that raises gives an error record, not a crash."""
    f = tmp_path / "m.cbin"
    data = bytes(range(256)) * (40000)  # 10.24 MB: two blocks
    f.write_bytes(data)
    assert file_sha256(f) == hashlib.sha256(data).hexdigest()

    def boom():
        raise RuntimeError("NVML_ERROR_GPU_IS_LOST")
    from tools import gpu_probe
    monkeypatch.setattr(gpu_probe, "device_state", boom)
    assert bench_stats.device_state() == {"error": "RuntimeError: NVML_ERROR_GPU_IS_LOST"}
