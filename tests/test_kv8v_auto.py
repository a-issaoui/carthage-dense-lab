"""CARTHAGE_KV8V=auto: the engine picks the INT8-V cache from its max_len (native/engine_load.cu), and measurement
tools pin an inherited auto to the FP16 cache (tools/bench_stats.launch_env)."""

import json
import os
import subprocess
from pathlib import Path

import pytest

import tools.bench_stats as bench_stats

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
needs_engine = pytest.mark.skipif(not (EXE.is_file() and MODEL.is_file()), reason="native engine/model unavailable")


def test_launch_env_pins_inherited_auto(monkeypatch):
    monkeypatch.setattr(bench_stats, "accepted_environment", lambda model: {"CARTHAGE_KV8V": "auto", "CARTHAGE_TRW1": "1"})
    assert bench_stats.launch_env("m.cbin", {}, {})["CARTHAGE_KV8V"] == "0"
    assert bench_stats.launch_env("m.cbin", {}, {})["CARTHAGE_TRW1"] == "1"
    assert bench_stats.launch_env("m.cbin", {}, {"CARTHAGE_KV8V": "1"})["CARTHAGE_KV8V"] == "1"
    assert bench_stats.launch_env("m.cbin", {}, {"CARTHAGE_KV8V": "auto"})["CARTHAGE_KV8V"] == "auto"
    assert bench_stats.launch_env("m.cbin", {"CARTHAGE_KV8V": "auto"}, {})["CARTHAGE_KV8V"] == "auto"


def decodebench(context: int, value: str | None, **extra: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_")}
    env.update(extra)
    if value is not None:
        env["CARTHAGE_KV8V"] = value
    # decodebench creates its engine with max_len = context + tokens + 8
    return subprocess.run([str(EXE), "decodebench", str(MODEL), str(context), "8", "1"], capture_output=True, text=True,
                          env=env, cwd=ROOT, timeout=600)


@needs_engine
@pytest.mark.parametrize(
    "context, value, expected",
    [
        (128, "auto", "fp16"),   # max_len 144
        (2024, "auto", "fp16"),  # max_len 2040 < 2048
        (2040, "auto", "kv8v"),  # max_len 2056 >= 2048
        (2040, "0", "fp16"),     # an explicit value wins in both directions
        (128, "1", "kv8v"),
        (2040, None, "fp16"),    # unset: the engine default
    ],
)
def test_engine_resolves_kv_cache(context, value, expected):
    proc = decodebench(context, value)
    assert proc.returncode == 0, proc.stderr[-1500:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["kv_cache"] == expected
    if value == "auto":
        assert f"CARTHAGE_KV8V=auto -> {'KV8V' if expected == 'kv8v' else 'FP16'} cache" in proc.stderr


@needs_engine
def test_invalid_value_is_rejected():
    proc = decodebench(128, "yes")
    assert proc.returncode != 0
    assert "CARTHAGE_KV8V='yes'" in proc.stderr


@needs_engine
def test_auto_falls_back_where_the_int8_cache_is_refused():
    proc = decodebench(2040, "auto", CARTHAGE_KV8_SIM="v")  # the K / V simulation needs the FP16 cache
    assert proc.returncode == 0, proc.stderr[-1500:]
    assert json.loads(proc.stdout.strip().splitlines()[-1])["kv_cache"] == "fp16"
    assert "not supported by this model / configuration" in proc.stderr
