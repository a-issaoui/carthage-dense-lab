"""Measured launch configurations of specific artifacts on specific GPUs.

A CBIN stores weights, not launch-policy flags. Apply a configuration before an Engine / NativeDense constructor: the
native constructor snapshots these values.

An artifact is identified by the SHA-256 of its header (magic, length and JSON: config, tensor table, recorded recipe)
when the file exists, so a renamed copy keeps its configuration and a file with a different header but the same name does
not inherit it. The weight bytes are not hashed (that would read ~0.5 GB at every engine start): two files with identical
headers share a configuration, which is harmless because every configured flag is a byte-identical fusion. The bare-name match remains only for callers that pass a name without a file (tests, reports). A configuration is
applied only on the GPU it was measured on (compute capability and name substring): the flags are byte-identical
fusions, so elsewhere they would be correct but of unmeasured speed.

Per-model decisions without an entry are deliberate and measured: on Qwen2.5-1.5B and 3B no opt-in fusion clears the
+1% paired gate (reports/performance/fusion_ab_*.json), so those artifacts run the engine defaults.
"""

from __future__ import annotations

import hashlib
import os
import struct
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import MutableMapping

# Recommended Qwen3-0.6B artifact since 2026-10-25 (reports/CLAUDE_QUALITY_AUDIT.md): group-128 gate/up in 13
# layers instead of all 28 - every quality gate passes (the all-layer version fails the task-accuracy CI gate) at
# -0.6% decode speed. The all-layer artifact remains configured as the maximum-speed option.
QWEN3_06B_ACCEPTED_ARTIFACT = "qwen3-0.6b-head-w4g256-v4wide13-gu128safe13.cbin"
QWEN3_06B_SPEED_ARTIFACT = "qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin"
# Quality option (2026-10-25, reports/CLAUDE_QUALITY_AUDIT.md section 5): safe13 with W6 GPTQ down projections - every
# gate passes against shipped (GSM8K +1.0, source perplexity -0.06%) at -6% decode speed vs safe13 (+12% vs shipped).
QWEN3_06B_QUALITY_ARTIFACT = "qwen3-0.6b-head-w4g256-v4wide13-gu128safe13-down6.cbin"
QWEN3_06B_ACCEPTED_ENV = {
    "CARTHAGE_PAIR_SILUFUSE": "1",
    "CARTHAGE_O_RESFUSE": "1",
    "CARTHAGE_D_RESFUSE": "1",
    "CARTHAGE_HEAD_ARGMAX": "1",
    "CARTHAGE_TRW1": "1",  # 2026-10-25: x1.011 at context 128 / 1K (reports/performance/trw1_final_decode_ctx*.json)
}
# The quality artifact's W6 down projections (all 28 layers) refuse the fused down + residual + norm GEMV (`!L.down.qh`,
# native/engine_forward.cu), so CARTHAGE_D_RESFUSE would only print a refusal there (N5 B2): not configured.
QWEN3_06B_QUALITY_ENV = {k: v for k, v in QWEN3_06B_ACCEPTED_ENV.items() if k != "CARTHAGE_D_RESFUSE"}
# The recommended artifact only (its quality gates include KV8V): INT8-V cache for engines created with max_len >= 2048,
# else FP16 (reports/CLAUDE_DECODE_PROFILE.md section 4.14). Measurement tools pin it to FP16 unless told otherwise
# (tools/bench_stats.launch_env).
QWEN3_06B_RECOMMENDED_ENV = {**QWEN3_06B_ACCEPTED_ENV, "CARTHAGE_KV8V": "auto"}

# header SHA-256 -> measured configuration
ARTIFACT_CONFIGS = {
    "96276c193f6ff32857861b3e3cb501515c11d3276c1e8b480c9ecdf076cf2cd8": {
        "name": QWEN3_06B_ACCEPTED_ARTIFACT,
        "file_sha256": "d96a9ab98c0a51caab958323dad4689ee6747cd928f5a5ca31d3a937941b7755",
        "env": QWEN3_06B_RECOMMENDED_ENV,
        "gpu_cc": "7.5",
        "gpu_name": "GTX 1650",
        "evidence": "reports/CLAUDE_QUALITY_AUDIT.md",
    },
    "18473533fa2df6a6ef0a75b7d846cce37f8c222144e7ef378e3209d0f90e512d": {
        "name": QWEN3_06B_SPEED_ARTIFACT,
        "file_sha256": "cc172c26572135bd24ae15bd34c105d1f9e91c4e96f9cc148f364885c128ef34",
        "env": QWEN3_06B_ACCEPTED_ENV,
        "gpu_cc": "7.5",
        "gpu_name": "GTX 1650",
        "evidence": "reports/W4_GROUP128_BODY_REPORT.md",
    },
    "af2ba46d6b094bcc87a45670d92df162c048532daaebf4c38efaa2074139cfe5": {
        "name": QWEN3_06B_QUALITY_ARTIFACT,
        "file_sha256": "cec41835c6d101befb10654246e12999d0941b177d46aa9fd4b3f5502d13636f",
        "env": QWEN3_06B_QUALITY_ENV,
        "gpu_cc": "7.5",
        "gpu_name": "GTX 1650",
        "evidence": "reports/CLAUDE_QUALITY_AUDIT.md",
    },
}


def header_sha256(path: str | Path) -> str | None:
    """SHA-256 of a CBIN's magic + header (None if the file is absent or not a CBIN)."""
    try:
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic != b"CBIN0001":
                return None
            raw = f.read(8)
            (n,) = struct.unpack("<Q", raw)
            if n > (64 << 20):
                return None
            return hashlib.sha256(magic + raw + f.read(n)).hexdigest()
    except (OSError, struct.error):
        return None


@lru_cache(maxsize=1)
def current_gpu() -> tuple[str, str] | None:
    """(name, compute capability) of the GPU the engine uses (device 0 of CUDA_VISIBLE_DEVICES, which may be an index
    or a UUID), via nvidia-smi; None when unavailable (the flags are then applied: they are exact fusions)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip() or "0"
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader", "-i", visible],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        name, cc = (x.strip() for x in out.split(",", 1))
        return name, cc
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _entry(model: str | Path) -> dict | None:
    if os.path.isfile(model):
        digest = header_sha256(model)
        return ARTIFACT_CONFIGS.get(digest) if digest else None
    name = Path(model).name
    return next((e for e in ARTIFACT_CONFIGS.values() if e["name"] == name), None)


def accepted_environment(model: str | Path) -> dict[str, str]:
    """The measured launch configuration of a known artifact on the GPU it was measured on, else {}."""
    entry = _entry(model)
    if entry is None:
        return {}
    gpu = current_gpu()
    if gpu is not None and (gpu[1] != entry["gpu_cc"] or not gpu[0].endswith(entry["gpu_name"])):  # not "... Ti"
        print(f"production_config: {entry['name']} was measured on {entry['gpu_name']} (sm {entry['gpu_cc']}), this is "
              f"{gpu[0]} (sm {gpu[1]}): its launch flags are not applied", file=sys.stderr)
        return {}
    return dict(entry["env"])


def apply_accepted_environment(
    model: str | Path,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Set missing launch flags and return the effective known configuration.

    Explicit caller values win, allowing controlled A/B tests.  Call this before
    creating the native Engine; changing these variables afterwards has no effect.
    """
    target = os.environ if environ is None else environ
    expected = accepted_environment(model)
    for key, value in expected.items():
        target.setdefault(key, value)
    return {key: target[key] for key in expected}
