"""PH1: non-final prefill chunks may skip dead vocabulary projections exactly."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-head-w4g256-v4wide13-gu128all.cbin"
pytestmark = pytest.mark.skipif(not (EXE.is_file() and MODEL.is_file()), reason="native engine/model unavailable")

ACCEPTED_FLAGS = {
    "CARTHAGE_PAIR_SILUFUSE": "1",
    "CARTHAGE_O_RESFUSE": "1",
    "CARTHAGE_D_RESFUSE": "1",
    "CARTHAGE_HEAD_ARGMAX": "1",
    "CARTHAGE_HEAD_NC": "2",
    "CARTHAGE_HEAD_ACTIVE_WARPS": "0",
    "CARTHAGE_GATE_DIGEST": "1",
}


def run(skip: bool) -> tuple[list[int], str]:
    state = 20261024
    prompt = []
    for _ in range(1025):  # three chunks: two dead intermediate heads and one required final head
        state = (state * 1103515245 + 12345) & 0xFFFFFFFF
        prompt.append(1000 + ((state >> 8) % 20000))
    command = "G 64 " + " ".join(map(str, prompt)) + "\n"
    env = dict(os.environ, **ACCEPTED_FLAGS,
               CARTHAGE_PREFILL_SKIP_INTERMEDIATE_HEAD="1" if skip else "0")
    proc = subprocess.run(
        [str(EXE), "session", str(MODEL), "1", "2048"],
        input=command,
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-1200:]
    records = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    tokens = next(record["tok"] for record in records if "tok" in record)
    digest = next(record["logits_fnv64"] for record in records if "logits_fnv64" in record)
    return tokens, digest


def test_intermediate_head_skip_preserves_logits_and_greedy_continuation():
    legacy = run(False)
    optimized = run(True)
    assert optimized == legacy
