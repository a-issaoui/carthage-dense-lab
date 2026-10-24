"""Regression: speculation harnesses accept the repository's {text, ids} prompt schema."""

import json
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen3-0.6b-gptq-had-v8-head4.cbin"
PROMPTS = ROOT / "data/spec_code_test.json"
pytestmark = pytest.mark.skipif(not all(x.exists() for x in (EXE, MODEL, PROMPTS)), reason="native GPU assets unavailable")


def test_lookup_accepts_text_label_schema():
    proc = subprocess.run([str(EXE), "lookup", str(MODEL), str(PROMPTS), "2", "3", "4"],
                          cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    summary = json.loads(proc.stdout.splitlines()[-1])
    assert summary["identical"] == summary["prompts"]
