"""G191: the native kernel-table loader fails safe (Codex G191 #6): a malformed table, an unknown version, an unreadable
override or CARTHAGE_KTUNE=off still decodes, at GEMV_KS everywhere; the committed table applies its rows. GPU: run under
tools/measuring_lock.py (one short decode of the 1.5B per case)."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build/carthage-native"
MODEL = ROOT / "models/cbin/qwen2.5-1.5b-m0.cbin"
APPLIED = "KS 4 from the kernel table"


def decode(**extra: str) -> subprocess.CompletedProcess:
    assert EXE.exists() and MODEL.exists(), "missing the binary or the model"  # fail, not skip
    env = {k: v for k, v in os.environ.items() if not k.startswith("CARTHAGE_") or k == "CARTHAGE_GPU_LOCK_HELD"}
    return subprocess.run([str(EXE), "decodeprof", str(MODEL), "128", "2"], env={**env, **extra}, capture_output=True,
                          text=True, timeout=600)


@pytest.mark.parametrize("content, rejected", [
    ("{not json", True), ('{"version": 2, "rows": []}', True),
    ('{"version": 1, "rows": [{"gpu": "x", "cc": 75, "sms": 14, "bits": 4, "n": 1536, "k": 1536, "group": 64, "ks": 5}]}', True),
    ('{"version": 1, "rows": [{"cc": 75, "sms": 14, "bits": 4, "n": 1536, "k": 1536, "group": 64, "ks": 4}]}', True),
    ('{"version": 1, "rows": [{"gpu": "x", "cc": 75, "sms": 14, "bits": 4, "n": 1536, "k": 1536, "group": 64, "ks": 4, '
     '"evidence": {"m": {"ks4": false}}}]}', True),
    ('{"version": 1, "rows": [{"gpu": "x", "cc": 75, "sms": 14, "bits": 4, "n": 1536, "k": 1536, "group": 64, "ks": 4, '
     '"evidence": {"model.cbin": {"ks4": true}}}]}', True),
    ('{"version": 1, "rows": []}', False)])
def test_a_bad_table_falls_back_to_gemv_ks(tmp_path, content, rejected):
    t = tmp_path / "ktune.json"
    t.write_text(content)
    r = decode(CARTHAGE_KTUNE_TABLE=str(t))
    assert r.returncode == 0, r.stderr[-800:]
    assert APPLIED not in r.stderr
    assert ("kernel table" in r.stderr and "rejected" in r.stderr) == rejected


def test_an_unreadable_override_and_off_fall_back(tmp_path):
    for extra in ({"CARTHAGE_KTUNE_TABLE": str(tmp_path / "missing.json")}, {"CARTHAGE_KTUNE": "off"}):
        r = decode(**extra)
        assert r.returncode == 0 and APPLIED not in r.stderr, (extra, r.stderr[-800:])


def test_a_row_for_this_gpu_applies(tmp_path):  # on any GPU: a row built for the current device (Codex G191 r2 #3)
    import json
    d = json.loads(subprocess.run([str(ROOT / "build/cudaprops")], capture_output=True, text=True, timeout=60,
                                  check=True).stdout)["devices"][0]
    t = tmp_path / "ktune.json"
    t.write_text(json.dumps({"version": 1, "rows": [{"gpu": d["name"], "cc": d["cc"][0] * 10 + d["cc"][1], "sms": d["sms"], "bits": 4,
                                                     "n": 1536, "k": 8960, "group": 64, "ks": 4,
                                                     "evidence": {"0" * 64: {"ks4": True}}}]}))
    r = decode(CARTHAGE_KTUNE_TABLE=str(t))
    # the table is read on the one-row NC 1 path only: N = 1536 takes it where (N + 63) / 64 < 2 SMs (launch_qlinear's
    # NC 1 rule) or PF is taken on the NC 1 grid; on a GPU below that the row must not apply (Codex G191 r3 #5)
    assert r.returncode == 0, r.stderr[-800:]
    if (1536 + 63) // 64 < 2 * d["sms"]:  # the NC 1 rule holds: the row must apply (elsewhere PF may still pick NC 1)
        assert APPLIED in r.stderr, r.stderr[-800:]  # Codex G191 r4 #5: no vacuous assertion
