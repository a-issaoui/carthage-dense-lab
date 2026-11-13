"""ROADMAP P7: tools/hardening_gate.py against carthage-server on the fake engine (no GPU): every check passes, and the
gate does fail when a check's condition is broken (a server without authentication)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/carthage-server"
PDEATH = ["setpriv", "--pdeathsig", "TERM"]  # FIXES G344: a killed pytest takes its servers with it
pytestmark = pytest.mark.skipif(not BIN.exists(), reason="needs build/carthage-server")


def test_gate_passes_on_the_native_server(tmp_path):
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools/hardening_gate.py"), "--spawn", "native", "--model-dir",
                        str(ROOT / "models/hf/Qwen3-0.6B"), "--fake-engine", "word " * 300, "--malformed", "400", "--quick",
                        "--out", str(out)], capture_output=True, text=True, timeout=900)
    report = json.loads(out.read_text())
    assert r.returncode == 0 and report["verdict"].startswith("PASS"), r.stdout[-2000:]
    assert set(report["checks"]) == {"auth", "malformed", "limits", "overload", "disconnect", "slowloris", "stall",
                                     "survive", "process"}


def test_gate_fails_a_server_that_takes_requests_without_a_key(tmp_path):
    import socket
    import time
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(ROOT / "models/hf/Qwen3-0.6B"), "--fake-engine", "x",
                          "--insecure-local", "--port", str(port), "--model-id", "qwen3"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.5)
        key = tmp_path / "key"
        key.write_text("some-key-the-server-does-not-check\n")
        out = tmp_path / "r.json"
        r = subprocess.run([sys.executable, str(ROOT / "tools/hardening_gate.py"), "--url", f"http://127.0.0.1:{port}",
                            "--key-file", str(key), "--malformed", "50", "--quick", "--out", str(out)], capture_output=True,
                           text=True, timeout=600)
        report = json.loads(out.read_text())
        assert r.returncode == 1 and report["checks"]["auth"]["pass"] is False and report["verdict"] == "FAIL"
    finally:
        p.terminate()
        p.wait(40)


def test_gate_refuses_a_short_run_as_a_gate(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "tools/hardening_gate.py"), "--url", "http://127.0.0.1:1", "--malformed",
                        "10", "--out", str(tmp_path / "r.json")], capture_output=True, text=True, timeout=60)
    assert r.returncode != 0 and "at least 3,000" in r.stderr
