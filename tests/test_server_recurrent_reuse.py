"""N5 G585, N35 stage 6 P3: carthage-server's reuse follows the model. A family with recurrent state (the tiny
qwen3_5_moe model, tests/q35_dn.py: Gated DeltaNet, attention, Gated DeltaNet) reuses its prefix on the snapshot grid
(native/capi_dense.cpp prepare_recurrent, R = 512): with no flag, the default --reuse 64, and an explicit --reuse 64 or
512 all serve with reuse "snapshot512", asked before the 64-row validation (G602: an unvalidated 64 is not rewritten or
named as 512); the idle warm is off by default with one stderr line, and an explicit --warm is refused by name. An
attention-only model of the same family keeps align64 and the warm. Loopback only, a throwaway port. GPU: run under
tools/measuring_lock.py run --."""
import dataclasses
import json
import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

import q35_dn
from test_native_q35_tiny import environment
from test_server_native import BIN, MODEL, PDEATH, free_port

DEFAULT_LINE = "carthage-server: --warm defaults to off for this model"
NAME = "recurrent state (Gated DeltaNet)"
pytestmark = pytest.mark.skipif(not BIN.exists() or not (MODEL / "tokenizer.json").exists(),
                                reason="needs build/carthage-server and the Qwen3-0.6B tokenizer")


def start(cbin: Path, *args: str, **env: str) -> Tuple[Dict, List[str], int]:
    """The server on the tiny model up to its startup line: (that line's json, the stderr lines before it, the exit
    code if it exited, else 0 after a terminate)."""
    p = subprocess.Popen([*PDEATH, str(BIN), "--model-dir", str(MODEL), "--cbin", str(cbin), "--max-len",
                          str(q35_dn.MAX_LEN), "--vram-cap-mib", "0", "--insecure-local", "--host", "127.0.0.1", "--port",
                          str(free_port()), *args], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                         env=environment(**env))
    timer = threading.Timer(120, p.terminate)  # a server that never prints the line ends the read
    timer.start()
    lines: List[str] = []
    try:
        assert p.stderr is not None
        for line in p.stderr:
            if line.startswith("carthage-server: startup {"):
                break
            lines.append(line)
        else:
            raise AssertionError("no startup line: " + "".join(lines)[-2000:])
        su = json.loads(line.split(" ", 2)[2])
        if su["decision"] == "refused":
            return su, lines, p.wait(30)
        return su, lines, 0
    finally:
        timer.cancel()
        if p.poll() is None:
            p.terminate()
        p.wait(30)


@pytest.fixture(scope="module")
def recurrent(tmp_path_factory) -> Path:
    return q35_dn.build(tmp_path_factory.mktemp("q35reuse"))


def reuse_line(lines: List[str]) -> Dict:
    said = [x for x in lines if x.startswith("carthage-server: reuse {")]
    assert len(said) == 1, lines
    return json.loads(said[0].split(" ", 2)[2])


def test_a_recurrent_family_defaults_to_snapshot_reuse(recurrent):
    su, lines, _ = start(recurrent)
    assert su["decision"] == "serving", su
    assert (su["reuse"], su["warm"]) == ("snapshot512", False), su
    assert reuse_line(lines) == {"reuse": "snapshot512", "warm": False, "warm_delay_ms": None}, lines
    said = [x for x in lines if x.startswith(DEFAULT_LINE)]
    assert len(said) == 1 and NAME in said[0] and "grid snapshots" in said[0], lines
    assert not any("UNVALIDATED" in x or "--reuse 64" in x for x in lines), lines  # no 64 was tried and validated


@pytest.mark.parametrize("args", [("--reuse", "64"), ("--reuse", "512"), ("--reuse", "64", "--no-warm")])
def test_an_explicit_reuse_on_a_recurrent_family_serves_on_the_snapshot_grid(recurrent, args):
    """G602: --reuse 64 is not validated, rewritten or named as 512 on this family: the grid is R whatever the value."""
    su, lines, rc = start(recurrent, *args)
    assert su["decision"] == "serving" and rc == 0, (args, su)
    assert (su["reuse"], su["warm"]) == ("snapshot512", False), (args, su)
    assert not any("--reuse 64:" in x or "UNVALIDATED" in x for x in lines), (args, lines)
    assert sum(x.startswith(DEFAULT_LINE) for x in lines) == (0 if "--no-warm" in args else 1), (args, lines)


def test_an_explicit_warm_on_a_recurrent_family_is_refused_by_name(recurrent):
    for args in (("--warm",), ("--reuse", "512", "--warm")):
        su, lines, rc = start(recurrent, *args)
        assert su["decision"] == "refused" and rc == 2, (args, su)
        assert NAME in su["reason"] and "--warm" in su["reason"] and "drop --warm" in su["reason"], (args, su)
        assert not any(x.startswith(DEFAULT_LINE) for x in lines), (args, lines)


def test_reuse_0_on_a_recurrent_family_serves_without_reuse(recurrent):
    su, lines, rc = start(recurrent, "--reuse", "0")
    assert su["decision"] == "serving" and (su["reuse"], su["warm"]) == ("off", False), su
    assert not any(x.startswith(DEFAULT_LINE) for x in lines), lines


def test_a_model_without_recurrent_state_keeps_the_default(tmp_path):
    flat = q35_dn.build(tmp_path, dataclasses.replace(q35_dn.TINY, types=("full_attention",) * 3))
    su, lines, _ = start(flat, CARTHAGE_TEST_REUSE64_UNVALIDATED="1")  # 64 as asked, not its unvalidated 512
    assert su["decision"] == "serving", su
    assert (su["reuse"], su["warm"]) == ("align64", True), su
    assert not any(x.startswith(DEFAULT_LINE) for x in lines), lines
