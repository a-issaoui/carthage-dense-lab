"""N5 E72: research/n5/g164_ab.py keeps each arm's dispatch lines and refuses a run whose lines change."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("g164_ab", ROOT / "research/n5/g164_ab.py")
assert spec and spec.loader
ab = importlib.util.module_from_spec(spec)
sys.modules["g164_ab"] = ab
spec.loader.exec_module(ab)

PF = "carthage: GEMV PF W4 grid 48: depth 1 declined (blocks per SM: needed 4, plain 4, PF 3)"
REFUSED = "carthage: TRI1 is enabled but its launcher refused this model/shape; the unfused path runs"


def fake(lines_by_call):
    calls = iter(lines_by_call)

    def run(cmd, env, **_):
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ms": 2.5}', stderr="\n".join(["noise"] + next(calls)))
    return run


def test_selection_lines_are_kept_per_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(ab.subprocess, "run", fake([[PF]] * 5))  # warm-up + 2 reps x 2 arms
    out = tmp_path / "ab.json"
    assert ab.main(["m.cbin", str(out), "--reps", "2", "--arm", "d0:CARTHAGE_GEMV_PF=0", "--arm", "d1:"]) == 0
    res = json.loads(out.read_text())
    assert res["d0"]["selection"] == [PF] and res["d1"]["selection"] == [PF]


def test_a_changed_selection_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(ab.subprocess, "run", fake([[], [PF], [], [PF, REFUSED], []]))
    with pytest.raises(SystemExit, match="dispatch lines changed"):
        ab.main(["m.cbin", str(tmp_path / "ab.json"), "--reps", "2", "--arm", "a:", "--arm", "b:X=1"])
