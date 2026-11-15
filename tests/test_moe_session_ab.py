"""tools/moe_session_ab.py against a fake `session` child: the times, the placement-invariance stop, a load that never
answers, N < 2. CPU only."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import moe_session_ab as ab  # noqa: E402

FAKE = """
import json, os, sys, time
if os.environ.get("FAKE_HANG"):
    time.sleep(60)
print("READY", flush=True)
n = int(sys.stdin.readline().split()[1])
shift = int(os.environ.get("FAKE_SHIFT", "0"))
print(json.dumps({"t": [2.0 + 0.05 * i for i in range(n)], "tok": [7 + shift + i for i in range(n)]}), flush=True)
"""


@pytest.fixture
def fake(tmp_path, monkeypatch):
    f = tmp_path / "fake.py"
    f.write_text(FAKE)
    ids = tmp_path / "ids.txt"
    ids.write_text("1 2 3\n")
    monkeypatch.setattr(ab, "BINARY", [sys.executable, str(f)])
    monkeypatch.setattr(ab, "vram_used_mib", lambda: 1234)

    def go(n, *specs):
        monkeypatch.setattr(sys, "argv", ["ab", "m.cbin", str(ids), str(n), "64", str(tmp_path / "out"), *specs])
        ab.main()
        return tmp_path / "out"
    return go


def test_equal_placements_report_the_median_step(fake, capsys):
    out = fake(4, "a", "b:X=1,Y=2")
    r = json.loads((out / "b.json").read_text())
    assert r["env"] == {"X": "1", "Y": "2"} and r["tok"] == [7, 8, 9, 10] and r["vram_mib"] == 1234
    assert r["decode_ms_median"] == pytest.approx(50.0) and r["tokens_equal_first"]
    assert "b: 50.0 ms/token median (20.0 tok/s)" in capsys.readouterr().out


def test_different_tokens_stop_the_run(fake, tmp_path):
    with pytest.raises(SystemExit, match="b: tokens differ"):
        fake(4, "a", "b:FAKE_SHIFT=1", "c")
    out = tmp_path / "out"
    assert not json.loads((out / "b.json").read_text())["tokens_equal_first"] and not (out / "c.json").exists()


def test_a_load_that_never_answers_is_bounded(fake, monkeypatch):
    monkeypatch.setattr(ab, "LOAD_S", 0.5)
    with pytest.raises(SystemExit, match="no READY"):
        fake(4, "a:FAKE_HANG=1")


def test_one_token_is_refused(fake):
    with pytest.raises(SystemExit, match="N >= 2"):
        fake(1, "a")
